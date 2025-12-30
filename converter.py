import argparse
from pathlib import Path
import numpy as np
import torch
import functools
from ultralytics import YOLO

from ultralytics.nn.modules.head import OBB, Detect
import math
from ultralytics.utils.tal import make_anchors

import torch.nn.functional as F
from ultralytics.utils.downloads import attempt_download_asset

from ultralytics.data.dataset import YOLODataset
from ultralytics.data.utils import check_det_dataset
from ultralytics.data.build import build_dataloader

from os.path import join
from pathlib import Path

weights_name = "myweights.pt"
create_uint8_quantized_tflite = True

path_name = Path(weights_name).stem
obb_model = YOLO(weights_name)

torch_model = obb_model.model

head: OBB = torch_model.model[-1]


def decode_bboxes_corners(self: OBB, bboxes: torch.Tensor, anchors: torch.Tensor) -> torch.Tensor:
    pred_dist = bboxes
    pred_angle = self.angle
    anchor_points = anchors
    dim = 1

    # l, t, r, b
    # 1x1x8400
    l, t, r, b = pred_dist.split(1, dim=dim)

    # Relative corners 
    # Y is down!
    x_rel = torch.cat([-l,  r,  r, -l], dim=1)
    y_rel = torch.cat([-t, -t,  b,  b], dim=1)
 
    cos = torch.cos(pred_angle)
    sin = torch.sin(pred_angle)

    # Apply Rotation CCW
    # x cos - y sin
    # y sin + y cos
    x_rot = x_rel * cos - y_rel * sin
    y_rot = x_rel * sin + y_rel * cos

    corners_rot = torch.stack([x_rot, y_rot], dim=2)
        
    corners = corners_rot + anchor_points.unsqueeze(1)

    points_flat = corners.flatten(start_dim=1, end_dim=2)

    return points_flat

# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

def patched_inference(
    self: OBB, boxes: list[torch.Tensor], scores: list[torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Adjusted version of Detect::_inference that does not concat the bounding boxes and class probs.
    The boxes and probs are very different ranges (int vs [0-1]). Concatenation makes quantization impossible.

    Decode predicted bounding boxes and class probabilities based on multiple-level feature maps.

    Parameters
    ----------
        x (list[torch.Tensor]): List of feature maps from different detection layers.

    Returns
    -------
        tuple[
            torch.Tensor: Bounding Boxes
            torch.Tensor: Class probls
        ]
    """
    shape = boxes[0].shape  # BCHW
    box = torch.cat(
        tuple(box.view(shape[0], boxes[0].shape[1], -1) for box in boxes), 2
    )
    cls = torch.cat(
        tuple(score.view(shape[0], scores[0].shape[1], -1) for score in scores), 2
    )

    if self.dynamic or self.shape != shape:
        self.anchors, self.strides = (
            bb.transpose(0, 1) for bb in make_anchors(boxes, self.stride, 0.5)
        )
        self.shape = shape  # type: ignore[assignment]

    dbox = decode_bboxes_corners(self, self.dfl(box), self.anchors.unsqueeze(0)) * self.strides
    
    return dbox, cls.sigmoid()

def detect_forward(self: OBB, x: list[torch.Tensor]):
    boxes = []
    scores = []
    for i in range(self.nl):
        boxes.append(self.cv2[i](x[i]))
        scores.append(self.cv3[i](x[i]))
    if self.training:  # Training path
        return boxes, scores
    yboxes, yscores = patched_inference(self, boxes, scores)

    boxes = torch.permute(yboxes, [0,2,1])
    scores = torch.permute(yscores, [0,2,1])

    if scores.shape[-1] == 1:
        scores = F.pad(scores, (0, 1))

    # Get class ID of most likely score.
    sc, class_idx = torch.max(scores, -1, keepdim=False)

    return (boxes, sc, class_idx.to(torch.uint8)) if self.export else (yboxes, yscores, boxes, scores)


def patched_forward(self: OBB, x: list[torch.Tensor]):
    bs = x[0].shape[0]  # batch size
    angle = torch.cat([self.cv4[i](x[i]).view(bs, self.ne, -1) for i in range(self.nl)], 2)  # OBB theta logits
    # NOTE: set `angle` as an attribute so that `decode_bboxes` could use it.
    angle = (angle.sigmoid() - 0.25) * math.pi  # [-pi/4, 3pi/4]
    # angle = angle.sigmoid() * math.pi / 2  # [0, pi/2]
    if not self.training:
        self.angle = angle
        
    x = detect_forward(self, x)

    if self.training:
        return x, angle
    
    return x if self.export else (torch.cat([x[0], angle], 1), (x[1], angle))


head.export = True
head.end2end = False

head.forward = functools.partial(patched_forward, head)

obb_model.export(format="onnx", nms=False, max_det=8400, imgsz=640, opset=20)

def get_int8_calibration_dataloader(prefix=""):
    """Build and return a dataloader for calibration of INT8 models."""
    print(f"{prefix} collecting INT8 calibration images from 'data=DOTA'")
    data = check_det_dataset("DOTAv1.yaml")
    dataset = YOLODataset(
        data["val"],
        data=data,
        fraction=1,
        task="obb",
        imgsz=640,
        augment=False,
        batch_size=1,
    )
    n = len(dataset)
    if n < 1:
        raise ValueError(
            f"The calibration dataset ({n} images) must have at least as many images as the batch size "
            f"('batch={1}')."
        )
    elif "self.args.format" == "axelera" and n < 100:
        print(
            f"{prefix} >100 images required for Axelera calibration, found {n} images."
        )
    elif "self.args.format" != "axelera" and n < 300:
        print(
            f"{prefix} >300 images recommended for INT8 calibration, found {n} images."
        )
    return build_dataloader(
        dataset, batch=1, workers=0, drop_last=True
    )  # required for batch loading


def onnx2saved_model(
    onnx_file: str,
    output_dir: Path,
    int8: bool = False,
    images: np.ndarray = None,
    disable_group_convolution: bool = False,
    prefix="",
):
    """Convert a ONNX model to TensorFlow SavedModel format via ONNX.

    Args:
        onnx_file (str): ONNX file path.
        output_dir (Path): Output directory path for the SavedModel.
        int8 (bool, optional): Enable INT8 quantization. Defaults to False.
        images (np.ndarray, optional): Calibration images for INT8 quantization in BHWC format.
        disable_group_convolution (bool, optional): Disable group convolution optimization. Defaults to False.
        prefix (str, optional): Logging prefix. Defaults to "".

    Returns:
        (keras.Model): Converted Keras model.

    Notes:
        - Requires onnx2tf package. Downloads calibration data if INT8 quantization is enabled.
        - Removes temporary files and renames quantized models after conversion.
    """
    # Pre-download calibration file to fix https://github.com/PINTO0309/onnx2tf/issues/545
    onnx2tf_file = Path("calibration_image_sample_data_20x128x128x3_float32.npy")
    if not onnx2tf_file.exists():
        attempt_download_asset(f"{onnx2tf_file}.zip", unzip=True, delete=True)
    np_data = None
    if int8:
        tmp_file = Path(join(output_dir, "tmp_tflite_int8_calibration_images.npy"))
        # tmp_file = output_dir / "tmp_tflite_int8_calibration_images.npy"  # int8 calibration images file
        if images is not None:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            np.save(str(tmp_file), images)  # BHWC
            np_data = [["images", tmp_file, [[[[0, 0, 0]]]], [[[[255, 255, 255]]]]]]

    # Patch onnx.helper for onnx_graphsurgeon compatibility with ONNX>=1.17
    # The float32_to_bfloat16 function was removed in ONNX 1.17, but onnx_graphsurgeon still uses it
    import onnx.helper

    if not hasattr(onnx.helper, "float32_to_bfloat16"):
        import struct

        def float32_to_bfloat16(fval):
            """Convert float32 to bfloat16 (truncates lower 16 bits of mantissa)."""
            ival = struct.unpack("=I", struct.pack("=f", fval))[0]
            return ival >> 16

        onnx.helper.float32_to_bfloat16 = float32_to_bfloat16

    import onnx2tf  # scoped for after ONNX export for reduced conflict during import

    print(f"{prefix} starting TFLite export with onnx2tf {onnx2tf.__version__}...")
    keras_model = onnx2tf.convert(
        input_onnx_file_path=onnx_file,
        output_folder_path=str(output_dir),
        not_use_onnxsim=True,
        verbosity="error",  # note INT8-FP16 activation bug https://github.com/ultralytics/ultralytics/issues/15873
        output_integer_quantized_tflite=int8,
        custom_input_op_name_np_data_path=np_data,
        input_quant_dtype="uint8",
        output_quant_dtype="uint8",
        enable_batchmatmul_unfold=True and not int8,  # fix lower no. of detected objects on GPU delegate
        output_signaturedefs=True,  # fix error with Attention block group convolution
        disable_group_convolution=disable_group_convolution,  # fix error with group convolution
    )

    # Remove/rename TFLite models
    if int8:
        tmp_file = Path(tmp_file)
        output_dir = Path(output_dir)
        tmp_file.unlink(missing_ok=True)
        for file in output_dir.rglob("*_dynamic_range_quant.tflite"):
            file.rename(
                file.with_name(
                    file.stem.replace("_dynamic_range_quant", "_int8") + file.suffix
                )
            )
        for file in output_dir.rglob("*_integer_quant_with_int16_act.tflite"):
            file.unlink()  # delete extra fp16 activation TFLite files
    return keras_model

if create_uint8_quantized_tflite:
    images = get_int8_calibration_dataloader()
    images = [batch["img"] for batch in images]

    images = (
        torch.nn.functional.interpolate(torch.cat(images, 0).float(), size=640)
        .permute(0, 2, 3, 1)
        .numpy()
        .astype(np.float32)
    )

onnx2saved_model(f"{path_name}.onnx", Path(path_name), int8=create_uint8_quantized_tflite, images=images)
print("Success")