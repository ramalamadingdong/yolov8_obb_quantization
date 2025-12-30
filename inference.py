import argparse
import cv2
import numpy as np
import time
import sys

# --- RUNTIME IMPORT STRATEGY ---
try:
    import ai_edge_litert.interpreter as tf
    Interpreter = tf.Interpreter
except ImportError:
    try:
        import tflite_runtime.interpreter as tf
        Interpreter = tf.Interpreter
    except ImportError:
        import tensorflow.lite as tf
        Interpreter = tf.lite.Interpreter

# --- CONFIGURATION ---
COCO_CLASSES = [
    "plane", "ship", "storage tank", "baseball diamond", "tennis court",
    "basketball court", "ground track field", "harbor", "bridge", 
    "large vehicle", "small vehicle", "helicopter", "roundabout", 
    "soccer ball field", "swimming pool",
]

class UniversalOBBDetector:
    def __init__(self, model_path, conf_thresh=0.25, iou_thresh=0.45):
        self.conf = conf_thresh
        self.iou = iou_thresh
        
        # 1. Load Model
        print(f"Loading model: {model_path}")
        self.interpreter = Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()

        # 2. Inspect Input
        self.input_details = self.interpreter.get_input_details()[0]
        self.input_index = self.input_details['index']
        self.input_shape = self.input_details['shape'] # [1, H, W, 3]
        self.in_h, self.in_w = self.input_shape[1], self.input_shape[2]
        self.in_dtype = self.input_details['dtype']
        
        print(f"Model Input: {self.in_w}x{self.in_h} | Type: {self.in_dtype.__name__}")

        # 3. Inspect Outputs & Identify Tensors
        self.output_details = self.interpreter.get_output_details()
        self.idx_geo = None
        self.idx_score = None
        self.idx_class = None
        
        # Dynamic Tensor ID based on shape
        for out in self.output_details:
            index = out['index']
            shape = out['shape']
            name = out['name']
            
            # Geometry is always 1x8400x8
            if shape[-1] == 8:
                self.idx_geo = index
            else:
                # Ambiguity between Class and Score (both 1x8400x1)
                # Heuristic 1: Name Check
                if "score" in name.lower() or "Identity_1" in name or "PartitionedCall:1" in name:
                    self.idx_score = index
                elif "class" in name.lower() or "Identity_2" in name or "PartitionedCall:2" in name:
                    self.idx_class = index
                # Heuristic 2: Order (Score usually comes before Class)
                elif self.idx_score is None:
                    self.idx_score = index
                else:
                    self.idx_class = index

        if any(x is None for x in [self.idx_geo, self.idx_score, self.idx_class]):
            raise ValueError(f"Could not identify all output tensors. Details: {[o['name'] for o in self.output_details]}")
        
        # 4. Color Palette
        np.random.seed(42)
        self.colors = np.random.uniform(0, 255, size=(len(COCO_CLASSES), 3)).astype(np.uint8)

    def letterbox(self, img):
        """Ultralytics-style resizing with padding."""
        shape = img.shape[:2]  # current shape [height, width]
        new_shape = (self.in_h, self.in_w)

        # Scale ratio (new / old)
        r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])

        # Compute padding
        new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
        dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
        
        dw /= 2  # divide padding into 2 sides
        dh /= 2

        if shape[::-1] != new_unpad:  # resize
            img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
            
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        
        img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        
        return img, r, (dw, dh)

    def preprocess(self, img_path):
        img_raw = cv2.imread(img_path)
        if img_raw is None:
            raise FileNotFoundError(f"Image not found at {img_path}")
            
        # Letterbox
        img, ratio, pad = self.letterbox(img_raw)
        
        # BGR -> RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Add Batch Dim
        input_data = np.expand_dims(img, axis=0)
        
        # DYNAMIC TYPE HANDLING
        if self.in_dtype == np.float32:
            # Float32 Model: Normalize 0-1
            input_data = input_data.astype(np.float32) / 255.0
        elif self.in_dtype in [np.uint8, np.int8]:
            # Quantized Model: Keep as Integer
            # (Some int8 models require offset, usually uint8 is direct)
            input_data = input_data.astype(self.in_dtype)
            
        return input_data, img_raw, ratio, pad

    def get_tensor_dequantized(self, index):
        """Fetches a tensor and automatically dequantizes it if needed."""
        tensor = self.interpreter.get_tensor(index)
        
        # Find the details for this tensor
        detail = next(d for d in self.output_details if d['index'] == index)
        scale, zero_point = detail['quantization']
        
        # If scale is > 0, it means the tensor is quantized
        if scale > 0:
            # Formula: (q - zero_point) * scale
            return (tensor.astype(np.float32) - zero_point) * scale
        
        # Otherwise, it's already float
        return tensor

    def run(self, img_path, save_path="output.jpg"):
        # 1. Preprocess
        input_data, original_img, ratio, pad = self.preprocess(img_path)
        
        # 2. Inference
        self.interpreter.set_tensor(self.input_index, input_data)
        
        t0 = time.perf_counter_ns()
        self.interpreter.invoke()
        t1 = time.perf_counter_ns()
        print(f"Inference Time: {(t1 - t0) / 1e6:.2f} ms")
        
        # 3. Fetch & Dequantize
        geo = self.get_tensor_dequantized(self.idx_geo)     # (1, 8400, 8)
        score = self.get_tensor_dequantized(self.idx_score) # (1, 8400, 1)
        cls = self.get_tensor_dequantized(self.idx_class)   # (1, 8400, 1)
        
        # 4. Post-Process
        results = self.postprocess(geo, score, cls, ratio, pad)
        
        print(f"Found {len(results)} objects.")
        
        # 5. Draw & Save
        for res in results:
            self.draw_box(original_img, res)
            
        cv2.imwrite(save_path, original_img)
        print(f"Result saved to {save_path}")

    def postprocess(self, geo, score, cls, ratio, pad):
        # Squeeze
        geo = np.squeeze(geo)
        score = np.squeeze(score)
        cls = np.squeeze(cls)
        
        pad_w, pad_h = pad

        # Filter Confidence
        valid_mask = score > self.conf
        if not np.any(valid_mask): return []

        geo = geo[valid_mask]
        score = score[valid_mask]
        cls = cls[valid_mask]

        # Prepare for NMS
        rrects = []
        for i in range(len(geo)):
            # 8 coords -> 4 points (x,y)
            pts = geo[i].reshape((4, 2))
            
            # Undo Letterbox
            pts[:, 0] -= pad_w
            pts[:, 1] -= pad_h
            pts /= ratio
            
            # To Rotated Rect
            rrects.append(cv2.minAreaRect(pts.astype(np.float32)))

        # NMS
        indices = cv2.dnn.NMSBoxesRotated(
            bboxes=rrects,
            scores=score.tolist(),
            score_threshold=self.conf,
            nms_threshold=self.iou
        )
        
        final_results = []
        if len(indices) > 0:
            for i in indices.flatten():
                final_results.append({
                    "rrect": rrects[i],
                    "score": score[i],
                    "class_id": int(cls[i])
                })
        return final_results

    def draw_box(self, img, res):
        rrect = res['rrect']
        score = res['score']
        cid = res['class_id']
        
        # Box
        box = np.int32(cv2.boxPoints(rrect))
        color = [int(c) for c in self.colors[cid % len(self.colors)]]
        cv2.drawContours(img, [box], 0, color, 2)
        
        # Label
        label = f"{COCO_CLASSES[cid] if cid < len(COCO_CLASSES) else cid} {score:.2f}"
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        
        cx, cy = int(rrect[0][0]), int(rrect[0][1])
        cv2.rectangle(img, (cx, cy - h - 5), (cx + w, cy), color, -1)
        cv2.putText(img, label, (cx, cy - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Universal OBB TFLite Runner")
    parser.add_argument("model", help="Path to .tflite model (Float32 or Quantized)")
    parser.add_argument("image", help="Path to input image")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence Threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="IOU Threshold")
    parser.add_argument("--output", default="result.jpg", help="Output filename")
    
    args = parser.parse_args()
    
    detector = UniversalOBBDetector(args.model, args.conf, args.iou)
    detector.run(args.image, args.output)