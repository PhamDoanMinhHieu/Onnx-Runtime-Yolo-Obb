import onnxruntime as ort
import cv2
import numpy as np
import time
from typing import Tuple, List, Dict

import onnxruntime as ort
import cv2
import numpy as np
import time
from typing import Tuple, List, Dict

class YOLO_v11_OBB:
    """Optimized YOLOv11 OBB detector with Letterbox and Vectorized operations"""
    
    def __init__(self, model_path: str, classes: dict, target_size: int):
        self.onnx_model = ort.InferenceSession(
            path_or_bytes=model_path,
            providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
        )
        self.classes = classes
        self.target_size = target_size
        self.colors = np.random.randint(0, 255, size=(len(classes), 3), dtype='uint8')
        self.conf_thresh = 0.8
        self.iou_thresh = 0.3
        self.timing_stats = {
            'preprocessing': [],
            'inference': [],
            'postprocessing': [],
            'drawing': [],
            'total': []
        }

    def letterbox(self, im, new_shape=(1024, 1024), color=(114, 114, 114), auto=False, scaleup=True, stride=32):
        """Resize image to a 32-pixel-multiple rectangle while maintaining aspect ratio"""
        shape = im.shape[:2]  # current shape [height, width]
        if isinstance(new_shape, int):
            new_shape = (new_shape, new_shape)

        # Scale ratio (new / old)
        r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
        if not scaleup:
            r = min(r, 1.0)

        # Compute padding
        new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
        dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
        
        dw /= 2  # divide padding into 2 sides
        dh /= 2

        if shape[::-1] != new_unpad:  # resize
            im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)
        
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        
        im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
        return im, r, (dw, dh)

    def preprocessing(self, img: np.ndarray):
        """Preprocessing pipeline using Letterbox"""
        # Apply letterboxing instead of simply resizing.
        img_padded, ratio, (dw, dh) = self.letterbox(img, new_shape=self.target_size)
        
        # Convert color space from BGR to RGB
        img_rgb = cv2.cvtColor(img_padded, cv2.COLOR_BGR2RGB)
        
        # Normalize and reverse (H, W, C) -> (1, C, H, W)
        img_tensor = (img_rgb.transpose(2, 0, 1)[np.newaxis, ...] / 255.0).astype(np.float32)
        
        return img_tensor, ratio, (dw, dh)

    def postprocess(self, outputs, ratio, pad):
        """Vectorized postprocessing with coordinate recovery for Letterbox"""
        dw, dh = pad
        
        # Extract components
        boxes_xywh = outputs[:, :4]
        class_scores = outputs[:, 4:-1]
        angles = outputs[:, -1]
        
        # Predict class and confidence
        class_ids = np.argmax(class_scores, axis=1)
        confidences = np.max(class_scores, axis=1)
        
        # Filter by confidence
        mask = confidences > self.conf_thresh
        if not mask.any():
            return []
        
        boxes_xywh, angles, class_ids, confidences = (
            boxes_xywh[mask], angles[mask], class_ids[mask], confidences[mask]
        )
        
        # Recovery coordinates: (x, y, w, h)
        boxes_xywh[:, 0] -= dw  # x center
        boxes_xywh[:, 1] -= dh  # y center
        boxes_xywh /= ratio     # scale all (x, y, w, h)
        
        angles_deg = np.degrees(angles)
        
        # Prepare rotated boxes for NMS
        rotated_boxes = [
            ((x, y), (w, h), a) 
            for (x, y, w, h), a in zip(boxes_xywh, angles_deg)
        ]
        
        indices = cv2.dnn.NMSBoxesRotated(
            rotated_boxes, confidences.tolist(), 
            self.conf_thresh, self.iou_thresh
        )
        
        if len(indices) == 0:
            return []
        
        indices = indices.flatten()
        return [
            {
                "box": rotated_boxes[i],
                "score": float(confidences[i]),
                "class_id": int(class_ids[i]),
                "label": self.classes.get(int(class_ids[i]), "Unknown")
            }
            for i in indices
        ]
    
    def draw_results(self, img, detections):
        """Optimized drawing"""
        for det in detections:
            box, score, class_id, label = (
                det["box"], det["score"], det["class_id"], det["label"]
            )
            color = tuple(map(int, self.colors[class_id]))
            points = np.int32(cv2.boxPoints(box))
            
            cv2.drawContours(img, [points], 0, color, 2)
            
            text = f"{label}: {score:.2f}"
            # Use the highest point to draw the text.
            txt_pos = tuple(points[np.argmin(points[:, 1])] + [0, -5])
            (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(img, (txt_pos[0], txt_pos[1] - h), (txt_pos[0] + w, txt_pos[1]), color, -1)
            cv2.putText(img, text, txt_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return img
    
    def predict(self, image_path: str, conf_thresh: float = 0.8, 
                iou_thresh: float = 0.3, draw_results: bool = True):
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        
        t_total = time.perf_counter()
        img_bgr = cv2.imread(image_path)
        if img_bgr is None:
            print(f"Error: Could not read image {image_path}")
            return []

        # 1. Preprocessing
        t0 = time.perf_counter()
        img_tensor, ratio, pad = self.preprocessing(img_bgr)
        t_preprocess = (time.perf_counter() - t0) * 1000
        
        # 2. Inference
        t0 = time.perf_counter()
        outputs = self.onnx_model.run(None, {"images": img_tensor})[0][0].T
        t_inference = (time.perf_counter() - t0) * 1000
        
        # 3. Postprocess
        t0 = time.perf_counter()
        detections = self.postprocess(outputs, ratio, pad)
        t_postprocess = (time.perf_counter() - t0) * 1000
        
        # 4. Draw
        t_draw = 0.0
        if draw_results:
            t0 = time.perf_counter()
            res_img = self.draw_results(img_bgr.copy(), detections)
            cv2.imwrite("outputs/onnx_obb_.jpg", res_img)
            t_draw = (time.perf_counter() - t0) * 1000
        
        t_total_time = (time.perf_counter() - t_total) * 1000
        
        # Lưu và in log (giữ nguyên logic cũ của bạn)
        self.timing_stats['preprocessing'].append(t_preprocess)
        self.timing_stats['inference'].append(t_inference)
        self.timing_stats['postprocessing'].append(t_postprocess)
        self.timing_stats['drawing'].append(t_draw)
        self.timing_stats['total'].append(t_total_time)
        
        print(f"\nSpeed: {t_preprocess:.1f}ms preprocess, {t_inference:.1f}ms inference, {t_postprocess:.1f}ms postprocess")
        return detections

# Example usage
if __name__ == "__main__":
    
    # DEFINE IN HERE
    CLASSES = {
    }
    
    detector = YOLO_v11_OBB(
        model_path="", # Define model path in here
        classes=CLASSES,
        target_size=1024
    )
    
    detections = detector.predict(
        image_path="", # Define image path in here
        conf_thresh=0.8,
        iou_thresh=0.3
    )
    
    # Print statistics after multiple runs
    # detector.print_stats()