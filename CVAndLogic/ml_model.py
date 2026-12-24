from ultralytics import YOLO
import cv2
import os
import sys
import settings

CUSTOM_YOLO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'customYolo'))

class MLModel:
    def __init__(self, model_name='yolov8n.pt'):
        self.backend = settings.MODEL_BACKEND
        if self.backend == 'yolov8':
            self.model = YOLO(settings.YOLOV8_WEIGHTS)
            self.names = self.model.names
        elif self.backend == 'customyolo':
            if CUSTOM_YOLO not in sys.path:
                sys.path.insert(0, CUSTOM_YOLO)
            import config as cy_config
            import detect
            self._detect = detect
            self.model = detect.load_model(settings.MODEL_CHECKPOINT)
            self.names = cy_config.PASCAL_CLASSES         # list
        else:
            raise ValueError(f"unknown MODEL_BACKEND {self.backend!r}")
    
    def class_name(self, cls_id):
        return self.names[int(cls_id)]
    
    def infer(self, frame_bgr):
        if self.backend == 'yolov8':
            r = self.model(frame_bgr, conf=settings.CONF_THRESHOLD, verbose=False)[0]
            if r.boxes is None or len(r.boxes) == 0:
                return []
            return [[float(c), float(p), *map(float, b)] for c, p, b in zip(r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.xywhn.cpu().numpy())]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        return self._detect.predict(self.model, rgb, conf=settings.CONF_THRESHOLD)
    
    def draw_boxes(self, frame, detections):
        out = frame.copy()
        h, w = out.shape[:2]
        for cls_id, conf, cx, cy, bw, bh in detections:
            x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
            x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(out, f"{self.class_name(cls_id)} {conf:.2f}", (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
        return out