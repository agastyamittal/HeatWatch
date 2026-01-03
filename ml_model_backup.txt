from ultralytics import YOLO
import cv2

class MLModel:
    def __init__(self, model_name='yolov8n.pt'):
        self.model = YOLO(model_name)

    def infer(self, frame):
        results = self.model(frame)
        return results[0]

    def draw_boxes(self, frame, results):
        annotated_frame = results.plot()
        return annotated_frame
