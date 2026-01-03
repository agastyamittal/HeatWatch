import cv2

class Camera:
    def __init__(self, camera_index=0):
        self.cam = cv2.VideoCapture(camera_index)
        self.cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        if not self.cam.isOpened():
            raise RuntimeError(f"Could not open camera with index {camera_index}")

    def get_frame(self):
        ret, frame = self.cam.read()
        if not ret:
            print("Warning: Failed to grab frame from camera")
            return None
        return frame

    def release(self):
        if self.cam.isOpened():
            self.cam.release()
        cv2.destroyAllWindows()
