import time
import cv2
from camera import Camera
from serial_reader import SerialReader
from ml_model import MLModel
from notify import Notify
import config

def should_notify(temp_too_high, detected_classes):
    TRIGGER_CLASSES = ['person', 'dog', 'cat']
    has_trigger = any(cls in TRIGGER_CLASSES for cls in detected_classes)
    return temp_too_high and has_trigger

def main():
    
    NOTIFICATION_INTERVALS = [0, 10, 20, 30, 40, 50] ##super quick for testing, some real intervals could be: 0,60,120,180,240,300

    last_high_temp_start = None
    notifications_sent = 0
    authorities_notified = False
    last_high_temp = False
    
    camera = Camera(camera_index=config.CAMERA_INDEX)
    serial_reader = SerialReader(config.SERIAL_PORT, config.BAUD_RATE)
    ml_model = MLModel()
    notify = Notify()

    try:
        while True:
            frame = camera.get_frame()
            if frame is None:
                print("No frame captured, retrying...")
                continue
            temp = serial_reader.read_temperature()

            results = ml_model.infer(frame)
            annotated_frame = ml_model.draw_boxes(frame, results)

            detected_classes = []
            class_names = results.names
            result = results[0]
            class_ids = result.boxes.cls.cpu().numpy()
            for cls_id in class_ids:
                detected_classes.append(class_names[int(cls_id)])
            detected_classes = list(set(detected_classes))
                
            now = time.time()
            
            if temp is not None:
                is_high_temp = temp > config.TEMP_THRESHOLD
            else:
                is_high_temp = last_high_temp
                
            if should_notify(is_high_temp, detected_classes):
                if last_high_temp_start is None:
                    last_high_temp_start = now
                    notifications_sent = 0
                    authorities_notified = False
                    last_high_temp = True

                elapsed = now - last_high_temp_start

                if notifications_sent < len(NOTIFICATION_INTERVALS):
                    if elapsed >= NOTIFICATION_INTERVALS[notifications_sent]:
                        if elapsed >= 50 and not authorities_notified:
                            notify.send_alert("High temperature sustained for 5 minutes! Notifying authorities.")
                            authorities_notified = True
                            notify.send_alert("Authorities notified.")
                        else:
                            notify.send_alert(f"High temperature alert: {temp:.2f}°C")
                            print(f"Notification sent at {int(elapsed)} seconds.")
                        notifications_sent += 1
            else:
                if last_high_temp_start is not None:
                    notify.send_alert("Temperature or detection condition reset.")
                last_high_temp_start = None
                notifications_sent = 0
                authorities_notified = False
                last_high_temp=False

            cv2.imshow('Camera feed with bounding boxes', annotated_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        camera.release()
        serial_reader.close()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
