import time
import cv2
from camera import Camera
from serial_reader import SerialReader
from ml_model import MLModel
from notify import Notify
import settings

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
    trigger_state = False
    pending = 0
    
    camera = Camera(camera_index=settings.CAMERA_INDEX)
    serial_reader = SerialReader(settings.SERIAL_PORT, settings.BAUD_RATE)
    ml_model = MLModel()
    notify = Notify()

    try:
        while True:
            frame = camera.get_frame()
            if frame is None:
                print("No frame captured, retrying...")
                continue
            temp = serial_reader.read_temperature()

            detections = ml_model.infer(frame)
            annotated_frame = ml_model.draw_boxes(frame, detections)
            detected_classes = list({ml_model.class_name(d[0]) for d in detections})
                
            now = time.time()
            
            if temp is not None:
                is_high_temp = temp > settings.TEMP_THRESHOLD
                last_high_temp = is_high_temp
            else:
                is_high_temp = last_high_temp
            
            raw = should_notify(is_high_temp, detected_classes)
            need = settings.DETECT_CONFIRM_ON if raw else settings.DETECT_CONFIRM_OFF
            if raw != trigger_state:
                pending += 1
                if pending >= need:
                    trigger_state = raw
                    pending = 0
            else:
                pending = 0
                
            if trigger_state:
                if last_high_temp_start is None:
                    last_high_temp_start = now
                    notifications_sent = 0
                    authorities_notified = False

                elapsed = now - last_high_temp_start

                if notifications_sent < len(NOTIFICATION_INTERVALS):
                    if elapsed >= NOTIFICATION_INTERVALS[notifications_sent]:
                        if elapsed >= 50 and not authorities_notified:
                            notify.send_alert("High temperature sustained for 5 minutes! Notifying authorities.")
                            authorities_notified = True
                            notify.send_alert("Authorities notified.")
                        else:
                            temp_str = f"{temp:.2f}°C" if temp is not None else "unknown"
                            notify.send_alert(f"High temperature alert: {temp_str}")
                            print(f"Notification sent at {int(elapsed)} seconds.")
                        notifications_sent += 1
            else:
                if last_high_temp_start is not None:
                    notify.send_alert("Temperature or detection condition reset.")
                last_high_temp_start = None
                notifications_sent = 0
                authorities_notified = False

            cv2.imshow('Camera feed with bounding boxes', annotated_frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        camera.release()
        serial_reader.close()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
