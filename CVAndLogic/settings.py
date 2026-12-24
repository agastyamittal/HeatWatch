import os
from dotenv import load_dotenv

load_dotenv()

SERIAL_PORT = 'COM3'
BAUD_RATE = 9600
TEMP_THRESHOLD = 10.0    ## set this low for testing purposes, set to realistic threshold
CAMERA_INDEX = 0
MODEL_BACKEND    = 'yolov8'
YOLOV8_WEIGHTS   = '../yolov8n.pt'
MODEL_CHECKPOINT = '../checkpoint.pth.tar'
CONF_THRESHOLD   = 0.6
DETECT_CONFIRM_ON  = 1
DETECT_CONFIRM_OFF = 12
TWILIO_SID = os.getenv('TWILIO_ACCOUNT_SID')
TWILIO_TOKEN = os.getenv('TWILIO_AUTH_TOKEN')
TWILIO_FROM = os.getenv('TWILIO_FROM')
TWILIO_TO = os.getenv('TWILIO_TO')
ALERT_COOLDOWN_SECONDS = 30
DAILY_SMS_CAP = 40