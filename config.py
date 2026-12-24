import albumentations as A
import cv2
import torch

from albumentations.pytorch import ToTensorV2

import os
IS_COLAB = os.path.isdir("/content")
if IS_COLAB:
    DATASET = "/content/PASCAL_VOC"
    BATCH_SIZE = 16
    NUM_WORKERS = 2
    CKPT_DIR = "/content/ckpt"
    DRIVE_CKPT_DIR = "/content/drive/MyDrive/yolo_ckpt"
else:
    DATASET = "PASCAL_VOC"
    BATCH_SIZE = 8
    NUM_WORKERS = 4
    CKPT_DIR = "."
    DRIVE_CKPT_DIR = None
OVERFIT_CHECK = False

LOAD_MODEL = True
SAVE_MODEL = True
DRIVE_SAVE_EVERY = 5
EVAL_EVERY = 10
EVAL_MAX_BATCHES = 32
CHECKPOINT_FILE = os.path.join(CKPT_DIR, "checkpoint.pth.tar")
DRIVE_CHECKPOINT_FILE = (os.path.join(DRIVE_CKPT_DIR, "checkpoint.pth.tar") if DRIVE_CKPT_DIR else None)
DRIVE_CHECKPOINT_PREV = (os.path.join(DRIVE_CKPT_DIR, "checkpoint_prev.pth.tar") if DRIVE_CKPT_DIR else None)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
IMAGE_SIZE = 416
NUM_CLASSES = 20
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 0 #1e-4
NUM_EPOCHS = 50 if OVERFIT_CHECK else 100
TRAIN_CSV = "/100examples.csv" if OVERFIT_CHECK else "/train.csv"
TEST_CSV = "/100examples.csv" if OVERFIT_CHECK else "/test.csv"
CONF_THRESHOLD = 0.4 if OVERFIT_CHECK else 0.6
MAP_IOU_THRESH = 0.5
NMS_IOU_THRESH = 0.45
S = [IMAGE_SIZE // 32, IMAGE_SIZE // 16, IMAGE_SIZE // 8]
PIN_MEMORY = True
IMG_DIR = DATASET + "/images/"
LABEL_DIR = DATASET + "/labels/"

ANCHORS = [
    [(0.28, 0.22), (0.38, 0.48), (0.9, 0.78)],
    [(0.07, 0.15), (0.15, 0.11), (0.14, 0.29)],
    [(0.02, 0.03), (0.04, 0.07), (0.08, 0.06)],]

scale = 1.1
train_transforms = A.Compose(
    [
        A.LongestMaxSize(max_size=int(IMAGE_SIZE * scale)),
        A.PadIfNeeded(min_height=int(IMAGE_SIZE * scale), min_width=int(IMAGE_SIZE * scale), border_mode=cv2.BORDER_CONSTANT,),
        A.RandomCrop(width=IMAGE_SIZE, height=IMAGE_SIZE),
        A.ColorJitter(brightness=0.6, contrast=0.6, saturation=0.6, hue=0.6, p=0.4),
        A.OneOf([A.ShiftScaleRotate(rotate_limit=20, p=0.5, border_mode=cv2.BORDER_CONSTANT), A.Affine(shear=15, p=0.5, border_mode=cv2.BORDER_CONSTANT),], p=1.0, ),
        A.HorizontalFlip(p=0.5),
        A.Blur(p=0.1),
        A.CLAHE(p=0.1),
        A.Posterize(p=0.1),
        A.ToGray(p=0.1),
        A.ChannelShuffle(p=0.05),
        A.Normalize(mean=[0, 0, 0], std=[1, 1, 1], max_pixel_value=255,),
        ToTensorV2(),],
    bbox_params=A.BboxParams(format="yolo", min_visibility=0.4, label_fields=[],clip=True,),)
test_transforms = A.Compose(
    [
        A.LongestMaxSize(max_size=IMAGE_SIZE),
        A.PadIfNeeded(
            min_height=IMAGE_SIZE, min_width=IMAGE_SIZE, border_mode=cv2.BORDER_CONSTANT),
        A.Normalize(mean=[0, 0, 0], std=[1, 1, 1], max_pixel_value=255,),
        ToTensorV2(),],
    bbox_params=A.BboxParams(format="yolo", min_visibility=0.4, label_fields=[],clip=True,),)

if OVERFIT_CHECK:
    train_transforms = test_transforms

PASCAL_CLASSES = [
    "aeroplane",
    "bicycle",
    "bird",
    "boat",
    "bottle",
    "bus",
    "car",
    "cat",
    "chair",
    "cow",
    "diningtable",
    "dog",
    "horse",
    "motorbike",
    "person",
    "pottedplant",
    "sheep",
    "sofa",
    "train",
    "tvmonitor"]

COCO_LABELS = ['person',
 'bicycle',
 'car',
 'motorcycle',
 'airplane',
 'bus',
 'train',
 'truck',
 'boat',
 'traffic light',
 'fire hydrant',
 'stop sign',
 'parking meter',
 'bench',
 'bird',
 'cat',
 'dog',
 'horse',
 'sheep',
 'cow',
 'elephant',
 'bear',
 'zebra',
 'giraffe',
 'backpack',
 'umbrella',
 'handbag',
 'tie',
 'suitcase',
 'frisbee',
 'skis',
 'snowboard',
 'sports ball',
 'kite',
 'baseball bat',
 'baseball glove',
 'skateboard',
 'surfboard',
 'tennis racket',
 'bottle',
 'wine glass',
 'cup',
 'fork',
 'knife',
 'spoon',
 'bowl',
 'banana',
 'apple',
 'sandwich',
 'orange',
 'broccoli',
 'carrot',
 'hot dog',
 'pizza',
 'donut',
 'cake',
 'chair',
 'couch',
 'potted plant',
 'bed',
 'dining table',
 'toilet',
 'tv',
 'laptop',
 'mouse',
 'remote',
 'keyboard',
 'cell phone',
 'microwave',
 'oven',
 'toaster',
 'sink',
 'refrigerator',
 'book',
 'clock',
 'vase',
 'scissors',
 'teddy bear',
 'hair drier',
 'toothbrush']
