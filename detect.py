import os
import numpy as np
import torch
from PIL import Image, ImageFile, ImageOps
import config
from model import Yolov3
from utils import cells_to_bboxes, find_checkpoint, non_max_suppression, plot_image
ImageFile.LOAD_TRUNCATED_IMAGES = True
IMAGE_PATH = "/content/input.jpg" if config.IS_COLAB else "PASCAL_VOC/images/000001.jpg"
WEIGHTS    = config.CHECKPOINT_FILE
CONF       = 0.6
TOPK       = 300
OUT_PATH   = None

def confidence(box):
    return box[1]

def undo_letterbox(boxes, W, H):
    r = config.IMAGE_SIZE / max(W, H)
    nw, nh = round(W * r), round(H * r)
    pad_x =(config.IMAGE_SIZE - nw) // 2
    pad_y =(config.IMAGE_SIZE - nh) // 2
    mapped = []
    for box in boxes:
        class_pred, conf, cx, cy, bw, bh = box
        cx = (cx * config.IMAGE_SIZE - pad_x) / nw
        cy = (cy * config.IMAGE_SIZE - pad_y) / nh
        bw = bw * config.IMAGE_SIZE /nw
        bh = bh * config.IMAGE_SIZE /nh
        mapped.append([class_pred, conf, cx, cy, bw, bh])
    return mapped

def print_boxes(boxes, W, H):
    if not boxes:
        print(f"no detections above {CONF}")
        return
    for box in boxes:
        class_pred, conf, cx, cy, bw, bh = box
        x1, y1 = (cx - bw / 2) * W, (cy - bh / 2) * H
        x2, y2 = (cx + bw / 2) * W, (cy + bh / 2) * H
        name = config.PASCAL_CLASSES[int(class_pred)]
        print(f"{name:12s} {conf:.3f}  ({x1:.0f}, {y1:.0f}) to ({x2:.0f}, {y2:.0f})")

def load_model(weights=None):
    path, ckpt = find_checkpoint([weights or WEIGHTS, config.DRIVE_CHECKPOINT_FILE, config.DRIVE_CHECKPOINT_PREV])
    if path is None:
        raise SystemExit(f"no readable checkpoint at {weights or WEIGHTS}")
    model = Yolov3(num_classes=config.NUM_CLASSES).to(config.DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    print(f"Loaded {path} on {config.DEVICE}")
    return model

def predict(model, img_rgb, conf=CONF, topk=TOPK):
    H, W, _ = img_rgb.shape
    x = config.test_transforms(image=img_rgb, bboxes=[])["image"].unsqueeze(0).to(config.DEVICE)     
    with torch.no_grad():
        out = model(x)
    boxes = []
    for i in range(3):
        S = out[i].shape[2]
        anchor = torch.tensor(config.ANCHORS[i] , device=config.DEVICE) * S
        boxes += cells_to_bboxes(out[i], anchor, S=S, is_preds=True)[0]
    boxes = sorted(boxes, key=confidence, reverse=True)[:topk]
    boxes = non_max_suppression(boxes, iou_threshold=config.NMS_IOU_THRESH, threshold=conf, box_format="midpoint")
    return undo_letterbox(boxes, W, H)

def main():
    img = np.array(ImageOps.exif_transpose(Image.open(IMAGE_PATH)).convert("RGB"))
    H, W, _ = img.shape
    model = load_model()
    boxes = predict(model, img)
    print_boxes(boxes, W, H)
    out_path = OUT_PATH
    if out_path is None:
        stem, _ = os.path.splitext(os.path.basename(IMAGE_PATH))
        out_path = f"{stem}_pred.jpg"
    plot_image(img, boxes, save_path=out_path)
    print(f"wrote {out_path}")
    
if __name__ == "__main__":
    main()