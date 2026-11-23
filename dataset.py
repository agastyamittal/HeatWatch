import numpy as np
import os
import pandas as pd
import torch
from PIL import Image, ImageFile
from torch.utils.data import Dataset
from utils import iou_width_height as iou

ImageFile.LOAD_TRUNCATED_IMAGES = True

class YoloDataset(Dataset):
    def __init__(self, csvfile, img_dir, label_dir, anchors, img_size=416,gridS=[13,26,52], classes=20, transform=None):
        self.annotations = pd.read_csv(csvfile, header=None)
        if not str(self.annotations.iloc[0, 1]).endswith(".txt"):
            self.annotations = self.annotations.iloc[1:].reset_index(drop=True)
        self.img_dir = img_dir
        self.label_dir = label_dir
        self.tranforms = transform
        self.grid_sizes = gridS
        self.anchors = torch.tensor(anchors[0] + anchors[1] + anchors[2])
        self.num_anchors = self.anchors.shape[0]
        self.num_anchors_per_s = self.num_anchors // 3
        self.classes = classes
        self.ignore_iou_thresh = 0.5

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, index):
        label_path = os.path.join(self.label_dir, self.annotations.iloc[index, 1])
        bboxes = np.roll(np.loadtxt(fname= label_path, delimiter=" ", ndmin=2),4,axis=1 ).tolist()
        img_path = os.path.join(self.img_dir, self.annotations.iloc[index, 0])
        image = np.array(Image.open(img_path).convert("RGB"))

        if self.tranforms:
            augmentations = self.tranforms(image = image, bboxes = bboxes)
            image = augmentations["image"]
            bboxes = augmentations["bboxes"]
        targets = [torch.zeros((self.num_anchors // 3, S, S, 6)) for S in self.grid_sizes]
        for box in bboxes:
            iou_anchors = iou(torch.tensor(box[2:4]), self.anchors)
            anchor_indices = iou_anchors.argsort(descending = True, dim=0)
            x,y,width,height,class_label = box
            has_anchor = [False, False, False]
            for anchorI in anchor_indices:
                scaleI = anchorI // self.num_anchors_per_s
                anchorOS = anchorI % self.num_anchors_per_s
                S = self.grid_sizes[scaleI]
                i, j = int(S*y), int(S*x)
                anchor_taken = targets[scaleI][anchorOS, i, j, 0]
                if not anchor_taken and not has_anchor[scaleI]:
                    targets[scaleI][anchorOS, i, j, 0] = 1
                    x_cell, y_cell = S*x - j, S*y - i
                    width_cell, height_cell = (width*S, height*S)
                    box_coords = torch.tensor([x_cell, y_cell, width_cell, height_cell])
                    targets[scaleI][anchorOS, i, j, 1:5] = box_coords
                    targets[scaleI][anchorOS, i, j, 5] = int(class_label)
                    has_anchor[scaleI] = True
                elif not anchor_taken and iou_anchors[anchorI] > self.ignore_iou_thresh:
                    targets[scaleI][anchorOS, i, j, 0] = -1
        return image, tuple(targets)