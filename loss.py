import torch
import torch.nn as nn

from utils import intersection_over_union

class YoloLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()
        self.bce = nn.BCEWithLogitsLoss()
        self.entropy = nn.CrossEntropyLoss()
        self.sigmoid = nn.Sigmoid()
        self.lamba_class = 1
        self.lambda_noObj = 10
        self.lambda_obj = 1
        self.lamdaBox = 10

    def forward(self, predictions, target, anchors):
        obj = target[..., 0] == 1
        noObj = target[..., 0] == 0
        no_object_loss = self.bce((predictions[..., 0:1][noObj]), (target[..., 0:1][noObj]),)
        anchors = anchors.reshape(1,3,1,1,2)
        boxPreds = torch.cat([self.sigmoid(predictions[..., 1:3]),torch.exp(predictions[..., 3:5]) * anchors], dim=-1)
        ious = intersection_over_union(boxPreds[obj], target[..., 1:5][obj]).detach()
        object_loss = self.bce((predictions[..., 0:1][obj]), (ious * target[..., 0:1][obj]))
        predictions[..., 1:3] = self.sigmoid(predictions[..., 1:3])
        target[..., 3:5] = torch.log((1e-16 + target[..., 3:5]/anchors))
        box_loss = self.mse(predictions[..., 1:5][obj], target[..., 1:5][obj])
        class_loss = self.entropy((predictions[..., 5:][obj]), (target[..., 5][obj].long()),)
        return (self.lamdaBox * box_loss + self.lamba_class * class_loss + self.lambda_noObj * no_object_loss + self.lambda_obj * object_loss)