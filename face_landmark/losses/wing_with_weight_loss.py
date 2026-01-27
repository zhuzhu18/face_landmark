import math
import torch
import torch.nn as nn
from face_landmark.utils.registry import LOSS_REGISTRY


@LOSS_REGISTRY.register()
class WingWeightLoss(nn.Module):
    def __init__(self, w=10.0, epsilon=2.0):
        super(WingWeightLoss, self).__init__()
        self.w = w
        self.epsilon = epsilon
        self.C = w - w * math.log(1 + w / epsilon)

    def forward(self, pred, target, weight):
        diff = target - pred
        abs_diff = torch.abs(diff)
        flag = (abs_diff < self.w).float()
        loss = flag * self.w * torch.log(1 + abs_diff / self.epsilon) + \
               (1 - flag) * (abs_diff - self.C)
        return torch.mean(loss * weight)
