import torch.nn as nn
import torch.nn.functional as F
from face_landmark.utils.registry import LOSS_REGISTRY


@LOSS_REGISTRY.register()
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred, target):
        # 计算二元交叉熵
        bce = F.binary_cross_entropy(pred, target, reduction='none')

        # 计算pt
        pt = pred * target + (1 - pred) * (1 - target)

        # 计算alpha权重
        alpha = self.alpha * target + (1 - self.alpha) * (1 - target)

        # 计算focal loss
        weight = alpha * (1 - pt) ** self.gamma
        loss = (weight * bce).mean()

        return loss

