import torch
import torch.nn as nn
import torch.nn.functional as F
from .loss_util import weighted_loss
from face_landmark.utils.registry import LOSS_REGISTRY

_reduction_modes = ['none', 'mean', 'sum']


@weighted_loss
def focal_loss_multiclass(logits, targets, alpha=None, gamma=2.0):
    """
    多分类 Focal Loss（logits 版）
    logits: (N, C, ...) 未经过 softmax 的分数
    targets: (N, ...) 每个样本的类别索引 [0..C-1]
    alpha: None | float | Tensor(shape [C])，类别权重
    - None 表示不加权
    - float 表示对所有类别同一缩放（通常用 Tensor 每类不同权重更有意义）
    - Tensor 表示每个类别的权重（会按目标类别索引选择）
    gamma: 聚焦参数
    """
    # 计算 log_softmax
    log_probs = F.log_softmax(logits, dim=1)      # (N, num_class)
    # 选择目标类别的 log 概率
    gather_idx = targets.unsqueeze(1)       # (N, 1)
    log_pt = log_probs.gather(dim=1, index=gather_idx).squeeze(1)   # (N, num_class)->(N, )

    pt = log_pt.exp()      # (N, )

    # alpha 处理
    if alpha is None:
        alpha_t = 1.0
    else:
        if isinstance(alpha, torch.Tensor):
            # 每类不同权重
            if alpha.device != logits.device:
                alpha = alpha.to(logits.device)
            alpha_t = alpha[targets]
        else:
            # 标量
            alpha_t = float(alpha)

    loss = - alpha_t * (1 - pt).pow(gamma) * log_pt      # (N, )
    return loss

@LOSS_REGISTRY.register()
class MultiClassFocalLoss(nn.Module):
    """MSE (L2) loss.

    Args:
        loss_weight (float): Loss weight for MSE loss. Default: 1.0.
        reduction (str): Specifies the reduction to apply to the output.
            Supported choices are 'none' | 'mean' | 'sum'. Default: 'mean'.
    """

    def __init__(self, alpha=None, gamma=2.0, loss_weight=1.0, reduction='mean'):
        super(MultiClassFocalLoss, self).__init__()
        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. Supported ones are: {_reduction_modes}')

        self.alpha = alpha
        self.gamma = gamma
        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred, target, weight=None, **kwargs):
        """
        Args:
            pred (Tensor): of shape (N, C). Predicted tensor.
            target (Tensor): of shape (N, ). Ground truth tensor.
            weight (Tensor, optional): of shape (N, C). Element-wise weights. Default: None.
        """
        return self.loss_weight * focal_loss_multiclass(pred, target, alpha=self.alpha, gamma=self.gamma, weight=weight, reduction=self.reduction)
