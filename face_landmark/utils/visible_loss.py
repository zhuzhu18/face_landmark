"""
关键点可见性损失函数
用于姿态估计任务中预测关键点的可见性
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class KeypointVisibilityLoss(nn.Module):
    """
    关键点可见性损失函数

    支持多种损失类型：
    - binary_cross_entropy: 二元交叉熵损失
    - focal_loss: Focal Loss，用于处理类别不平衡
    - weighted_bce: 加权二元交叉熵损失
    """

    def __init__(self, loss_type='binary_cross_entropy', focal_alpha=0.25, focal_gamma=2.0):
        """
        初始化损失函数

        Args:
            loss_type (str): 损失类型，可选 'binary_cross_entropy', 'focal_loss', 'weighted_bce'
            focal_alpha (float): Focal Loss的alpha参数，用于平衡正负样本
            focal_gamma (float): Focal Loss的gamma参数，用于调整难易样本的权重
        """
        super(KeypointVisibilityLoss, self).__init__()
        self.loss_type = loss_type
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma

    def binary_cross_entropy_loss(self, pred_visibility, gt_visibility):
        """
        标准二元交叉熵损失

        Args:
            pred_visibility (torch.Tensor): 预测的可见性概率 [batch_size, num_keypoints]
            gt_visibility (torch.Tensor): 真实的可见性标签 [batch_size, num_keypoints]

        Returns:
            torch.Tensor: 损失值
        """
        loss = F.binary_cross_entropy(pred_visibility, gt_visibility, reduction='mean')
        return loss

    def focal_loss(self, pred_visibility, gt_visibility):
        """
        Focal Loss，用于处理类别不平衡问题

        Args:
            pred_visibility (torch.Tensor): 预测的可见性概率 [batch_size, num_keypoints]
            gt_visibility (torch.Tensor): 真实的可见性标签 [batch_size, num_keypoints]

        Returns:
            torch.Tensor: 损失值
        """
        # 计算二元交叉熵
        bce = F.binary_cross_entropy(pred_visibility, gt_visibility, reduction='none')

        # 计算pt
        pt = pred_visibility * gt_visibility + (1 - pred_visibility) * (1 - gt_visibility)

        # 计算alpha权重
        alpha = self.focal_alpha * gt_visibility + (1 - self.focal_alpha) * (1 - gt_visibility)

        # 计算focal loss
        focal_weight = alpha * (1 - pt) ** self.focal_gamma
        loss = (focal_weight * bce).mean()

        return loss

    def weighted_bce_loss(self, pred_visibility, gt_visibility):
        """
        加权二元交叉熵损失，根据可见性比例自动调整权重

        Args:
            pred_visibility (torch.Tensor): 预测的可见性概率 [batch_size, num_keypoints]
            gt_visibility (torch.Tensor): 真实的可见性标签 [batch_size, num_keypoints]

        Returns:
            torch.Tensor: 损失值
        """
        # 计算正负样本比例
        num_positive = gt_visibility.sum()
        num_negative = gt_visibility.numel() - num_positive

        # 避免除零
        if num_positive == 0:
            pos_weight = torch.tensor(1.0, device=pred_visibility.device)
        else:
            pos_weight = num_negative / num_positive

        # 计算加权BCE损失
        loss = F.binary_cross_entropy(
            pred_visibility,
            gt_visibility,
            pos_weight=pos_weight,
            reduction='mean'
        )

        return loss

    def forward(self, pred_visibility, gt_visibility):
        """
        前向传播

        Args:
            pred_visibility (torch.Tensor): 预测的可见性概率 [batch_size, num_keypoints]
            gt_visibility (torch.Tensor): 真实的可见性标签 [batch_size, num_keypoints]

        Returns:
            torch.Tensor: 损失值
        """
        # 确保输入形状一致
        assert pred_visibility.shape == gt_visibility.shape, \
            f"预测和真实标签形状不匹配: {pred_visibility.shape} vs {gt_visibility.shape}"

        # 确保真实标签在[0, 1]范围内
        gt_visibility = gt_visibility.float()

        # 根据损失类型计算损失
        if self.loss_type == 'binary_cross_entropy':
            loss = self.binary_cross_entropy_loss(pred_visibility, gt_visibility)
        elif self.loss_type == 'focal_loss':
            loss = self.focal_loss(pred_visibility, gt_visibility)
        elif self.loss_type == 'weighted_bce':
            loss = self.weighted_bce_loss(pred_visibility, gt_visibility)
        else:
            raise ValueError(f"不支持的损失类型: {self.loss_type}")

        return loss


class CombinedKeypointLoss(nn.Module):
    """
    组合损失函数：同时考虑关键点位置和可见性

    通常用于姿态估计任务，同时优化关键点坐标和可见性预测
    """

    def __init__(self,
                 visibility_loss_type='focal_loss',
                 coord_loss_type='smooth_l1',
                 visibility_weight=1.0,
                 coord_weight=1.0,
                 only_visible=True):
        """
        初始化组合损失函数

        Args:
            visibility_loss_type (str): 可见性损失类型
            coord_loss_type (str): 坐标损失类型，'smooth_l1' 或 'mse'
            visibility_weight (float): 可见性损失的权重
            coord_weight (float): 坐标损失的权重
            only_visible (bool): 是否只对可见的关键点计算坐标损失
        """
        super(CombinedKeypointLoss, self).__init__()
        self.visibility_loss = KeypointVisibilityLoss(loss_type=visibility_loss_type)
        self.coord_loss_type = coord_loss_type
        self.visibility_weight = visibility_weight
        self.coord_weight = coord_weight
        self.only_visible = only_visible

    def forward(self, pred_coords, pred_visibility, gt_coords, gt_visibility):
        """
        前向传播

        Args:
            pred_coords (torch.Tensor): 预测的关键点坐标 [batch_size, num_keypoints, 2]
            pred_visibility (torch.Tensor): 预测的可见性概率 [batch_size, num_keypoints]
            gt_coords (torch.Tensor): 真实的关键点坐标 [batch_size, num_keypoints, 2]
            gt_visibility (torch.Tensor): 真实的可见性标签 [batch_size, num_keypoints]

        Returns:
            dict: 包含总损失和各项损失的字典
        """
        # 计算可见性损失
        vis_loss = self.visibility_loss(pred_visibility, gt_visibility)

        # 计算坐标损失
        if self.only_visible:
            # 只对可见的关键点计算损失
            mask = gt_visibility.unsqueeze(-1).expand_as(pred_coords)
            pred_coords_masked = pred_coords * mask
            gt_coords_masked = gt_coords * mask

            if self.coord_loss_type == 'smooth_l1':
                coord_loss = F.smooth_l1_loss(pred_coords_masked, gt_coords_masked, reduction='sum')
                # 归一化：除以可见关键点的数量
                num_visible = gt_visibility.sum()
                coord_loss = coord_loss / (num_visible + 1e-8)
            elif self.coord_loss_type == 'mse':
                coord_loss = F.mse_loss(pred_coords_masked, gt_coords_masked, reduction='sum')
                num_visible = gt_visibility.sum()
                coord_loss = coord_loss / (num_visible + 1e-8)
            else:
                raise ValueError(f"不支持的坐标损失类型: {self.coord_loss_type}")
        else:
            # 对所有关键点计算损失
            if self.coord_loss_type == 'smooth_l1':
                coord_loss = F.smooth_l1_loss(pred_coords, gt_coords, reduction='mean')
            elif self.coord_loss_type == 'mse':
                coord_loss = F.mse_loss(pred_coords, gt_coords, reduction='mean')
            else:
                raise ValueError(f"不支持的坐标损失类型: {self.coord_loss_type}")

        # 计算总损失
        total_loss = self.visibility_weight * vis_loss + self.coord_weight * coord_loss

        return {
            'total_loss': total_loss,
            'visibility_loss': vis_loss,
            'coord_loss': coord_loss
        }


# 使用示例
if __name__ == "__main__":
    # 创建模拟数据
    batch_size = 4
    num_keypoints = 17

    # 预测的可见性概率（经过sigmoid）
    pred_visibility = torch.rand(batch_size, num_keypoints)

    # 真实的可见性标签（0或1）
    gt_visibility = torch.randint(0, 2, (batch_size, num_keypoints)).float()

    # 预测的关键点坐标
    pred_coords = torch.rand(batch_size, num_keypoints, 2) * 100

    # 真实的关键点坐标
    gt_coords = torch.rand(batch_size, num_keypoints, 2) * 100

    # 测试不同的损失函数
    print("=" * 50)
    print("测试关键点可见性损失函数")
    print("=" * 50)

    # 1. 二元交叉熵损失
    bce_loss = KeypointVisibilityLoss(loss_type='binary_cross_entropy')
    loss_bce = bce_loss(pred_visibility, gt_visibility)
    print(f"二元交叉熵损失: {loss_bce.item():.4f}")

    # 2. Focal Loss
    focal_loss = KeypointVisibilityLoss(loss_type='focal_loss', focal_alpha=0.25, focal_gamma=2.0)
    loss_focal = focal_loss(pred_visibility, gt_visibility)
    print(f"Focal Loss: {loss_focal.item():.4f}")

    # 3. 加权二元交叉熵损失
    weighted_bce_loss = KeypointVisibilityLoss(loss_type='weighted_bce')
    loss_weighted = weighted_bce_loss(pred_visibility, gt_visibility)
    print(f"加权二元交叉熵损失: {loss_weighted.item():.4f}")

    print("\n" + "=" * 50)
    print("测试组合损失函数")
    print("=" * 50)

    # 4. 组合损失函数
    combined_loss = CombinedKeypointLoss(
        visibility_loss_type='focal_loss',
        coord_loss_type='smooth_l1',
        visibility_weight=1.0,
        coord_weight=1.0,
        only_visible=True
    )

    loss_dict = combined_loss(pred_coords, pred_visibility, gt_coords, gt_visibility)
    print(f"总损失: {loss_dict['total_loss'].item():.4f}")
    print(f"可见性损失: {loss_dict['visibility_loss'].item():.4f}")
    print(f"坐标损失: {loss_dict['coord_loss'].item():.4f}")

    print("\n" + "=" * 50)
    print("测试完成！")
    print("=" * 50)