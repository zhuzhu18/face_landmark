import re
import torch.nn as nn
from typing import TypeVar
from .blaze_util import BlazeBlock
from face_landmark.utils.registry import ARCH_REGISTRY

T = TypeVar('T')

@ARCH_REGISTRY.register()
class BlazeFace(nn.Module):
    def __init__(self, in_channels=3, in_planes=16, out_planes=32,
                 num_blocks=[3, 3, 3, 3, 2], strides=[2, 2, 2, 2, 1], expansions=[2, 2, 2, 1, 1],
                 landmark_head_blocks=3, pose_head_blocks=1, visibility_head_blocks=1, confidence_head_blocks=1,
                 gender_head_blocks=1, expression_head_blocks=1, landmark_dim=480, pose_dim=3, visibility_dim=106, 
                 confidence_dim=1, gender_dim=1, expression_dim=3):
        super(BlazeFace, self).__init__()
        self.in_channels = in_channels
        self.in_planes = in_planes
        self.out_planes = out_planes

        self.backbone = self.make_backbone(num_blocks, strides, expansions)
        self.landmark_head = self.make_head(landmark_head_blocks, landmark_dim)
        self.pose_head = self.make_head(pose_head_blocks, pose_dim)
        self.visibility_head = self.make_head(visibility_head_blocks, visibility_dim)
        self.confidence_head = self.make_head(confidence_head_blocks, confidence_dim)
        self.gender_head = self.make_head(gender_head_blocks, gender_dim)
        self.expression_head = self.make_head(expression_head_blocks, expression_dim)

        self.set_grad()

    def make_backbone(self, num_blocks, strides, expansions):
        blocks = [nn.Conv2d(self.in_channels, self.in_planes, kernel_size=3, stride=2, padding=1, bias=True),
            nn.PReLU(self.in_planes)]
        for num, stride, expansion in zip(num_blocks, strides, expansions):
            for j in range(num):
                out_planes = self.in_planes * expansion if j == (num-1) else self.in_planes
                s1 = stride if j == (num-1) else 1
                blocks.append(BlazeBlock(self.in_planes, out_planes, stride=s1, act='prelu'))
                self.in_planes = out_planes
        return nn.Sequential(*blocks)

    def make_head(self, num_blocks, head_dim):
        blocks = []
        for i in range(num_blocks):
            stride = 2 if i == 0 else 1
            blocks.append(BlazeBlock(self.in_planes, self.in_planes, kernel_size=3, stride=stride, act='prelu'))
        blocks.append(nn.Conv2d(self.in_planes, self.out_planes, 1, padding=0, bias=True))
        blocks.append(nn.PReLU(self.out_planes))
        blocks.append(BlazeBlock(self.out_planes, self.out_planes, kernel_size=3, act='prelu'))
        blocks.append(nn.Conv2d(self.out_planes, head_dim, 3, padding=0, bias=True))
        return nn.Sequential(*blocks)

    def forward(self, x):
        x = self.backbone(x)

        landmarks = self.landmark_head(x)
        pose = self.pose_head(x)
        visibility = self.visibility_head(x)
        confidence = self.confidence_head(x)
        gender = self.gender_head(x)
        expression = self.expression_head(x)

        landmarks = landmarks.view(landmarks.size(0), -1)  # -> (bs, 480)
        pose = pose.view(pose.size(0), -1)
        visibility = visibility.view(visibility.size(0), -1).sigmoid()
        confidence = confidence.view(confidence.size(0), -1).sigmoid()
        gender = gender.view(gender.size(0), -1).sigmoid()
        expression = expression.view(expression.size(0), -1)

        return landmarks, pose, visibility, confidence, gender, expression

    def set_grad(self):
        for name, param in self.named_parameters():
            if re.match(r'^expression', name) is None:
                param.requires_grad = False
            else:
                param.requires_grad = True

    def train(self: T, mode: bool = True) -> T:
        super(BlazeFace, self).train(mode)
        for name, module in self.named_modules():
            if isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d, nn.Dropout)) and (not name.startswith('expression')):      # 避免训练时调用调用net.train()更新BN层的running_mean和running_var参数
                module.eval()
        return self
