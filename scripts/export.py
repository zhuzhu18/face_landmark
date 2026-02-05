import torch
import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(__file__, os.pardir, os.pardir)))

from face_landmark.archs import build_network

def load_model(model_path, device='cuda'):
    """
    加载模型
    Args:
        model_path: 模型权重路径
        device: 设备 ('cuda' 或 'cpu')
    Returns:
        model: 加载好的模型
    """
    # 定义网络配置
    network_opt = {
        'type': 'BlazeFace',
        'in_channels': 3,
        'in_planes': 16,
        'out_planes': 32,
        'num_blocks': [3, 3, 3, 3, 2],
        'strides': [2, 2, 2, 2, 1],
        'expansions': [2, 2, 2, 1, 1],
        'landmark_head_blocks': 3,
        'pose_head_blocks': 1,
        'visibility_head_blocks': 1,
        'confidence_head_blocks': 1,
        'gender_head_blocks': 1,
        'expression_head_blocks': 1,
        'landmark_dim': 480,
        'pose_dim': 3,
        'visibility_dim': 106,
        'confidence_dim': 1,
        'gender_dim': 1,
        'expression_dim': 3
    }

    # 构建网络
    model = build_network(network_opt)

    # 加载权重
    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=device)

        # 处理不同的 checkpoint 格式
        if 'params' in checkpoint:
            state_dict = checkpoint['params']
        elif 'params_ema' in checkpoint:
            state_dict = checkpoint['params_ema']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint

        # 移除可能的前缀
        new_state_dict = {}
        for k, v in state_dict.items():
            if k.startswith('net.'):
                new_state_dict[k[4:]] = v
            else:
                new_state_dict[k] = v

        model.load_state_dict(new_state_dict, strict=True)

    # 设置为评估模式
    model.to(device)
    model.eval()

    return model

x = torch.rand(1, 3, 192, 192)
model = load_model('/workspace/users/zhihua19/face_landmark/experiments/face_gender_celeb/models/net_200000.pth', 'cpu')
torch.onnx.export(
    model, x, './blazeface.onnx', input_names=['img'], output_names=['landmarks', 'pose', 'visibility', 'confidence', 'gender', 'expression']
)