"""
人脸关键点检测推理可视化 Demo
支持图像和视频输入
使用dlib进行人脸检测，然后进行关键点检测
"""
import os
import cv2
import numpy as np
import torch
import argparse
import logging
from tqdm import tqdm
import dlib

import sys

sys.path.insert(0, os.path.abspath(os.path.join(__file__, os.pardir, os.pardir)))

from face_landmark.archs import build_network
from face_landmark.utils import scandir


def setup_logger(name='demo', level=logging.INFO):
    """
    设置日志记录器
    Args:
        name: 日志记录器名称
        level: 日志级别
    Returns:
        logger: 配置好的日志记录器
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)

    # 避免重复添加 handler
    if not logger.handlers:
        # 控制台 handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(level)

        # 格式化
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        console_handler.setFormatter(formatter)

        logger.addHandler(console_handler)

    return logger


# 创建全局 logger
logger = setup_logger()


# 初始化dlib人脸检测器
def init_face_detector():
    """
    初始化dlib人脸检测器
    Returns:
        detector: dlib人脸检测器
    """
    try:
        # 使用dlib的CNN人脸检测器（更准确但较慢）
        # 如果需要更快的速度，可以使用 get_frontal_face_detector()
        detector = dlib.get_frontal_face_detector()
        logger.info("dlib人脸检测器初始化成功")
        return detector
    except Exception as e:
        logger.error(f"dlib人脸检测器初始化失败: {e}")
        return None


# 全局人脸检测器
face_detector = init_face_detector()


def preprocess_image(image_path, input_size=(192, 192), use_face_detection=True):
    """
    预处理图像（支持人脸检测）
    Args:
        image_path: 图像路径
        input_size: 输入尺寸 (width, height)
        use_face_detection: 是否使用人脸检测
    Returns:
        img_tensor: 预处理后的图像张量 (1, 3, H, W)
        original_img: 原始图像
        original_size: 原始图像尺寸 (height, width)
        face_rect: 人脸矩形区域 (left, top, right, bottom)，如果未检测到人脸则为None
    """
    # 读取图像
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"无法读取图像: {image_path}")

    original_img = image.copy()
    original_size = image.shape[:2]  # (height, width)

    face_rect = None

    # 人脸检测
    if use_face_detection and face_detector is not None:
        # 转换为RGB用于dlib检测
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        faces = face_detector(image_rgb, 1)  # 1表示上采样次数

        if len(faces) > 0:
            # 使用检测到的第一个人脸
            face = faces[0]
            left, top = face.left(), face.top()
            right, bottom = face.right(), face.bottom()

            # 扩展人脸区域（增加一些边距）
            margin = 0.2  # 20%的边距
            width = right - left
            height = bottom - top
            left = max(0, int(left - margin * width))
            top = max(0, int(top - margin * height))
            right = min(image.shape[1], int(right + margin * width))
            bottom = min(image.shape[0], int(bottom + margin * height))

            # 裁剪人脸区域
            image = image[top:bottom, left:right]
            face_rect = (left, top, right, bottom)
        else:
            logger.warning("未检测到人脸，使用整张图像")

    # 预处理步骤
    # 1. BGR -> RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # 2. Resize
    image = cv2.resize(image, input_size, interpolation=cv2.INTER_LINEAR)

    # 3. Normalize (mean=127.5, std=127.5) -> [-1, 1]
    mean = np.array([127.5, 127.5, 127.5], dtype=np.float32)
    std = np.array([127.5, 127.5, 127.5], dtype=np.float32)
    image = (image.astype(np.float32) - mean) / std

    # 4. 转换为 Tensor 并添加 batch 维度
    img_tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float()

    return img_tensor, original_img, original_size, face_rect


def postprocess_landmarks(landmarks_tensor, original_size, input_size=(192, 192), face_rect=None):
    """
    后处理关键点坐标
    Args:
        landmarks_tensor: 模型输出的关键点张量 (1, num_landmarks*2)
        original_size: 原始图像尺寸 (height, width)
        input_size: 输入尺寸 (width, height)
        face_rect: 人脸矩形区域 (left, top, right, bottom)，如果为None则不进行偏移
    Returns:
        landmarks: 关键点坐标 (num_landmarks, 2)
    """
    landmarks = landmarks_tensor.squeeze(0).cpu().numpy()
    landmarks = landmarks.reshape(-1, 2)  # (num_landmarks, 2)

    # 将归一化坐标映射回像素坐标
    landmarks[:, 0] = landmarks[:, 0] * input_size[0]
    landmarks[:, 1] = landmarks[:, 1] * input_size[1]

    # 如果进行了人脸检测和裁剪，需要将坐标映射回原始图像
    if face_rect is not None:
        left, top, right, bottom = face_rect
        face_width = right - left
        face_height = bottom - top

        # 计算缩放比例
        scale_x = face_width / input_size[0]
        scale_y = face_height / input_size[1]

        # 缩放并偏移回原始图像坐标
        landmarks[:, 0] = landmarks[:, 0] * scale_x + left
        landmarks[:, 1] = landmarks[:, 1] * scale_y + top
    else:
        # 直接映射到原始图像尺寸
        scale_x = original_size[1] / input_size[0]
        scale_y = original_size[0] / input_size[1]
        landmarks[:, 0] = landmarks[:, 0] * scale_x
        landmarks[:, 1] = landmarks[:, 1] * scale_y

    return landmarks


def draw_landmarks(image, landmarks, radius=2, color=(0, 255, 0), thickness=-1, visibility=None):
    """
    在图像上绘制关键点
    Args:
        image: 图像
        landmarks: 关键点坐标 (num_landmarks, 2)
        radius: 点的半径
        color: 点的颜色 (B, G, R)，当visibility为None时使用
        thickness: 点的填充厚度 (-1 表示填充)
        visibility: 可见性值 (num_landmarks,)，如果提供则根据可见性值设置颜色
                    可见性 < 0.5 为红色 (0, 0, 255)
                    可见性 >= 0.5 为绿色 (0, 255, 0)
    Returns:
        image_with_landmarks: 绘制了关键点的图像
    """
    image_with_landmarks = image.copy()

    for i, (x, y) in enumerate(landmarks):
        # 确保坐标在图像范围内
        x = int(np.clip(x, 0, image.shape[1] - 1))
        y = int(np.clip(y, 0, image.shape[0] - 1))

        # 根据可见性设置颜色
        if visibility is not None and i < visibility.shape[-1]:
            # 将visibility转换为numpy数组并提取当前点的可见性
            if isinstance(visibility, torch.Tensor):
                vis_value = visibility.squeeze(0).cpu().numpy()[i]
            elif isinstance(visibility, np.ndarray):
                vis_value = visibility.squeeze()[i]
            else:
                vis_value = visibility[i]

            # 可见性 < 0.5 为红色，>= 0.5 为绿色
            point_color = (0, 0, 255) if vis_value < 0.5 else (0, 255, 0)
        else:
            point_color = color

        # 绘制点
        cv2.circle(image_with_landmarks, (x, y), radius, point_color, thickness)

        # 可选：绘制点的编号
        # cv2.putText(image_with_landmarks, str(i), (x + 3, y - 3),
        #             cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 255), 1)

    return image_with_landmarks


def draw_pose(image, pose, position=(10, 30), font_scale=0.6, color=(0, 0, 255), thickness=2):
    """
    在图像上绘制姿态角信息
    Args:
        image: 图像
        pose: 姿态角张量 (1, 3) 或 (3,)，包含 [pitch, yaw, roll]，单位为度
        position: 文本位置 (x, y)
        font_scale: 字体大小
        color: 文本颜色 (B, G, R)，默认为红色
        thickness: 文本粗细
    Returns:
        image_with_pose: 绘制了姿态角的图像
    """
    image_with_pose = image.copy()

    # 提取姿态角（模型输出已经是度数）
    if isinstance(pose, torch.Tensor):
        pose = pose.squeeze(0).cpu().numpy()
    elif isinstance(pose, np.ndarray):
        pose = pose.squeeze()

    # 姿态角（单位：度），顺序为 pitch, yaw, roll
    pitch = pose[0] if len(pose) > 0 else 0
    yaw = pose[1] if len(pose) > 1 else 0
    roll = pose[2] if len(pose) > 2 else 0

    # 绘制背景框以提高可读性
    text_lines = [
        f"Pitch: {pitch:.3f}",
        f"Yaw: {yaw:.3f}",
        f"Roll: {roll:.3f}"
    ]

    # 计算文本框大小
    font = cv2.FONT_HERSHEY_SIMPLEX
    max_width = 0
    line_height = int(35 * font_scale)  # 增加行间距

    for line in text_lines:
        (text_width, text_height), _ = cv2.getTextSize(line, font, font_scale, thickness)
        max_width = max(max_width, text_width)

    # 绘制半透明背景
    bg_height = len(text_lines) * line_height + 15  # 增加背景高度
    bg_width = max_width + 20
    bg_x, bg_y = position

    # 确保背景框在图像范围内
    bg_x = max(0, min(bg_x, image.shape[1] - bg_width))
    bg_y = max(0, min(bg_y, image.shape[0] - bg_height))

    # 创建半透明背景
    overlay = image_with_pose.copy()
    cv2.rectangle(overlay, (bg_x, bg_y), (bg_x + bg_width, bg_y + bg_height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, image_with_pose, 0.5, 0, image_with_pose)

    # 绘制文本
    for i, line in enumerate(text_lines):
        y_pos = bg_y + 25 + i * line_height  # 增加起始位置和行间距
        cv2.putText(image_with_pose, line, (bg_x + 10, y_pos), font, font_scale, color, thickness)

    return image_with_pose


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
        'landmark_dim': 480,
        'pose_dim': 3,
        'visibility_dim': 106
    }

    # 构建网络
    model = build_network(network_opt)

    # 加载权重
    if os.path.exists(model_path):
        logger.info(f"加载模型权重: {model_path}")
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
        logger.info("模型权重加载成功！")
    else:
        logger.warning(f"模型权重文件不存在: {model_path}")
        logger.warning("将使用随机初始化的模型进行演示")

    # 设置为评估模式
    model.to(device)
    model.eval()

    return model


def inference(model, img_tensor, device='cuda'):
    """
    推理
    Args:
        model: 模型
        img_tensor: 输入图像张量 (1, 3, H, W)
        device: 设备
    Returns:
        landmarks: 关键点坐标 (num_landmarks, 2)
    """
    with torch.no_grad():
        img_tensor = img_tensor.to(device)
        landmarks, pose, visibility = model(img_tensor)

    return landmarks, pose, visibility


def process_video(model, video_path, output_path, device, input_size, radius, color, show_progress=True,
                  use_face_detection=True):
    """
    处理视频文件
    Args:
        model: 模型
        video_path: 输入视频路径
        output_path: 输出视频路径
        device: 设备
        input_size: 输入尺寸
        radius: 关键点半径
        color: 关键点颜色
        show_progress: 是否显示进度条
        use_face_detection: 是否使用人脸检测
    """
    # 打开视频
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频文件: {video_path}")

    # 获取视频信息
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    logger.info(f"视频信息: {width}x{height}, {fps} FPS, {total_frames} 帧")

    # 创建视频写入器
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # 处理每一帧
    frame_count = 0
    frames_with_face = 0
    iterator = tqdm(range(total_frames), desc="处理视频") if show_progress else range(total_frames)

    for _ in iterator:
        ret, frame = cap.read()
        if not ret:
            break

        # 预处理（包含人脸检测）
        img_tensor, original_img, original_size, face_rect = preprocess_frame(frame, input_size, use_face_detection)

        # 如果启用人脸检测但未检测到人脸，则不进行关键点检测
        if use_face_detection and face_rect is None:
            frame_with_landmarks = original_img.copy()
        else:
            # 推理
            landmarks, pose, visibility = inference(model, img_tensor, device)

            # 后处理（将关键点映射回原始图像）
            landmarks = postprocess_landmarks(landmarks, original_size, input_size, face_rect)

            # 绘制关键点（带可见性可视化）
            frame_with_landmarks = draw_landmarks(original_img, landmarks, radius, color, visibility=visibility)

            # 绘制姿态角
            frame_with_landmarks = draw_pose(frame_with_landmarks, pose)

            frames_with_face += 1

        # 写入输出视频
        out.write(frame_with_landmarks)

        frame_count += 1

    # 释放资源
    cap.release()
    out.release()

    logger.info(f"视频处理完成，共处理 {frame_count} 帧")
    if use_face_detection:
        logger.info(f"其中 {frames_with_face} 帧检测到人脸并进行了关键点检测")
    logger.info(f"结果已保存到: {output_path}")


def preprocess_frame(frame, input_size, use_face_detection=True):
    """
    预处理视频帧（支持人脸检测）
    Args:
        frame: 视频帧
        input_size: 输入尺寸 (width, height)
        use_face_detection: 是否使用人脸检测
    Returns:
        img_tensor: 预处理后的图像张量 (1, 3, H, W)
        original_frame: 原始帧
        original_size: 原始帧尺寸 (height, width)
        face_rect: 人脸矩形区域 (left, top, right, bottom)，如果未检测到人脸则为None
    """
    original_frame = frame.copy()
    original_size = frame.shape[:2]  # (height, width)

    face_rect = None

    # 人脸检测
    if use_face_detection and face_detector is not None:
        # 转换为RGB用于dlib检测
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        faces = face_detector(frame_rgb, 1)  # 1表示上采样次数

        if len(faces) > 0:
            # 使用检测到的第一个人脸
            face = faces[0]
            left, top = face.left(), face.top()
            right, bottom = face.right(), face.bottom()

            # 扩展人脸区域（增加一些边距）
            margin = 0.2  # 20%的边距
            width = right - left
            height = bottom - top
            left = max(0, int(left - margin * width))
            top = max(0, int(top - margin * height))
            right = min(frame.shape[1], int(right + margin * width))
            bottom = min(frame.shape[0], int(bottom + margin * height))

            # 裁剪人脸区域
            frame = frame[top:bottom, left:right]
            face_rect = (left, top, right, bottom)

    # 预处理步骤
    # 1. BGR -> RGB
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # 2. Resize
    frame = cv2.resize(frame, input_size, interpolation=cv2.INTER_LINEAR)

    # 3. Normalize (mean=127.5, std=127.5) -> [-1, 1]
    mean = np.array([127.5, 127.5, 127.5], dtype=np.float32)
    std = np.array([127.5, 127.5, 127.5], dtype=np.float32)
    frame = (frame.astype(np.float32) - mean) / std

    # 4. 转换为 Tensor 并添加 batch 维度
    img_tensor = torch.from_numpy(frame).permute(2, 0, 1).unsqueeze(0).float()

    return img_tensor, original_frame, original_size, face_rect


def process_image(model, image_path, output_path, device, input_size, radius, color, use_face_detection=True):
    """
    处理图像文件
    Args:
        model: 模型
        image_path: 输入图像路径
        output_path: 输出图像路径
        device: 设备
        input_size: 输入尺寸
        radius: 关键点半径
        color: 关键点颜色
        use_face_detection: 是否使用人脸检测
    """
    # 预处理图像（包含人脸检测）
    logger.info(f"处理图像: {image_path}")
    img_tensor, original_img, original_size, face_rect = preprocess_image(image_path, input_size, use_face_detection)

    # 如果启用人脸检测但未检测到人脸，则不进行关键点检测
    if use_face_detection and face_rect is None:
        image_with_landmarks = original_img.copy()
    else:
        # 进行关键点检测
        landmarks, pose, visibility = inference(model, img_tensor, device)

        # 后处理关键点（将关键点映射回原始图像）
        landmarks = postprocess_landmarks(landmarks, original_size, input_size, face_rect)

        # 绘制关键点（带可见性可视化）
        image_with_landmarks = draw_landmarks(original_img, landmarks, radius, color, visibility=visibility)

        # 绘制姿态角
        image_with_landmarks = draw_pose(image_with_landmarks, pose)

    # 保存结果
    output_dir = os.path.dirname(output_path)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir)

    cv2.imwrite(output_path, image_with_landmarks)
    logger.info(f"结果已保存到: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='人脸关键点检测推理可视化 Demo（支持图像和视频，使用dlib进行人脸检测）')
    parser.add_argument('--image', type=str, default=None,
                        help='输入图像路径')
    parser.add_argument('--video', type=str, default=None,
                        help='输入视频路径')
    parser.add_argument('--model', type=str, default=None,
                        help='模型权重路径 (如果为 None，则使用随机初始化的模型)')
    parser.add_argument('--output', type=str, default='output.jpg',
                        help='输出路径（图像或视频）')
    parser.add_argument('--device', type=str, default='cuda',
                        help='设备 (cuda 或 cpu)')
    parser.add_argument('--input_size', type=int, nargs=2, default=[192, 192],
                        help='输入尺寸 (width height)')
    parser.add_argument('--radius', type=int, default=2,
                        help='关键点半径')
    parser.add_argument('--color', type=int, nargs=3, default=[0, 255, 0],
                        help='关键点颜色 (B G R)')
    parser.add_argument('--no_progress', action='store_true',
                        help='不显示进度条')
    parser.add_argument('--no_face_detection', action='store_true',
                        help='不使用人脸检测，直接对整张图像/帧进行关键点检测')

    args = parser.parse_args()

    # 检查设备
    if args.device == 'cuda' and not torch.cuda.is_available():
        logger.warning("CUDA 不可用，使用 CPU")
        args.device = 'cpu'

    logger.info(f"使用设备: {args.device}")

    # 检查输入
    if args.image is None and args.video is None:
        logger.error("必须指定 --image 或 --video 参数")
        return

    if args.image is not None and args.video is not None:
        logger.error("不能同时指定 --image 和 --video 参数")
        return

    # 加载模型
    model = load_model(args.model, args.device)

    input_size = tuple(args.input_size)
    radius = args.radius
    color = tuple(args.color)
    show_progress = not args.no_progress
    use_face_detection = not args.no_face_detection

    if use_face_detection:
        logger.info("启用dlib人脸检测")
    else:
        logger.info("禁用人脸检测，直接对整张图像/帧进行关键点检测")

    # 处理图像
    if args.image is not None:
        if not os.path.exists(args.image):
            logger.error(f"输入图像不存在: {args.image}")
            return

        process_image(model, args.image, args.output, args.device, input_size, radius, color, use_face_detection)

    # 处理视频
    elif args.video is not None:
        if not os.path.exists(args.video):
            logger.error(f"输入视频不存在: {args.video}")
            return

        process_video(model, args.video, args.output, args.device, input_size, radius, color, show_progress,
                      use_face_detection)


if __name__ == '__main__':
    main()