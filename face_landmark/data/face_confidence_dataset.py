import os
import cv2
import numpy as np
import torch
from torch.utils import data as data
import torchvision.transforms as tf
import pandas as pd
from .transforms import transform_mapping
from .data_util import paths_from_folder, paths_from_lmdb
from face_landmark.utils import scandir
from face_landmark.utils import FileClient
from face_landmark.utils.registry import DATASET_REGISTRY

@DATASET_REGISTRY.register()
class FaceConfidenceDataset(data.Dataset):
    def __init__(self, opt):
        super(FaceConfidenceDataset, self).__init__()
        self.opt = opt
        self.file_client = None
        self.io_backend_opt = opt['io_backend']
        self.image_dir, self.csv_path = opt['image_dir'], opt['csv_path']

        self.transform = self.get_transforms(opt)
        self.samples = []

        valid_images = dict((os.path.splitext(os.path.basename(f))[0], f) for f in scandir(self.image_dir, recursive=True, full_path=True))
        df = pd.read_csv(opt['csv_path'])

        for _, row in df.iterrows():
            base_name = os.path.splitext(row['filename'])[0]
            if base_name in valid_images:
                self.samples.append({'image_path': valid_images[base_name], 'confidence': row['confidence_score']})

        self.file_client = FileClient(self.io_backend_opt.pop('type'), **self.io_backend_opt)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # 1. 读取图片
        img_bytes = self.file_client.get(sample['image_path'])
        img_np = np.frombuffer(img_bytes, np.uint8)
        image = cv2.imdecode(img_np, cv2.IMREAD_COLOR)

        # 2. 读取关键点
        # df = pd.read_csv(sample['csv_path'])
        # # 保持原有逻辑：读取第1、2列 (Index 1, 2) -> x, y
        # # 假设 CSV 里的坐标是像素坐标
        # landmarks = df.iloc[:, 1:3].values.astype(np.float32)
        #
        # # 转换为 Tensor
        # img_tensor = self.transform(image)     # (3, 192, 192), [-1, 1]
        #
        # # Flatten landmarks
        # landmarks_tensor = torch.from_numpy(landmarks.flatten())  # (480, )
        #
        # return {'img': img_tensor, 'landmarks': landmarks_tensor}
        confidence = sample['confidence']
        img_tensor = self.transform(image)
        confidence_tensor = torch.as_tensor([confidence], dtype=torch.float32)
        return {'img': img_tensor, 'confidence': confidence_tensor}

    def get_transforms(self, opt):
        transform_list = []
        augment_dict = opt.get('augment', None)
        if augment_dict is not None:
            for k, v in augment_dict.items():
                transform_list += transform_mapping(k, v)
        trans = tf.Compose(transform_list)
        return trans