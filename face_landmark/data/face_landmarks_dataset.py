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
class FaceLandmarksDataset(data.Dataset):
    def __init__(self, opt):
        self.opt = opt
        self.file_client = None
        self.io_backend_opt = opt['io_backend']
        self.image_dir, self.csv_dir = opt['image_dir'], opt['csv_dir']

        self.transform = self.get_transforms(opt)
        self.samples = []

        valid_images = dict((os.path.splitext(os.path.basename(f))[0], f) for f in scandir(self.image_dir, recursive=True, full_path=True))

        for filename in scandir(self.csv_dir, suffix='.csv', recursive=False, full_path=False):
            # sensetime_HELEN_2330955274_1_2.csv -> HELEN_2330955274_1_2
            if opt['name'] in ['masked_faces', 'maskface_0126', 'sideface_0126', 'zhedang_face']:
                base_name = filename.replace('sensetime_pose_out_', '').replace('.csv', '')
            else:
                base_name = filename.replace('sensetime_pose_', '').replace('.csv', '')
            # base_name = filename.replace('sensetime_visibility_out_', '').replace('.csv', '')

            if base_name in valid_images:
                img_path = valid_images[base_name]
                csv_path = os.path.join(self.csv_dir, filename)
                self.samples.append({'image_path': img_path, 'csv_path': csv_path})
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
        df = pd.read_csv(sample['csv_path'])
        visibility = df.iloc[:, 1:].values.astype(np.float32)
        img_tensor = self.transform(image)
        visibility_tensor = torch.from_numpy(visibility.flatten())
        return {'img': img_tensor, 'pose': visibility_tensor}

    def get_transforms(self, opt):
        transform_list = []
        augment_dict = opt.get('augment', None)
        if augment_dict is not None:
            for k, v in augment_dict.items():
                transform_list += transform_mapping(k, v)
        trans = tf.Compose(transform_list)
        return trans