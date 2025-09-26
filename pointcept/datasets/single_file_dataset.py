import os
import numpy as np
from copy import deepcopy
from torch.utils.data import Dataset
import open3d as o3d

from pointcept.utils.logger import get_root_logger
from pointcept.utils.cache import shared_dict
from .builder import DATASETS
from .transform import Compose, TRANSFORMS


@DATASETS.register_module()
class SingleFileDataset(Dataset):
    def __init__(
        self,
        file_path,            # 👈 直接传一个单文件路径
        transform=None,
        test_mode=False,
        test_cfg=None,
        cache=False,
        ignore_index=-1,
        **kwargs,             # 👈 吃掉 data_root/split 等多余参数
    ):
        super().__init__()
        self.file_path = file_path
        self.transform = Compose(transform)
        self.cache = cache
        self.ignore_index = ignore_index
        self.test_mode = test_mode
        self.test_cfg = test_cfg if test_mode else None

        # ✅ 兼容 test_cfg: dict 或 ConfigDict
        if test_mode and self.test_cfg is not None:
            if isinstance(self.test_cfg, dict):
                voxelize_cfg = self.test_cfg.get("voxelize", None)
                crop_cfg = self.test_cfg.get("crop", None)
                post_transform_cfg = self.test_cfg.get("post_transform", [])
                aug_transform_cfg = self.test_cfg.get("aug_transform", [])
            else:  # ConfigDict
                voxelize_cfg = getattr(self.test_cfg, "voxelize", None)
                crop_cfg = getattr(self.test_cfg, "crop", None)
                post_transform_cfg = getattr(self.test_cfg, "post_transform", [])
                aug_transform_cfg = getattr(self.test_cfg, "aug_transform", [])

            self.test_voxelize = TRANSFORMS.build(voxelize_cfg) if voxelize_cfg else None
            self.test_crop = TRANSFORMS.build(crop_cfg) if crop_cfg else None
            self.post_transform = Compose(post_transform_cfg)
            self.aug_transform = [Compose(aug) for aug in aug_transform_cfg]
        else:
            self.test_voxelize = None
            self.test_crop = None
            self.post_transform = None
            self.aug_transform = []

        # ✅ 就一个文件
        self.data_list = [self.file_path]

        logger = get_root_logger()
        logger.info(f"Load single point cloud file: {self.file_path}")

    def load_file(self, file_path):
        ext = os.path.splitext(file_path)[1].lower()

        if ext == ".npy":
            arr = np.load(file_path)
        elif ext in [".txt", ".xyz"]:
            arr = np.loadtxt(file_path)
        elif ext == ".ply":
            pcd = o3d.io.read_point_cloud(file_path)
            coords = np.asarray(pcd.points)
            colors = np.asarray(pcd.colors) if pcd.has_colors() else np.zeros_like(coords)
            normals = np.asarray(pcd.normals) if pcd.has_normals() else np.zeros_like(coords)
            arr = np.concatenate([coords, colors, normals], axis=1)
        else:
            raise ValueError(f"Unsupported file format: {ext}")

        # 补齐到 (N,9)
        N, C = arr.shape
        if C < 9:
            arr = np.concatenate([arr, np.zeros((N, 9 - C))], axis=1)
        return arr

    def get_data(self, idx=0):
        data_path = self.data_list[0]
        name = os.path.basename(data_path)

        if self.cache:
            cache_name = f"pointcept-{name}"
            return shared_dict(cache_name)

        arr = self.load_file(data_path)

        data_dict = {
            "coord": arr[:, :3].astype(np.float32),
            "color": arr[:, 3:6].astype(np.float32),
            "normal": arr[:, 6:9].astype(np.float32),
            "segment": np.ones(arr.shape[0], dtype=np.int32) * -1,
            "instance": np.ones(arr.shape[0], dtype=np.int32) * -1,
            "name": name,
            "split": "custom",  # 给个占位 split，保持一致
        }
        return data_dict

    def prepare_train_data(self, idx=0):
        data_dict = self.get_data()
        data_dict = self.transform(data_dict)
        return data_dict

    def prepare_test_data(self, idx=0):
        data_dict = self.get_data()
        data_dict = self.transform(data_dict)
        result_dict = dict(segment=data_dict.pop("segment"), name=data_dict.pop("name"))

        if "origin_segment" in data_dict:
            assert "inverse" in data_dict
            result_dict["origin_segment"] = data_dict.pop("origin_segment")
            result_dict["inverse"] = data_dict.pop("inverse")

        data_dict_list = []
        for aug in self.aug_transform:
            data_dict_list.append(aug(deepcopy(data_dict)))

        fragment_list = []
        for data in data_dict_list:
            if self.test_voxelize is not None:
                data_part_list = self.test_voxelize(data)
            else:
                data["index"] = np.arange(data["coord"].shape[0])
                data_part_list = [data]
            for data_part in data_part_list:
                if self.test_crop is not None:
                    data_part = self.test_crop(data_part)
                else:
                    data_part = [data_part]
                fragment_list += data_part

        for i in range(len(fragment_list)):
            fragment_list[i] = self.post_transform(fragment_list[i]) if self.post_transform else fragment_list[i]
        result_dict["fragment_list"] = fragment_list
        return result_dict

    def __getitem__(self, idx=0):
        if self.test_mode:
            return self.prepare_test_data()
        else:
            return self.prepare_train_data()

    def __len__(self):
        return 1
