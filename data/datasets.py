import numpy as np
import torch
from torch.utils.data import Dataset

from .labels import (
    collect_single_label_files,
    collect_multi_label_files,
    convert_to_multihot,
    SINGLE_LABEL_TO_INDEX,
)
from .transforms import NATIVE_TRANSFORMS, load_image


class _ImageDataset(Dataset):
    tag = None

    def __init__(self, file_paths, transform_name, cache_dir=None, workers=None):
        if transform_name not in NATIVE_TRANSFORMS:
            raise ValueError(f"unknown transform: {transform_name}")
        self.file_paths = file_paths
        self.transform_name = transform_name
        self._cache = None
        if cache_dir:
            from .cache import build_or_load
            self._cache = build_or_load(cache_dir, self.tag, file_paths, transform_name, workers=workers)

    def __len__(self):
        return len(self.file_paths)

    def image(self, idx):
        if self._cache is not None:
            img = np.asarray(self._cache[idx])
        else:
            img = load_image(self.file_paths[idx], self.transform_name)
        return torch.tensor(img, dtype=torch.float32).unsqueeze(0) / 255.0


class SingleLabelAudioDataset(_ImageDataset):
    tag = "single"

    def __init__(self, base_dir, transform_name, cache_dir=None, workers=None):
        file_paths, label_names = collect_single_label_files(base_dir)
        self.labels = [SINGLE_LABEL_TO_INDEX[name] for name in label_names]
        super().__init__(file_paths, transform_name, cache_dir, workers)

    def __getitem__(self, idx):
        return self.image(idx), torch.tensor(self.labels[idx], dtype=torch.long)


class MultiLabelAudioDataset(_ImageDataset):
    tag = "multi"

    def __init__(self, base_dir, transform_name, cache_dir=None, workers=None):
        file_paths, raw_labels = collect_multi_label_files(base_dir)
        self.multihot = convert_to_multihot(raw_labels)
        super().__init__(file_paths, transform_name, cache_dir, workers)

    def __getitem__(self, idx):
        return self.image(idx), torch.tensor(self.multihot[idx], dtype=torch.float32)
