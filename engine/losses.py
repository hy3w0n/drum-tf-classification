import torch
import torch.nn as nn


def build_criterion(label_mode, device, class_weights=None):
    if label_mode == "single":
        return nn.CrossEntropyLoss()
    if label_mode == "multi":
        weights = torch.tensor(class_weights, device=device) if class_weights else None
        return nn.BCEWithLogitsLoss(pos_weight=weights)
    raise ValueError(f"unknown label_mode: {label_mode}")
