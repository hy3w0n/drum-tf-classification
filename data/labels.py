import os

import numpy as np

SINGLE_LABEL_MAP = {
    "0000": "Silent",
    "0001": "Crash",
    "0002": "HiHat",
    "0006": "Snare",
    "0008": "Tom",
    "0011": "Kick",
    "0012": "Ride",
}

SINGLE_LABEL_NAMES = sorted(set(SINGLE_LABEL_MAP.values()))
SINGLE_LABEL_TO_INDEX = {name: idx for idx, name in enumerate(SINGLE_LABEL_NAMES)}
SINGLE_LABEL_NUM_CLASSES = len(SINGLE_LABEL_NAMES)


def collect_single_label_files(base_dir):
    class_data = {name: [] for name in SINGLE_LABEL_NAMES}
    for file in sorted(os.listdir(base_dir)):
        if not file.endswith(".wav"):
            continue
        key = file[:4]
        if key in SINGLE_LABEL_MAP:
            class_data[SINGLE_LABEL_MAP[key]].append(os.path.join(base_dir, file))

    file_paths, label_names = [], []
    for name in sorted(class_data):
        paths = sorted(class_data[name])
        file_paths.extend(paths)
        label_names.extend([name] * len(paths))
    return file_paths, label_names


# crash, hi-hat, ride, snare, tom, kick
MULTI_LABEL_TO_MULTIHOT = {
    0:    [0, 0, 0, 0, 0, 0],
    1:    [1, 0, 0, 0, 0, 0],
    2:    [0, 1, 0, 0, 0, 0],
    6:    [0, 0, 0, 1, 0, 0],
    8:    [0, 0, 0, 0, 1, 0],
    11:   [0, 0, 0, 0, 0, 1],
    12:   [0, 0, 1, 0, 0, 0],
    106:  [1, 0, 0, 1, 0, 0],
    108:  [1, 0, 0, 0, 1, 0],
    111:  [1, 0, 0, 0, 0, 1],
    206:  [0, 1, 0, 1, 0, 0],
    208:  [0, 1, 0, 0, 1, 0],
    211:  [0, 1, 0, 0, 0, 1],
    608:  [0, 0, 0, 1, 1, 0],
    611:  [0, 0, 0, 1, 0, 1],
    612:  [0, 0, 1, 1, 0, 0],
    811:  [0, 0, 0, 0, 1, 1],
    812:  [0, 0, 1, 0, 1, 0],
    1112: [0, 0, 1, 0, 0, 1],
}
MULTI_LABEL_NUM_CLASSES = len(next(iter(MULTI_LABEL_TO_MULTIHOT.values())))

DEFAULT_MULTI_LABEL_CLASS_WEIGHTS = [1.5, 1.5, 1.0, 1.0, 1.0, 1.0]


def collect_multi_label_files(base_dir):
    file_paths, raw_labels = [], []
    for file in sorted(os.listdir(base_dir)):
        if file.endswith(".wav"):
            file_paths.append(os.path.join(base_dir, file))
            raw_labels.append(int(file[:4]))
    return file_paths, raw_labels


def convert_to_multihot(raw_labels, mapping=None):
    mapping = mapping or MULTI_LABEL_TO_MULTIHOT
    return np.array([mapping[label] for label in raw_labels], dtype=np.float32)
