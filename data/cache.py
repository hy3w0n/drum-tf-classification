import hashlib
import json
import multiprocessing as mp
import os

import numpy as np

from .transforms import NATIVE_SHAPE


def _build_chunk(args):
    from .transforms import load_image
    transform_name, items = args
    return [(i, load_image(path, transform_name)) for i, path in items]


def build_or_load(cache_dir, tag, file_paths, transform_name, workers=None):
    os.makedirs(cache_dir, exist_ok=True)
    spec = dict(tag=tag, transform=transform_name, shape=list(NATIVE_SHAPE),
                files=[os.path.basename(p) for p in file_paths])
    key = hashlib.sha1(json.dumps(spec, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    npy = os.path.join(cache_dir, f"{tag}_{transform_name}_{key}.npy")
    done = npy[:-4] + ".json"
    n = len(file_paths)
    if os.path.exists(npy) and os.path.exists(done):
        return np.load(npy, mmap_mode="r")

    workers = workers or max(1, min(os.cpu_count() or 1, 16))
    print(f"[cache] {os.path.basename(npy)}: {n} files, {workers} workers", flush=True)
    arr = np.lib.format.open_memmap(npy, mode="w+", dtype=np.uint8, shape=(n,) + NATIVE_SHAPE)
    items = list(enumerate(file_paths))
    chunk = max(1, n // (workers * 8))
    jobs = [(transform_name, items[i:i + chunk]) for i in range(0, n, chunk)]
    with mp.get_context("spawn").Pool(workers) as pool:
        for res in pool.imap_unordered(_build_chunk, jobs):
            for i, img in res:
                arr[i] = img
    arr.flush()
    del arr
    with open(done, "w", encoding="utf-8") as f:
        json.dump({"n": n, "tag": tag, "transform": transform_name}, f)
    return np.load(npy, mmap_mode="r")
