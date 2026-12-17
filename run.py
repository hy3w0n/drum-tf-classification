import argparse
import json
import os
import warnings

import torch
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, Subset

from config import ExperimentConfig
from data.datasets import SingleLabelAudioDataset, MultiLabelAudioDataset
from data.labels import MULTI_LABEL_NUM_CLASSES, SINGLE_LABEL_NUM_CLASSES
from data.transforms import NATIVE_SHAPE, NATIVE_TRANSFORMS
from engine.losses import build_criterion
from engine.train import train
from models.factory import build_model
from utils.seed import set_seed

warnings.filterwarnings(action="ignore")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=["resnet", "swinb", "unet", "vit"])
    p.add_argument("--label-mode", required=True, choices=["single", "multi"])
    p.add_argument("--transform", required=True, choices=list(NATIVE_TRANSFORMS))
    p.add_argument("--base-dir", required=True)
    p.add_argument("--split-file", required=True)
    p.add_argument("--save-dir", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-pretrained", action="store_true")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--cache-dir", default="./cache")
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--device", default="auto")
    return p.parse_args()


def get_device(spec):
    if spec == "auto":
        if not torch.cuda.is_available():
            return torch.device("cpu")
        idx = max(range(torch.cuda.device_count()),
                  key=lambda i: torch.cuda.get_device_properties(i).total_memory)
        spec = f"cuda:{idx}"
    dev = torch.device(spec)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    return dev


def read_split(file_paths, split_file):
    with open(split_file, encoding="utf-8") as f:
        table = json.load(f)["split"]
    idx = {"train": [], "val": [], "test": []}
    for i, path in enumerate(file_paths):
        name = os.path.basename(path)
        if name not in table:
            raise SystemExit(f"{name} is not in {split_file}")
        idx[table[name]].append(i)
    return idx["train"], idx["val"], idx["test"]


def main():
    args = parse_args()
    cfg = ExperimentConfig(
        model_name=args.model,
        label_mode=args.label_mode,
        transform_name=args.transform,
        base_dir=args.base_dir,
        save_dir=args.save_dir,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        use_recon_loss=(args.model == "unet" and args.label_mode == "multi"),
    )
    set_seed(cfg.seed)

    device = get_device(args.device)
    cache_dir = None if (not args.cache_dir or args.cache_dir.lower() == "none") else args.cache_dir
    workers = args.workers if args.workers is not None else max(1, min(os.cpu_count() or 4, 16))

    if cfg.label_mode == "single":
        dataset = SingleLabelAudioDataset(cfg.base_dir, cfg.transform_name, cache_dir=cache_dir, workers=workers)
        num_classes = SINGLE_LABEL_NUM_CLASSES
    else:
        dataset = MultiLabelAudioDataset(cfg.base_dir, cfg.transform_name, cache_dir=cache_dir, workers=workers)
        num_classes = MULTI_LABEL_NUM_CLASSES
    train_idx, val_idx, test_idx = read_split(dataset.file_paths, args.split_file)
    print(f"{cfg.label_mode} {cfg.model_name} {cfg.transform_name} seed {cfg.seed} on {device}: "
          f"train {len(train_idx)}, val {len(val_idx)}, test {len(test_idx)}", flush=True)

    generator = torch.Generator()
    generator.manual_seed(cfg.seed)

    nw = min(4, workers) if cache_dir else workers
    dl_kw = dict(num_workers=nw, pin_memory=(device.type == "cuda"), persistent_workers=(nw > 0))
    train_loader = DataLoader(Subset(dataset, train_idx), batch_size=cfg.batch_size, shuffle=True,
                              generator=generator, **dl_kw)
    val_loader = DataLoader(Subset(dataset, val_idx), batch_size=cfg.batch_size, shuffle=False, **dl_kw)

    model = build_model(cfg.model_name, num_classes, img_size=NATIVE_SHAPE, use_decoder=cfg.use_recon_loss,
                        pretrained=not args.no_pretrained).to(device)

    class_weights = cfg.multi_label_class_weights if cfg.label_mode == "multi" else None
    criterion = build_criterion(cfg.label_mode, device, class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode="min",
                                  factor=cfg.scheduler_factor, patience=cfg.scheduler_patience)
    recon_criterion = torch.nn.MSELoss() if cfg.use_recon_loss else None

    history = train(
        model, train_loader, val_loader,
        optimizer=optimizer, criterion=criterion, device=device,
        epochs=cfg.epochs, patience=cfg.patience, save_dir=cfg.save_dir,
        label_mode=cfg.label_mode, scheduler=scheduler, use_amp=cfg.use_amp,
        recon_criterion=recon_criterion, recon_weight=cfg.recon_weight,
    )

    meta = {
        "model": cfg.model_name, "label_mode": cfg.label_mode, "transform": cfg.transform_name,
        "seed": cfg.seed, "pretrained": (not args.no_pretrained) if cfg.model_name != "unet" else None,
        "input_size": list(NATIVE_SHAPE), "batch_size": cfg.batch_size, "lr": cfg.lr,
        "weight_decay": cfg.weight_decay, "epochs": cfg.epochs, "patience": cfg.patience,
        "class_weights": class_weights, "recon_weight": cfg.recon_weight if cfg.use_recon_loss else None,
        "use_amp": cfg.use_amp and device.type == "cuda",
        "split_file": args.split_file, "n_train": len(train_idx), "n_val": len(val_idx), "n_test": len(test_idx),
        "epochs_run": len(history["val_loss"]),
        "best_val_loss": min(history["val_loss"]) if history["val_loss"] else None,
    }
    with open(os.path.join(cfg.save_dir, "run.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
