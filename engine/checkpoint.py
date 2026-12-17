import os

import torch


def save_checkpoint(epoch, model, optimizer, history, best_val_loss, filename, early_stop_counter=0):
    tmp = filename + ".tmp"
    torch.save({
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "history": history,
        "best_val_loss": best_val_loss,
        "early_stop_counter": early_stop_counter,
    }, tmp)
    os.replace(tmp, filename)


def load_checkpoint(filename, model, optimizer):
    fresh = (0, {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc")}, float("inf"), 0)
    if not os.path.isfile(filename):
        return fresh
    try:
        ckpt = torch.load(filename, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        return (ckpt["epoch"] + 1, ckpt["history"], ckpt["best_val_loss"],
                ckpt.get("early_stop_counter", 0))
    except Exception as e:
        print(f"cannot read {filename} ({type(e).__name__}: {e}), starting from epoch 1")
        return fresh
