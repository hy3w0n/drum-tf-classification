import csv
import os
import time

import torch

from .checkpoint import save_checkpoint, load_checkpoint


def _loss(model, features, target, criterion, recon_criterion, recon_weight):
    recon, logits = model(features)
    loss = criterion(logits, target)
    if recon is not None and recon_criterion is not None and recon_weight > 0:
        loss = loss + recon_weight * recon_criterion(recon, features)
    return loss, logits


@torch.no_grad()
def validate(model, loader, criterion, device, label_mode, use_amp=False,
             recon_criterion=None, recon_weight=0.0):
    model.eval()
    total_loss, correct, total, n = 0.0, 0, 0, 0
    for features, labels in loader:
        features = features.to(device)
        labels = labels.to(device)
        target = labels.float() if label_mode == "multi" else labels
        with torch.amp.autocast(device.type, enabled=use_amp):
            loss, logits = _loss(model, features, target, criterion, recon_criterion, recon_weight)
        total_loss += loss.item()
        if label_mode == "single":
            correct += (logits.argmax(1) == labels).sum().item()
        else:
            preds = (torch.sigmoid(logits.float()) > 0.5).int()
            correct += (preds == target.int()).all(dim=1).sum().item()
        total += labels.size(0)
        n += 1
    return total_loss / max(n, 1), correct / max(total, 1)


def _log(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def train(model, train_loader, val_loader, *, optimizer, criterion, device,
          epochs, patience, save_dir, label_mode, scheduler=None,
          use_amp=True, recon_criterion=None, recon_weight=0.0):
    use_amp = use_amp and (device.type == "cuda")
    os.makedirs(save_dir, exist_ok=True)
    best_path = os.path.join(save_dir, "best.pth")
    last_path = os.path.join(save_dir, "last.pth")
    log_path = os.path.join(save_dir, "epoch_log.csv")

    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

    start_epoch, history, best_val_loss, early_stop_counter = load_checkpoint(last_path, model, optimizer)
    if start_epoch > 0:
        print(f"resuming at epoch {start_epoch + 1}")

    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        model.train()
        running_loss, correct, total = 0.0, 0, 0

        for features, labels in train_loader:
            features = features.to(device)
            labels = labels.to(device)
            target = labels.float() if label_mode == "multi" else labels

            optimizer.zero_grad()
            with torch.amp.autocast(device.type, enabled=use_amp):
                loss, logits = _loss(model, features, target, criterion, recon_criterion, recon_weight)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += loss.item()
            if label_mode == "single":
                correct += (logits.argmax(1) == labels).sum().item()
            else:
                preds = (torch.sigmoid(logits) > 0.5).int()
                correct += (preds == target.int()).all(dim=1).sum().item()
            total += labels.size(0)

        train_loss = running_loss / max(len(train_loader), 1)
        train_acc = correct / max(total, 1)
        val_loss, val_acc = validate(model, val_loader, criterion, device, label_mode,
                                     use_amp=use_amp, recon_criterion=recon_criterion,
                                     recon_weight=recon_weight)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        _log(log_path, {"epoch": epoch + 1, "train_loss": train_loss, "train_acc": train_acc,
                        "val_loss": val_loss, "val_acc": val_acc,
                        "lr": optimizer.param_groups[0]["lr"], "seconds": round(time.time() - t0, 2)})
        print(f"[{epoch + 1}/{epochs}] train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}", flush=True)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            early_stop_counter = 0
            save_checkpoint(epoch, model, optimizer, history, best_val_loss, best_path)
        else:
            early_stop_counter += 1

        save_checkpoint(epoch, model, optimizer, history, best_val_loss, last_path,
                        early_stop_counter=early_stop_counter)

        if scheduler is not None:
            scheduler.step(val_loss)

        if early_stop_counter >= patience:
            print(f"early stopping at epoch {epoch + 1}, best val_loss={best_val_loss:.4f}")
            break

    return history
