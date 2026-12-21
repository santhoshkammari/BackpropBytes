"""The FitCheck training loop.

One loop, many flags: optimizer, schedule, AMP, gradient accumulation, resume and
checkpointing are Config fields, so every ablation in the capstone is one call.
"""
import argparse
import json
import math
import os
import random
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from . import data
from .model import SmallCNN, SmallMLP


@dataclass
class Config:
    epochs: int = 3
    batch_size: int = 256
    lr: float = 3e-3
    weight_decay: float = 0.01
    optimizer: str = "adamw"      # sgd | adam | adamw
    schedule: str = "cosine"      # constant | cosine | onecycle
    amp: str = "off"              # off | bf16 | fp16
    accumulate: int = 1          # micro-batches per optimizer step
    label_smoothing: float = 0.0
    checkpoint_every: int = 0     # optimizer steps between checkpoints, 0 = never
    resume: str = ""             # checkpoint to continue from
    out: str = "/tmp/fitcheck"
    seed: int = 0
    limit: int = 0               # use only the first N training images (0 = all)
    model: str = "cnn"            # cnn | mlp
    device: str = "auto"
    workers: int = 0
    root: str = "/tmp/fmdata"


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_loaders(batch_size=256, workers=0, limit=0, root="/tmp/fmdata", device="cpu"):
    """Train / val / test loaders from the idx files, normalized with the train stats."""
    d = data.load(root)
    xtr, ytr, xva, yva = data.split(d["x_train"], d["y_train"], val=min(10_000, len(d["x_train"]) // 5))
    mean, std = data.stats(xtr)

    def tens(x, y):
        x = torch.from_numpy(data.normalize(x, mean, std)).unsqueeze(1)
        return TensorDataset(x, torch.tensor(y, dtype=torch.long))

    tr, va, te = tens(xtr, ytr), tens(xva, yva), tens(d["x_test"], d["y_test"])
    if limit:
        tr = torch.utils.data.Subset(tr, range(min(limit, len(tr))))
    pin = torch.device(device).type == "cuda"
    return (
        DataLoader(tr, batch_size, shuffle=True, num_workers=workers, pin_memory=pin),
        DataLoader(va, 512, num_workers=workers, pin_memory=pin),
        DataLoader(te, 512, num_workers=workers, pin_memory=pin),
    )


def make_model(name="cnn"):
    return SmallCNN() if name == "cnn" else SmallMLP()


def make_optimizer(model, cfg):
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(model.parameters(), lr=cfg.lr, momentum=0.9, weight_decay=cfg.weight_decay)
    if cfg.optimizer == "adam":
        return torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    return torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)


def make_scheduler(opt, cfg, total_steps):
    """constant, cosine with a short warmup, or the 1cycle policy."""
    if cfg.schedule == "onecycle":
        return torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=total_steps)
    if cfg.schedule == "cosine":
        warm = max(1, total_steps // 20)

        def fn(s):
            if s < warm:
                return (s + 1) / warm
            return 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total_steps - warm)))

        return torch.optim.lr_scheduler.LambdaLR(opt, fn)
    return torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)


@torch.no_grad()
def evaluate(model, loader, device, loss_fn=None):
    """Mean loss and accuracy over a loader."""
    model.eval()
    loss_fn = loss_fn or nn.CrossEntropyLoss()
    tot, correct, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        logits = model(x)
        tot += loss_fn(logits, y).item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        n += len(y)
    return tot / n, correct / n


@torch.no_grad()
def confusion(model, loader, device, classes=10):
    """Confusion matrix (rows: true, cols: predicted)."""
    model.eval()
    m = torch.zeros(classes, classes, dtype=torch.long)
    for x, y in loader:
        pred = model(x.to(device)).argmax(1).cpu()
        for t, p in zip(y, pred):
            m[t, p] += 1
    return m


def save_checkpoint(path, model, opt, sched, epoch, step, history, cfg):
    """Everything needed to continue exactly: weights, optimizer, schedule, counters, RNG."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "sched": sched.state_dict(),
            "epoch": epoch,
            "step": step,
            "history": history,
            "cfg": cfg.__dict__,
            "rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
        path,
    )


def load_checkpoint(path, model, opt=None, sched=None):
    """Restore a checkpoint; returns the saved dict (epoch, step, history)."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    if opt is not None:
        opt.load_state_dict(ck["opt"])
    if sched is not None:
        sched.load_state_dict(ck["sched"])
    torch.set_rng_state(ck["rng"])
    if ck["cuda_rng"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(ck["cuda_rng"])
    return ck


def train(cfg, model=None, train_dl=None, val_dl=None, log=print):
    """Train with cfg; returns (history, model). Resume continues from cfg.resume."""
    seed_everything(cfg.seed)
    device = pick_device(cfg.device)
    if train_dl is None:
        train_dl, val_dl, _ = make_loaders(cfg.batch_size, cfg.workers, cfg.limit, cfg.root, device)
    model = (model or make_model(cfg.model)).to(device)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    opt = make_optimizer(model, cfg)
    total_steps = len(train_dl) * cfg.epochs
    sched = make_scheduler(opt, cfg, total_steps)

    start, history = 0, {"epoch": [], "train_loss": [], "val_loss": [], "val_acc": [], "seconds": []}
    if cfg.resume:
        ck = load_checkpoint(cfg.resume, model, opt, sched)
        start = ck["epoch"] + 1
        history = ck["history"]

    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(cfg.amp)
    use_amp = amp_dtype is not None and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp and amp_dtype == torch.float16)
    step = history["epoch"][-1] * len(train_dl) if history["epoch"] else 0
    accum = max(1, cfg.accumulate)

    for epoch in range(start, cfg.epochs):
        t0 = time.time()
        model.train()
        run, seen = 0.0, 0
        opt.zero_grad(set_to_none=True)
        for i, (x, y) in enumerate(train_dl):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=use_amp):
                loss = loss_fn(model(x), y)
            scaler.scale(loss / accum).backward()
            if (i + 1) % accum == 0 or i + 1 == len(train_dl):
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            run += loss.item() * len(y)
            seen += len(y)
            step += 1
            if cfg.checkpoint_every and step % cfg.checkpoint_every == 0:
                save_checkpoint(os.path.join(cfg.out, "ckpt.pt"), model, opt, sched, epoch, step, history, cfg)
        val_loss, val_acc = evaluate(model, val_dl, device, loss_fn)
        history["epoch"].append(epoch)
        history["train_loss"].append(run / seen)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["seconds"].append(time.time() - t0)
        log(f"epoch {epoch + 1}/{cfg.epochs} train {run / seen:.4f} val {val_loss:.4f} acc {val_acc:.4f} {history['seconds'][-1]:.1f}s")

    save_checkpoint(os.path.join(cfg.out, "last.pt"), model, opt, sched, cfg.epochs - 1, step, history, cfg)
    return history, model


def main():
    p = argparse.ArgumentParser(description="Train the FitCheck classifier")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--model", default="cnn", choices=["cnn", "mlp"])
    p.add_argument("--optimizer", default="adamw", choices=["sgd", "adam", "adamw"])
    p.add_argument("--schedule", default="cosine", choices=["constant", "cosine", "onecycle"])
    p.add_argument("--amp", default="off", choices=["off", "bf16", "fp16"])
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", default="/tmp/fitcheck")
    p.add_argument("--root", default="/tmp/fmdata")
    p.add_argument("--resume", default="")
    a = p.parse_args()
    history, _ = train(Config(**vars(a)))
    print(json.dumps(history, indent=1))


if __name__ == "__main__":
    main()
