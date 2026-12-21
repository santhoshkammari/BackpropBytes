"""The FitCheck training loop. TODO(M2, M3, M5, M6)."""
import argparse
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
    # TODO(M3): OneCycleLR for "onecycle"; LambdaLR with warmup + cosine
    # for "cosine"; LambdaLR(1.0) for "constant". Check the lr curve by hand.
    raise NotImplementedError("M3: make_scheduler")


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


def save_checkpoint(path, model, opt, sched, epoch, step, history, cfg):
    """Everything needed to continue exactly: weights, optimizer, schedule, counters, RNG."""
    # TODO(M6): torch.save a dict with all of the above (and the RNG states).
    raise NotImplementedError("M6: save_checkpoint")


def load_checkpoint(path, model, opt=None, sched=None):
    """Restore a checkpoint; returns the saved dict (epoch, step, history)."""
    # TODO(M6): the inverse of save_checkpoint, including the RNG states.
    raise NotImplementedError("M6: load_checkpoint")


def train(cfg, model=None, train_dl=None, val_dl=None, log=print):
    """Train with cfg; returns (history, model). Resume continues from cfg.resume."""
    # TODO(M2): the loop. Per epoch: iterate the loader, autocast, loss,
    # backward, optimizer step, scheduler step, then evaluate on val.
    # TODO(M5): scale the loss by 1/accumulate, step every `accumulate` micro-batches,
    # and use a GradScaler when amp == "fp16".
    # TODO(M6): if cfg.resume, restore and start at the saved epoch + 1;
    # save a checkpoint every cfg.checkpoint_every steps and one at the end.
    raise NotImplementedError("M2: train")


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
    print(history)


if __name__ == "__main__":
    main()
