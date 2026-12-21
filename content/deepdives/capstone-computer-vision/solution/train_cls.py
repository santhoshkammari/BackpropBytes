"""Train the breed classifier. One script, every baseline, one table.

    python train_cls.py --model small --epochs 30
    python train_cls.py --model resnet18 --freeze --epochs 5
    python train_cls.py --model convnext_tiny --epochs 15 --aug a3

Writes runs/<tag>/metrics.json (top-1, macro-F1, confusion matrix) and best.pt.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from metrics import confusion, macro_f1
from models import classifier, count_params, freeze_backbone
from pets import Pets, make_split


def run(args, device):
    jitter = args.aug in ("a2", "a3")
    ds = {s: Pets(s, size=args.size, train=s == "train", targets=("breed",),
                 random_crop=s == "train" and args.aug != "a0", jitter=jitter)
          for s in ("train", "val")}
    loaders = {s: DataLoader(d, batch_size=args.batch, shuffle=s == "train",
                             num_workers=args.workers, pin_memory=True) for s, d in ds.items()}
    model = classifier(args.model, num_classes=37, pretrained=args.model != "small").to(device)
    if args.freeze:
        freeze_backbone(model, args.model)
        head = [p for p in model.parameters() if p.requires_grad]
    else:
        head = model.parameters()
    opt = torch.optim.AdamW([{"params": head, "lr": args.lr}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    best, best_f1 = None, -1.0
    history = []
    for epoch in range(args.epochs):
        model.train()
        t0, total = time.time(), 0.0
        for batch in tqdm(loaders["train"], desc=f"epoch {epoch}", leave=False):
            x, y = batch["image"].to(device), batch["breed"].to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
        sched.step()
        acc, f1, cm = evaluate(model, loaders["val"], device)
        history.append({"epoch": epoch, "loss": total / len(ds["train"]), "top1": acc, "f1": f1,
                        "seconds": round(time.time() - t0, 1)})
        print(f"epoch {epoch}: loss {history[-1]['loss']:.3f} top1 {acc:.3f} f1 {f1:.3f}")
        if f1 > best_f1:
            best, best_f1 = {k: v.clone() for k, v in model.state_dict().items()}, f1
    out = Path("runs") / args.tag
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"state": best, "model": args.model, "size": args.size}, out / "best.pt")
    (out / "metrics.json").write_text(json.dumps({
        "args": vars(args), "params": count_params(model), "best_f1": best_f1,
        "confusion": cm.tolist(), "history": history}, indent=1))
    return best_f1


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    cm = torch.zeros(37, 37, dtype=torch.long)
    for batch in loader:
        pred = model(batch["image"].to(device)).argmax(1).cpu()
        cm += confusion(pred, batch["breed"], 37)
    acc = float(cm.diag().sum() / cm.sum())
    return acc, macro_f1(cm), cm


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="small", choices=["small", "resnet18", "mobilenet_v3_large",
                                                         "convnext_tiny", "vit_b_16"])
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--aug", default="a1", choices=["a0", "a1", "a2", "a3"])
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default=None)
    args = p.parse_args()
    args.tag = args.tag or f"{args.model}-{args.aug}-{'frozen' if args.freeze else 'ft'}-s{args.seed}"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if not Path("splits.json").exists():
        make_split()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    f1 = run(args, device)
    print(f"best val macro-F1 {f1:.3f}  -> runs/{args.tag}")
