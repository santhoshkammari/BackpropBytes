"""Train the pet segmentation U-Net.

    python train_seg.py --size 128 --loss ce
    python train_seg.py --size 256 --loss ce_dice

Three-class trimap (0 pet, 1 background, 2 boundary). Masks are scored at the training
resolution, the same for every run in the table. Writes runs/<tag>/metrics.json with mIoU
and per-class IoU, plus a 6-image grid of the best and worst masks.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from metrics import confusion, miou
from models import UNet
from pets import Pets, make_split

MEAN, STD = torch.tensor([0.485, 0.456, 0.406]), torch.tensor([0.229, 0.224, 0.225])


def unnormalize(x):
    return (x.cpu() * STD[:, None, None] + MEAN[:, None, None]).clamp(0, 1)


def dice_loss(logits, target, eps=1.0):
    """Soft Dice over classes, averaged. Handles an empty class via eps."""
    prob = logits.softmax(1)
    onehot = F.one_hot(target, logits.shape[1]).permute(0, 3, 1, 2).float()
    dims = (0, 2, 3)
    inter = (prob * onehot).sum(dims)
    denom = prob.sum(dims) + onehot.sum(dims)
    return 1 - ((2 * inter + eps) / (denom + eps)).mean()


def loss_fn(name):
    ce = torch.nn.CrossEntropyLoss()
    if name == "ce":
        return ce
    return lambda logits, target: ce(logits, target) + dice_loss(logits, target)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    cm = torch.zeros(3, 3, dtype=torch.long)
    scores, rows = [], []
    for batch in loader:
        logits = model(batch["image"].to(device))
        pred = logits.argmax(1).cpu()
        cm += confusion(pred, batch["mask"], 3)
        scores += (pred == batch["mask"]).float().mean((1, 2)).tolist()
        rows += [(unnormalize(img), pred[i], batch["mask"][i]) for i, img in enumerate(batch["image"])]
    return cm, scores, rows


def grid(rows, scores, path):
    order = np.argsort(scores)
    pick = [rows[i] for i in list(order[:3]) + list(order[-3:])]
    fig, axes = plt.subplots(6, 3, figsize=(6, 12))
    for ax, (img, pred, true) in zip(axes, pick):
        ax[0].imshow(img.permute(1, 2, 0))
        ax[0].set_title("image")
        ax[1].imshow(pred, vmin=0, vmax=2)
        ax[1].set_title("pred")
        ax[2].imshow(true, vmin=0, vmax=2)
        ax[2].set_title("trimap")
        for a in ax:
            a.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def run(args, device):
    out = Path("runs") / args.tag
    out.mkdir(parents=True, exist_ok=True)
    ds = {s: Pets(s, size=args.size, train=s == "train", targets=("mask",), jitter=False)
          for s in ("train", "val")}
    loaders = {s: DataLoader(d, batch_size=args.batch, shuffle=s == "train", num_workers=args.workers)
               for s, d in ds.items()}
    model = UNet(base=args.width).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    criterion = loss_fn(args.loss)
    best_miou, best_cm, best_rows, best_scores = -1, None, None, None
    history = []
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for batch in tqdm(loaders["train"], desc=f"epoch {epoch}", leave=False):
            x, y = batch["image"].to(device), batch["mask"].to(device)
            opt.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
        sched.step()
        cm, scores, rows = evaluate(model, loaders["val"], device)
        mean_iou, per_class = miou(cm)
        history.append({"epoch": epoch, "loss": total / len(ds["train"]), "miou": mean_iou,
                        "per_class": per_class.tolist()})
        print(f"epoch {epoch}: loss {history[-1]['loss']:.3f} mIoU {mean_iou:.3f} "
              f"per-class {np.round(per_class, 3)}")
        if mean_iou > best_miou:
            best_miou, best_cm, best_rows, best_scores = mean_iou, cm, rows, scores
            torch.save(model.state_dict(), out / "best.pt")
    _, per_class = miou(best_cm)
    (out / "metrics.json").write_text(json.dumps({
        "args": vars(args), "miou": best_miou, "per_class": per_class.tolist(),
        "confusion": best_cm.tolist(), "history": history}, indent=1))
    grid(best_rows, best_scores, out / "masks.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, default=128, choices=[128, 256])
    p.add_argument("--loss", default="ce", choices=["ce", "ce_dice"])
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default=None)
    args = p.parse_args()
    args.tag = args.tag or f"unet-{args.size}-{args.loss}"
    torch.manual_seed(args.seed)
    if not Path("splits.json").exists():
        make_split()
    run(args, "cuda" if torch.cuda.is_available() else "cpu")
