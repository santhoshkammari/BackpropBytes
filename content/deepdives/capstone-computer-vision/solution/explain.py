"""Explain the classifier and try to break it.

    python explain.py --weights runs/convnext_tiny-a1-ft-s0/best.pt --model convnext_tiny

Writes to figs/:
  gradcam.png      5 right and 5 wrong predictions, heat map over the image
  occlusion.png    a 32x32 patch sweep, true-class probability per patch
  deletion.png     class probability vs fraction removed, Grad-CAM ranking vs random
  sanity.png       the same map after randomising the last block's weights
  corruptions.json accuracy under blur, noise, low contrast, rotation, head occlusion,
                   plus the deletion AUC of each ranking
Then prints one paragraph on a belief the numbers changed.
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

from models import GradCAM, classifier, target_layer
from pets import MEAN, STD, Pets, breed_names

MEAN_T, STD_T = torch.tensor(MEAN), torch.tensor(STD)


def unnormalize(x):
    return (x.cpu() * STD_T[:, None, None] + MEAN_T[:, None, None]).clamp(0, 1)


def load(args, device):
    model = classifier(args.model, num_classes=37, pretrained=False).to(device)
    ckpt = torch.load(args.weights, map_location=device)
    model.load_state_dict(ckpt["state"] if "state" in ckpt else ckpt)
    return model.eval(), (ckpt.get("size") if isinstance(ckpt, dict) else None) or args.size


def gradcam_figure(model, cam, images, labels, names, path):
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    with torch.no_grad():
        pred = model(images).argmax(1)
    right = (pred == labels).nonzero().flatten()[:5]
    wrong = (pred != labels).nonzero().flatten()[:5]
    for row, idx in enumerate((right, wrong)):
        for col, i in enumerate(idx):
            heat, cls = cam(images[i:i + 1])
            ax = axes[row, col]
            ax.imshow(unnormalize(images[i]).permute(1, 2, 0))
            ax.imshow(heat[0].cpu(), cmap="jet", alpha=0.45)
            ax.set_title(f"pred {names[int(cls)]}\ntrue {names[int(labels[i])]}", fontsize=8)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


@torch.no_grad()
def occlusion(model, image, label, patch=32, stride=16):
    """True-class probability with each patch zeroed (zero = the training mean colour)."""
    _, h, w = image.shape
    grid = torch.zeros((h - patch) // stride + 1, (w - patch) // stride + 1)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            x = image[None].clone()
            x[0, :, i * stride:i * stride + patch, j * stride:j * stride + patch] = 0
            grid[i, j] = model(x).softmax(1)[0, label]
    return grid


def deletion(model, cam, image, label, steps=10):
    """Class probability as the top-k% ranked pixels are zeroed, against random removal."""
    heat, _ = cam(image[None])
    order = heat[0].flatten().argsort(descending=True)
    rand = torch.randperm(order.numel())
    scores = {"gradcam": [], "random": []}
    for frac in np.linspace(0.05, 0.5, steps):
        n = int(frac * order.numel())
        for name, idx in (("gradcam", order[:n]), ("random", rand[:n])):
            x = image.clone()
            x.flatten(1)[0, idx] = 0
            with torch.no_grad():
                scores[name].append(float(model(x[None]).softmax(1)[0, label]))
    return scores


@torch.no_grad()
def accuracy(model, loader, device, corrupt=None):
    correct = total = 0
    for batch in loader:
        x, y = batch["image"].to(device), batch["breed"]
        if corrupt == "blur":
            x = F.avg_pool2d(x, 5, 1, 2)
        elif corrupt == "noise":
            x = x + 0.1 * torch.randn_like(x)
        elif corrupt == "contrast":
            x = (x - x.mean()) * 0.3 + x.mean()
        elif corrupt == "rotate":
            x = torch.rot90(x, 1, dims=(2, 3))
        elif corrupt == "occlude_head":
            x = x.clone()
            for img, box in zip(x, batch["box"]):
                img[:, int(box[1]):int(box[3]), int(box[0]):int(box[2])] = 0
        correct += (model(x).argmax(1).cpu() == y).sum().item()
        total += len(y)
    return correct / total


def main(args, device):
    model, size = load(args, device)
    loader = DataLoader(Pets("val", size=size, targets=("breed", "box")), batch_size=10)
    batch = next(iter(loader))
    images, labels = batch["image"].to(device), batch["breed"]
    names = breed_names()
    Path("figs").mkdir(exist_ok=True)
    cam = GradCAM(model, target_layer(model, args.model))

    gradcam_figure(model, cam, images, labels, names, "figs/gradcam.png")

    image, label = images[0], int(labels[0])
    occ = occlusion(model, image, label)
    fig, ax = plt.subplots(1, 2, figsize=(8, 4))
    ax[0].imshow(unnormalize(image).permute(1, 2, 0))
    ax[0].set_title("image")
    ax[1].imshow(occ, cmap="inferno")
    ax[1].set_title("occlusion: true-class prob")
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    fig.savefig("figs/occlusion.png", dpi=110)
    plt.close(fig)

    scores = deletion(model, cam, image, label)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for name, values in scores.items():
        ax.plot(np.linspace(0.05, 0.5, len(values)), values, marker="o", label=name)
    ax.set_xlabel("fraction of pixels removed")
    ax.set_ylabel("class probability")
    ax.legend()
    fig.tight_layout()
    fig.savefig("figs/deletion.png", dpi=110)
    plt.close(fig)
    auc = {k: float(np.trapezoid(v, dx=1 / len(v))) for k, v in scores.items()}

    # sanity check (Adebayo et al.): randomise the last block, the map must change
    with torch.no_grad():
        for p in target_layer(model, args.model).parameters():
            p.normal_(0, 0.01)
    random_heat, _ = cam(image[None])
    fig, ax = plt.subplots(1, 2, figsize=(8, 4))
    ax[0].imshow(unnormalize(image).permute(1, 2, 0))
    ax[1].imshow(random_heat[0].cpu(), cmap="jet")
    ax[1].set_title("Grad-CAM after weight randomisation")
    for a in ax:
        a.axis("off")
    fig.tight_layout()
    fig.savefig("figs/sanity.png", dpi=110)
    plt.close(fig)

    model, _ = load(args, device)  # real weights back
    corruption = {"none": accuracy(model, loader, device)}
    for name in ("blur", "noise", "contrast", "rotate", "occlude_head"):
        corruption[name] = accuracy(model, loader, device, corrupt=name)
    result = {"corruptions": corruption, "deletion_auc": auc}
    (Path("figs") / "corruptions.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))
    print("\nWhat changed my mind: one sentence, after you look at the figures.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="convnext_tiny")
    p.add_argument("--weights", required=True)
    p.add_argument("--size", type=int, default=224)
    args = p.parse_args()
    main(args, "cuda" if torch.cuda.is_available() else "cpu")
