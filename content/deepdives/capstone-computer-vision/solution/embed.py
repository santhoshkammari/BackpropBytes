"""Embeddings for the photo index, scored with Recall@k and mAP.

    python embed.py --backbone resnet18 --weights runs/resnet18-a1-ft-s0/best.pt
    python embed.py --backbone dinov2

Gallery = test images, query = the same set (each query drops itself). Relevance = same breed.
Every embedding is L2-normalised, so cosine and dot product agree.
"""
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from metrics import recall_at_k, retrieval_map
from models import Features, classifier
from pets import Pets


def trivial(images, size=16):
    """16x16 gray pixels, the baseline that keeps you honest."""
    gray = images.mean(1, keepdim=True)
    return F.adaptive_avg_pool2d(gray, size).flatten(1)


def embed(loader, fn, device):
    feats, labels = [], []
    for batch in tqdm(loader, desc="embed", leave=False):
        x = batch["image"].to(device)
        with torch.no_grad():
            f = fn(x)
        feats.append(F.normalize(f.float().cpu(), dim=1))
        labels.append(batch["breed"])
    return torch.cat(feats), torch.cat(labels)


def run(args, device):
    ds = Pets("test", size=args.size, targets=("breed",))
    loader = DataLoader(ds, batch_size=64, num_workers=args.workers)
    if args.backbone == "trivial":
        fn = lambda x: trivial(x)
    elif args.backbone == "dinov2":
        model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14").to(device).eval()
        fn = lambda x: model(x)
    else:
        model = classifier(args.backbone, num_classes=37, pretrained=not args.weights).to(device)
        if args.weights:
            model.load_state_dict(torch.load(args.weights, map_location=device)["state"])
        model.eval()
        fn = Features(model, args.backbone)
    feats, labels = embed(loader, fn, device)
    out = {"backbone": args.backbone, "weights": args.weights, "n": len(labels),
           **recall_at_k(feats, labels, feats, labels), "mAP": retrieval_map(feats, labels, feats, labels)}
    print(json.dumps(out, indent=1))
    path = Path("runs") / f"retrieval-{args.backbone}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", default="resnet18",
                   choices=["trivial", "dinov2", "resnet18", "mobilenet_v3_large", "convnext_tiny", "vit_b_16"])
    p.add_argument("--weights", default=None, help="checkpoint from train_cls.py (optional)")
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    run(args, "cuda" if torch.cuda.is_available() else "cpu")
