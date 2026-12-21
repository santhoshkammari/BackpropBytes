"""Train the head-box detector and score it COCO-style.

    python train_det.py --epochs 8

One class (`head`), one box per image. Head boxes only exist for trainval images, so this
trains and scores inside trainval (train -> val). The trivial baseline is the whole image as
one box with score 1: it shows what "finds the object, cannot localize it" scores.

pycocotools is the reference scorer. If it is not installed, the readable mAP in metrics.py
is used and the report says so.
"""
import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from tqdm import tqdm

from metrics import detection_map
from pets import Pets, make_split


def collate(batch):
    images = [b["image"] for b in batch]
    targets = [{"boxes": b["box"][None].float(), "labels": torch.ones(1, dtype=torch.long)} for b in batch]
    return images, targets


def build():
    """COCO-pretrained detector, new 2-class head (background + head)."""
    model = fasterrcnn_mobilenet_v3_large_fpn(weights="DEFAULT")
    model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features, 2)
    return model


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    preds, gts, seconds = [], [], 0.0
    k = 0
    for images, targets in tqdm(loader, desc="val", leave=False):
        t0 = time.time()
        out = model([i.to(device) for i in images])
        seconds += time.time() - t0
        for o, t in zip(out, targets):
            preds.append({"image": k, "boxes": o["boxes"].cpu(), "scores": o["scores"].cpu(),
                          "labels": o["labels"].cpu()})
            gts.append({"image": k, "boxes": t["boxes"], "labels": t["labels"]})
            k += 1
    return preds, gts, seconds / len(loader.dataset)


def baseline(loader):
    """The whole image, one box, score 1."""
    preds, gts, k = [], [], 0
    for images, targets in loader:
        for img, t in zip(images, targets):
            _, h, w = img.shape
            preds.append({"image": k, "boxes": torch.tensor([[0.0, 0.0, w, h]]),
                          "scores": torch.tensor([1.0]), "labels": torch.tensor([1])})
            gts.append({"image": k, "boxes": t["boxes"], "labels": t["labels"]})
            k += 1
    return preds, gts


def score(preds, gts):
    """AP50 and AP@[.5:.95]. Uses pycocotools when available, metrics.py otherwise."""
    try:
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
    except ImportError:
        ap, per_thr = detection_map(preds, gts)
        return {"AP": ap, "AP50": per_thr[0], "source": "metrics.py (pycocotools not installed)"}
    images = sorted({g["image"] for g in gts})
    gt = {"images": [{"id": i} for i in images],
          "annotations": [{"id": j, "image_id": g["image"], "category_id": 1,
                           "bbox": [*g["boxes"][0, :2].tolist(),
                                    *(g["boxes"][0, 2:] - g["boxes"][0, :2]).tolist()],
                           "area": float((g["boxes"][0, 2:] - g["boxes"][0, :2]).prod()),
                           "iscrowd": 0}
                          for j, g in enumerate(gts)],
          "categories": [{"id": 1, "name": "head"}]}
    res = [{"image_id": p["image"], "category_id": 1, "score": float(s),
            "bbox": [*b[:2].tolist(), *(b[2:] - b[:2]).tolist()]}
           for p in preds for b, s in zip(p["boxes"], p["scores"])]
    coco = COCO()
    coco.dataset = gt
    coco.createIndex()
    e = COCOeval(coco, coco.loadRes(res), "bbox")
    e.evaluate(), e.accumulate(), e.summarize()
    return {"AP": e.stats[0], "AP50": e.stats[1], "AP75": e.stats[2], "AR100": e.stats[8],
            "source": "pycocotools"}


def run(args, device):
    out = Path("runs") / args.tag
    out.mkdir(parents=True, exist_ok=True)
    ds = {s: Pets(s, size=args.size, train=s == "train", targets=("box",), jitter=False)
          for s in ("train", "val")}
    loaders = {s: DataLoader(d, batch_size=args.batch, shuffle=s == "train", collate_fn=collate,
                             num_workers=args.workers) for s, d in ds.items()}
    model = build().to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    history = []
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for images, targets in tqdm(loaders["train"], desc=f"epoch {epoch}", leave=False):
            images = [i.to(device) for i in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            losses = model(images, targets)
            loss = sum(losses.values())
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        sched.step()
        preds, gts, ms = predict(model, loaders["val"], device)
        row = {"epoch": epoch, "loss": total / len(loaders["train"]), "ms_per_image": 1000 * ms, **score(preds, gts)}
        history.append(row)
        print(row)
    base_preds, base_gts = baseline(loaders["val"])
    summary = {"args": vars(args), "baseline_whole_image": score(base_preds, base_gts),
               "trained": history[-1], "history": history}
    (out / "metrics.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="fasterrcnn-mnv3")
    args = p.parse_args()
    torch.manual_seed(args.seed)
    if not Path("splits.json").exists():
        make_split()
    run(args, "cuda" if torch.cuda.is_available() else "cpu")
