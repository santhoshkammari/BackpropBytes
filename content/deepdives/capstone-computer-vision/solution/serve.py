"""One model, two front doors: a CLI and a tiny HTTP API.

    python serve.py predict data/oxford-iiit-pet/images/Abyssinian_1.jpg
    uvicorn serve:app --port 8000
    curl -s localhost:8000/predict -H 'content-type: application/json' \\
         -d '{"paths": ["data/oxford-iiit-pet/images/Abyssinian_1.jpg"]}'

Loads once: the breed classifier, the segmentation U-Net (if a checkpoint is given),
and a gallery of L2-normalised embeddings (if a .npz is given) for "more like this".
Every prediction is a plain dict, so the CLI and the API return the same thing.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from models import UNet, classifier
from pets import MEAN, STD, breed_names

MEAN_T, STD_T = torch.tensor(MEAN), torch.tensor(STD)
STATE = {}


def load(cls_weights, seg_weights=None, gallery=None, model="resnet18", size=224):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = classifier(model, num_classes=37, pretrained=False).to(device).eval()
    ckpt = torch.load(cls_weights, map_location=device)
    net.load_state_dict(ckpt["state"] if "state" in ckpt else ckpt)
    STATE.update(model=net, device=device, size=size, names=breed_names(), seg=None, gallery=None)
    if seg_weights:
        seg = UNet().to(device).eval()
        seg.load_state_dict(torch.load(seg_weights, map_location=device))
        STATE["seg"] = seg
    if gallery:
        g = np.load(gallery)
        STATE["gallery"] = (torch.tensor(g["embedding"]), g["name"])
    return STATE


def prepare(path, size):
    image = Image.open(path).convert("RGB")
    w, h = image.size
    scale = size / min(w, h)
    image = image.resize((max(size, round(w * scale)), max(size, round(h * scale))))
    left, top = (image.width - size) // 2, (image.height - size) // 2
    image = image.crop((left, top, left + size, top + size))
    x = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255
    return (x - MEAN_T[:, None, None]) / STD_T[:, None, None]


@torch.no_grad()
def predict(paths):
    net, device, size = STATE["model"], STATE["device"], STATE["size"]
    out = []
    for path in paths:
        x = prepare(path, size)[None].to(device)
        prob = net(x).softmax(1)[0]
        record = {"path": str(path), "breed": STATE["names"][int(prob.argmax())],
                  "confidence": round(float(prob.max()), 4)}
        features = None
        if STATE["seg"] is not None:
            mask = STATE["seg"](x).argmax(1)[0].cpu()
            record["pet_fraction"] = round(float((mask == 0).float().mean()), 4)
            record["boundary_fraction"] = round(float((mask == 2).float().mean()), 4)
        if STATE["gallery"] is not None:
            features = F.normalize(feature_vector(net, x), dim=1).cpu()
            sim = (features @ STATE["gallery"][0].T)[0]
            top = sim.argsort(descending=True)[:5]
            record["neighbours"] = [{"name": STATE["gallery"][1][i], "cosine": round(float(sim[i]), 4)}
                                    for i in top]
            record["duplicate"] = bool(sim.max() > 0.97)
        out.append(record)
    return out


def feature_vector(net, x):
    """Penultimate features, without importing the hook machinery twice."""
    feats = {}
    handle = net.avgpool.register_forward_hook(lambda m, i, o: feats.update(out=o))
    net(x)
    handle.remove()
    return feats["out"].flatten(1)


def cli():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("predict")
    q.add_argument("images", nargs="+")
    q.add_argument("--weights", default="runs/resnet18-a1-ft-s0/best.pt")
    q.add_argument("--model", default="resnet18")
    q.add_argument("--seg", default=None)
    q.add_argument("--gallery", default=None)
    args = p.parse_args()
    load(args.weights, args.seg, args.gallery, args.model)
    print(json.dumps(predict(args.images), indent=1))


# ------------------------------------------------------------------ HTTP
def create_app():
    from fastapi import FastAPI
    from pydantic import BaseModel

    class Request(BaseModel):
        paths: list[str]

    app = FastAPI(title="Pet Photo Organizer")

    @app.get("/health")
    def health():
        return {"ok": True, "model": STATE["model"].__class__.__name__}

    @app.post("/predict")
    def predict_endpoint(req: Request):
        if not STATE:
            return {"error": "call serve.load(...) first, or start through the CLI"}
        return predict(req.paths)

    return app


try:
    app = create_app()
except ImportError:
    app = None  # fastapi not installed: the CLI still works


if __name__ == "__main__":
    cli()
