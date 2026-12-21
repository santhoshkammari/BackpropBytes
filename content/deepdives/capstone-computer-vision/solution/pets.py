"""Oxford-IIIT Pet: one split, four targets (breed, trimap, head box, name).

Layout expected:
    data/oxford-iiit-pet/images/*.jpg
    data/oxford-iiit-pet/annotations/{trimaps,xmls,trainval.txt,test.txt}
"""
import json
import random
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import RandomResizedCrop
from torchvision.transforms import functional as TF

ROOT = Path("data/oxford-iiit-pet")
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def rows(name):
    text = (ROOT / "annotations" / name).read_text().splitlines()
    return [line.split() for line in text if line.strip()]


def breed_names():
    """Class id (0-36) -> breed name, in the dataset's own order."""
    ids = {int(cls) - 1: name.rsplit("_", 1)[0] for name, cls, _, _ in rows("trainval.txt")}
    return [ids[i] for i in sorted(ids)]


def labels():
    """Image name -> class id, for every image in both official splits."""
    out = {}
    for file in ("trainval.txt", "test.txt"):
        for name, cls, *_ in rows(file):
            out[name] = int(cls) - 1
    return out


def make_split(path="splits.json", val_frac=0.15, seed=0):
    """Stratified by breed, from trainval only. Test is never mixed in."""
    by_breed = defaultdict(list)
    for name, cls, _, _ in rows("trainval.txt"):
        by_breed[int(cls)].append(name)
    train, val = [], []
    rng = random.Random(seed)
    for cls in sorted(by_breed):
        names = by_breed[cls]
        rng.shuffle(names)
        cut = max(1, round(len(names) * val_frac))
        val += names[:cut]
        train += names[cut:]
    test = [r[0] for r in rows("test.txt")]
    split = {"train": sorted(train), "val": sorted(val), "test": test}
    assert not set(train) & set(val) and not set(train + val) & set(test)
    Path(path).write_text(json.dumps(split, indent=0))
    return split


def load_split(path="splits.json"):
    return json.loads(Path(path).read_text())


def read_box(xml):
    """PASCAL VOC (1-based, inclusive) -> (x1, y1, x2, y2), 0-based half-open."""
    b = ET.parse(xml).getroot().find("object/bndbox")
    x1, y1, x2, y2 = (float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
    return torch.tensor([x1 - 1, y1 - 1, x2, y2])


def mask_of(png):
    """Trimap -> 0 pet, 1 background, 2 boundary."""
    return torch.from_numpy(np.array(Image.open(png))).long() - 1


def resize_mask(mask, h, w):
    """Nearest-neighbour resize for a 2D class mask. Never bilinear: it invents boundary pixels."""
    return F.interpolate(mask[None, None].float(), (h, w), mode="nearest")[0, 0].long()


class Pets(Dataset):
    """One dataset for all three tasks. Ask only for the targets you need."""

    def __init__(self, which, splits=None, size=224, train=False, targets=("breed",),
                 normalize=True, jitter=False, random_crop=None):
        self.split = (splits or load_split())[which]
        self.labels = labels()
        self.size = size
        self.train = train
        self.random_crop = train if random_crop is None else random_crop
        self.targets = set(targets)
        self.normalize = normalize
        self.jitter = jitter

    def __len__(self):
        return len(self.split)

    def __getitem__(self, i):
        name = self.split[i]
        image = Image.open(ROOT / "images" / f"{name}.jpg").convert("RGB")
        mask = mask_of(ROOT / "annotations" / "trimaps" / f"{name}.png") if "mask" in self.targets else None
        box = read_box(ROOT / "annotations" / "xmls" / f"{name}.xml") if "box" in self.targets else None
        image, mask, box = self.geometry(image, mask, box)
        image = TF.to_tensor(image)
        if self.normalize:
            image = TF.normalize(image, MEAN, STD)
        out = {"image": image, "name": name}
        if "breed" in self.targets:
            out["breed"] = torch.tensor(self.labels[name])
        if mask is not None:
            out["mask"] = mask
        if box is not None:
            out["box"] = box
        return out

    def geometry(self, image, mask, box):
        """The same crop and flip for image, mask and box. Masks always use nearest."""
        if self.random_crop:
            image, mask, box = self.random_geometry(image, mask, box)
        else:
            image, mask, box = self.eval_geometry(image, mask, box)
        if box is not None:
            box = torch.stack([box[0], box[1], box[2].clamp(min=box[0] + 1), box[3].clamp(min=box[1] + 1)])
        return image, mask, box

    def eval_geometry(self, image, mask, box):
        """Resize the short side to `size`, then center crop. Deterministic."""
        w0, h0 = image.size
        scale = self.size / min(w0, h0)
        w, h = max(self.size, round(w0 * scale)), max(self.size, round(h0 * scale))
        image = TF.resize(image, [h, w], antialias=True)
        left, top = (w - self.size) // 2, (h - self.size) // 2
        image = TF.center_crop(image, [self.size, self.size])
        if mask is not None:
            mask = resize_mask(mask, h, w)[top:top + self.size, left:left + self.size]
        if box is not None:
            box = box * torch.tensor([scale, scale, scale, scale])
            box = box - torch.tensor([left, top, left, top])
            box = torch.stack([box[0].clamp(0, self.size), box[1].clamp(0, self.size),
                               box[2].clamp(0, self.size), box[3].clamp(0, self.size)])
        return image, mask, box

    def random_geometry(self, image, mask, box):
        """Random resized crop, horizontal flip and colour jitter, applied to every target alike."""
        i, j, h, w = RandomResizedCrop.get_params(image, scale=(0.7, 1.0), ratio=(3 / 4, 4 / 3))
        image = TF.resized_crop(image, i, j, h, w, [self.size, self.size], antialias=True)
        if mask is not None:
            mask = resize_mask(mask[i:i + h, j:j + w], self.size, self.size)
        if box is not None:
            s = self.size / w
            box = torch.stack([(box[0] - j) * s, (box[1] - i) * s,
                               (box[2] - j) * s, (box[3] - i) * s]).clamp(0, self.size)
        if random.random() < 0.5:
            image = TF.hflip(image)
            if mask is not None:
                mask = TF.hflip(mask)
            if box is not None:
                box = torch.stack([self.size - box[2], box[1], self.size - box[0], box[3]])
        if self.jitter:
            image = TF.adjust_brightness(image, random.uniform(0.8, 1.2))
            image = TF.adjust_contrast(image, random.uniform(0.8, 1.2))
            image = TF.adjust_saturation(image, random.uniform(0.8, 1.2))
        return image, mask, box


def check():
    """Counts, split overlaps and the class histogram. Run before you train anything."""
    split = load_split() if Path("splits.json").exists() else make_split()
    images = {p.stem for p in (ROOT / "images").glob("*.jpg")}
    trimaps = {p.stem for p in (ROOT / "annotations" / "trimaps").glob("*.png")}
    xmls = {p.stem for p in (ROOT / "annotations" / "xmls").glob("*.xml")}
    print(f"images {len(images)}  trimaps {len(trimaps)}  boxes {len(xmls)}")
    assert images == trimaps, "every image needs a trimap"
    assert xmls <= images, "a head box without an image"
    for a in ("train", "val", "test"):
        for b in ("train", "val", "test"):
            if a < b:
                assert not set(split[a]) & set(split[b]), f"{a} and {b} overlap"
    print("splits", {k: len(v) for k, v in split.items()}, "0 overlaps")
    hist = torch.bincount(torch.tensor([labels()[n] for n in split["train"]]), minlength=37)
    print(f"train class histogram: min {int(hist.min())}, max {int(hist.max())}, "
          f"classes present {int((hist > 0).sum())}")


if __name__ == "__main__":
    check()
