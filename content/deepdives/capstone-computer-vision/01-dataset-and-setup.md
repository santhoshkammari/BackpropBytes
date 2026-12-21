# 01. Dataset and setup

> Read this before you train anything. Half of the bad CV results I have seen were a data bug, not a model bug.

## What is in the download

```text
oxford-iiit-pet/
  images/                 7,349 jpg, named <Breed>_<n>.jpg
  annotations/
    trimaps/              7,349 png, one per image, same stem
    xmls/                 head bounding box, PASCAL VOC XML (trainval images)
    list.txt              every image: name, class id, species, breed id
    trainval.txt          3,680 images, the official development split
    test.txt              3,669 images, the official test split
    README
```

<figure class="dg">
<svg viewBox="0 0 480 300" role="img" aria-label="7,349 images split into 3,680 trainval and 3,669 test. Trainval is split again into 3,130 train and 550 validation for model choices. Test is read once at the end. Detection boxes exist only inside trainval.">
<defs><marker id="cap01a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="aha" d="M0,0L10,5L0,10z"/></marker></defs>
<rect class="bxa" x="150" y="12" width="180" height="34" rx="6"/>
<text class="s" x="240" y="34" text-anchor="middle">7,349 images, 37 breeds</text>
<path class="la" d="M240,46 V64 H120 V82" marker-end="url(#cap01a)"/>
<path class="la" d="M240,46 V64 H360 V82" marker-end="url(#cap01a)"/>
<rect class="bxo" x="30" y="84" width="180" height="36" rx="5"/>
<text class="s" x="120" y="106" text-anchor="middle">trainval 3,680</text>
<rect class="bxw" x="275" y="84" width="170" height="36" rx="5"/>
<text class="s" x="360" y="106" text-anchor="middle">test 3,669 (one look)</text>
<path class="la" d="M120,120 V138 H70 V156" marker-end="url(#cap01a)"/>
<path class="la" d="M120,120 V138 H170 V156" marker-end="url(#cap01a)"/>
<rect class="bx" x="14" y="158" width="112" height="36" rx="5"/>
<text class="s" x="70" y="180" text-anchor="middle">train 3,130</text>
<rect class="bx" x="130" y="158" width="112" height="36" rx="5"/>
<text class="s" x="186" y="180" text-anchor="middle">val 550</text>
<rect class="bx" x="20" y="222" width="440" height="56" rx="6"/>
<text class="s" x="240" y="243" text-anchor="middle">every model choice: backbone, epochs, learning rate, threshold, augmentation</text>
<text class="s m" x="240" y="263" text-anchor="middle">chosen on val · reported once on test</text>
<path class="gr dash" d="M186,194 V220" marker-end="url(#cap01a)"/>
<text class="s wa" x="32" y="140">only trainval has the head-box XMLs</text>
</svg>
<figcaption>Carve the validation split out of trainval, stratified by breed. Test stays untouched until the last table.</figcaption>
</figure>

## Facts to write down before you start

| Fact | Value | Where it comes from |
|---|---|---|
| Images | 7,349 | dataset page |
| Breeds | 37 (12 cat, 25 dog) | dataset page |
| Official trainval / test | 3,680 / 3,669 | `trainval.txt`, `test.txt` |
| Trimap classes | 1 pet, 2 background, 3 boundary | annotations README |
| Head box | PASCAL VOC XML, one object per image | `annotations/xmls/` |
| Box availability | trainval images only | XML folder contents |
| Download | about 800 MB | dataset page |

If your count disagrees with this table, stop and fix it. Do not train on a dataset you have not counted.

## Splitting without fooling yourself

The official split gives you `trainval` and `test`. You still need a validation set, because every decision
in this project (which backbone, how much augmentation, which threshold) has to be made without looking at test.

- Hold out **15% of trainval** as validation, stratified by breed, seed 0. That gives about 3,130 train and 550 val.
- Use the same split for classification, segmentation and detection, so the tables are comparable.
- Detection is trained on the train part of trainval and scored on the val part, because the head boxes do not exist for test.
- Write the split to `splits.json` once and commit it. Every script loads that file.

```python
# pets.py - one split, shared by every experiment
import json, random
from collections import defaultdict
from pathlib import Path

rows = [l.split() for l in Path("annotations/trainval.txt").read_text().splitlines() if l.strip()]
by_breed = defaultdict(list)
for name, cls, species, breed in rows:
    by_breed[int(cls)].append(name)
train, val = [], []
rng = random.Random(0)
for cls, names in sorted(by_breed.items()):
    rng.shuffle(names)
    cut = max(1, round(len(names) * 0.15))
    val += names[:cut]
    train += names[cut:]
json.dump({"train": sorted(train), "val": sorted(val)}, open("splits.json", "w"), indent=0)
test = [l.split()[0] for l in Path("annotations/test.txt").read_text().splitlines() if l.strip()]
json.dump(test, open("test.json", "w"), indent=0)
assert not set(train) & set(val) and not set(train + val) & set(test)
```

Stratifying matters here: 15% of 7,349 is 550 images, but a random split can leave a rare breed with one or zero validation images, and then macro-F1 jumps around for reasons that have nothing to do with the model.

## The three labels, decoded

**Breed.** `trainval.txt` has four fields per line: image name, class id (1-37), species (1 cat, 2 dog),
breed id. Torchvision's loader returns the class id minus one, so classes are `0..36`. Keep a `classes.json`
mapping index to breed name, in sorted order, and never reorder it.

**Trimap.** The PNG is a single channel with values `{1, 2, 3}`. Two common encodings:

- three-class: `0 = pet (1)`, `1 = background (2)`, `2 = boundary (3)`.
- binary: `pet = {1, 3}` versus `background = {2}`. Report which one you used; the numbers are not comparable across the two.

The boundary class is thin (often 5-10% of the pixels), so a model can score 0.95 pixel accuracy and still
miss it completely. Always print per-class IoU, not just the mean.

**Head box.** The XML is PASCAL VOC:

```xml
<object>
  <name>cat</name>
  <bndbox><xmin>333</xmin><ymin>72</ymin><xmax>425</xmax><ymax>158</ymax></bndbox>
</object>
```

PASCAL VOC coordinates are 1-based and inclusive. Convert to the 0-based, half-open convention that
torchvision and COCO use:

```python
x1, y1, x2, y2 = xmin - 1, ymin - 1, xmax, ymax   # (x1, y1) inclusive top-left, (x2, y2) exclusive
```

Getting this wrong shifts every box by one pixel and quietly lowers your best achievable IoU. It is a small
bug that looks like a model problem.

## Metrics, defined before you need them

| Metric | Definition | Watch out for |
|---|---|---|
| Top-1 accuracy | fraction of images whose top class is right | hides class imbalance |
| Macro-F1 | mean of per-class F1 | the honest headline for 37 classes |
| IoU (mask) | TP / (TP + FP + FN) per class | average only over classes present |
| mIoU | mean of per-class IoU | boundary class dominates the story |
| Dice | 2TP / (2TP + FP + FN) = 2·IoU / (1 + IoU) | monotone with IoU, but not linearly |
| Box IoU | area of intersection / area of union | one-pixel convention matters |
| AP | area under the precision-recall curve after IoU matching | COCO interpolates at 101 recall points |
| mAP@0.5 | AP at IoU 0.5, averaged over classes | the lenient number |
| AP@[.5:.95] | mean AP over IoU 0.50, 0.55, ..., 0.95 | the strict number, the one to report |
| Recall@k | fraction of queries with a relevant item in the top k | say what "relevant" means |
| mAP (retrieval) | mean average precision over queries | more honest than Recall@k alone |

For detection, report both `AP50` and `AP` (COCO's `AP@[.5:.95]`). The gap between them tells you whether
the model finds the object or merely localizes it loosely. `pycocotools` is the reference implementation;
do not hand-roll mAP unless you also test your version against it on a tiny fixture.

## Preflight checks

Run these once and paste the output into your report:

```python
import hashlib
from collections import Counter
from pathlib import Path
from PIL import Image
import numpy as np

imgs = sorted(Path("images").glob("*.jpg"))
tri = sorted(Path("annotations/trimaps").glob("*.png"))
xml = sorted(Path("annotations/xmls").glob("*.xml"))
print(len(imgs), len(tri), len(xml))                     # expect 7349 7349 3680
print(set().union(*(set(np.unique(np.array(Image.open(p)))) for p in tri[:20])))  # {1, 2, 3}
hashes = Counter(hashlib.md5(p.read_bytes()).hexdigest() for p in imgs)
print("duplicate files:", sum(v - 1 for v in hashes.values() if v > 1))
for p in imgs[:5]:
    print(p.name, Image.open(p).size, Image.open(p).mode)  # RGB, variable size
```

Then check your boxes:

```python
import xml.etree.ElementTree as ET
for p in xml[:200]:
    r = ET.parse(p).getroot()
    w, h = int(r.findtext("size/width")), int(r.findtext("size/height"))
    b = r.find("object/bndbox")
    x1, y1, x2, y2 = (int(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
    assert 0 < x1 < x2 <= w and 0 < y1 < y2 <= h, p
```

Every assertion failure is a real bug in your loader, not noise.

## Environment

```bash
# CPU-only laptop is enough for the small models; a 6-8 GB GPU makes M2-M4 comfortable
uv pip install torch torchvision numpy pillow matplotlib
uv pip install pycocotools onnx onnxruntime          # M4 and M7
uv pip install fastapi uvicorn                        # only for the API in M7
```

Pin the versions in `requirements.txt`. Torchvision changes its dataset and model APIs between releases;
when a call does not match the tutorial, read the installed docstring, not a blog post.

## The five leaks that cost people a grade

1. **Test in training.** Usually through a "quick final fine-tune on all data". Never do it. Write the split check as an assert in the training script.
2. **Resizing masks with bilinear interpolation.** Images use bilinear; masks and boxes use nearest. Mixing them invents boundary classes.
3. **Normalising with statistics computed on test.** Compute mean and std on train only, or use the pretrained model's documented values.
4. **Choosing a threshold on test.** Sweep on validation, freeze it, then apply it once.
5. **Random augmentation applied to validation.** Validation gets resize + center crop only. A model that "improves" with TTA on val but not test was tuned by noise.

## Done check for this page

- `python pets.py` prints 7,349 images, 7,349 trimaps, 3,680 boxes, the 37-class histogram and `0 overlaps`.
- `splits.json` exists and is committed.
- `report.md` has the dataset table and the three label examples (one image with its breed, trimap and box drawn).
