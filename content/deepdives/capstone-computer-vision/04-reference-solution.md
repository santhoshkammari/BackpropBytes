# 04. Reference solution

> One working answer in `solution/`, about 1,500 lines of Python. It is not the only answer.
> Read a section after you have tried the milestone, not before.

The code lives next to this page:
[`solution/`](https://github.com/santhoshkammari/BackpropBytes/tree/main/content/deepdives/capstone-computer-vision/solution).
Every file has a docstring at the top with its exact command.

## What is where

| File | What it does | Milestone |
|---|---|---|
| `pets.py` | The dataset: one split, four targets, paired geometry | M0 |
| `models.py` | SmallCNN, U-Net, backbone factory, feature hook, Grad-CAM | M1-M3, M5-M6 |
| `metrics.py` | Every metric in the guide | all tables |
| `train_cls.py` | Breed classifier: baselines, frozen vs fine-tuned, augmentation | M1-M2 |
| `train_seg.py` | U-Net, CE vs CE + Dice, two resolutions | M3 |
| `train_det.py` | Head detector, COCO mAP, whole-image baseline | M4 |
| `embed.py` | Embeddings for the index, R@k and mAP | M5 |
| `explain.py` | Grad-CAM, occlusion, deletion, sanity check, corruptions | M6 |
| `export.py` | ONNX + INT8 + latency | M7 |
| `serve.py` | CLI and FastAPI over the same `predict()` | M7 |

<figure class="dg">
<svg viewBox="0 0 480 176" role="img" aria-label="A four-row grid: model, output, metric and artifact, for each of classification, segmentation and detection. Classification uses SmallCNN to ViT-B and reports top-1 and macro-F1. Segmentation uses U-Net and reports mIoU and Dice. Detection uses Faster R-CNN and reports AP50 and AP.">
<text class="h" x="149" y="14" text-anchor="middle">classification</text>
<text class="h" x="277" y="14" text-anchor="middle">segmentation</text>
<text class="h" x="405" y="14" text-anchor="middle">detection</text>
<text class="s m" x="8" y="41">model</text>
<rect class="bx" x="88" y="22" width="122" height="30" rx="5"/><text class="s" x="149" y="41" text-anchor="middle">SmallCNN to ViT-B</text>
<rect class="bx" x="216" y="22" width="122" height="30" rx="5"/><text class="s" x="277" y="41" text-anchor="middle">U-Net</text>
<rect class="bx" x="344" y="22" width="122" height="30" rx="5"/><text class="s" x="405" y="41" text-anchor="middle">Faster R-CNN</text>
<text class="s m" x="8" y="79">output</text>
<rect class="bx" x="88" y="60" width="122" height="30" rx="5"/><text class="s" x="149" y="79" text-anchor="middle">37 logits</text>
<rect class="bx" x="216" y="60" width="122" height="30" rx="5"/><text class="s" x="277" y="79" text-anchor="middle">3 x H x W mask</text>
<rect class="bx" x="344" y="60" width="122" height="30" rx="5"/><text class="s" x="405" y="79" text-anchor="middle">boxes + scores</text>
<text class="s m" x="8" y="117">metric</text>
<rect class="bxa" x="88" y="98" width="122" height="30" rx="5"/><text class="s" x="149" y="117" text-anchor="middle">top-1, macro-F1</text>
<rect class="bxa" x="216" y="98" width="122" height="30" rx="5"/><text class="s" x="277" y="117" text-anchor="middle">mIoU, Dice</text>
<rect class="bxa" x="344" y="98" width="122" height="30" rx="5"/><text class="s" x="405" y="117" text-anchor="middle">AP50, AP</text>
<text class="s m" x="8" y="155">artifact</text>
<rect class="bx" x="88" y="136" width="122" height="30" rx="5"/><text class="s" x="149" y="155" text-anchor="middle">confusion matrix</text>
<rect class="bx" x="216" y="136" width="122" height="30" rx="5"/><text class="s" x="277" y="155" text-anchor="middle">mask grid</text>
<rect class="bx" x="344" y="136" width="122" height="30" rx="5"/><text class="s" x="405" y="155" text-anchor="middle">PR curve</text>
</svg>
<figcaption>Three supervised tasks, one metric module, one artifact per run. The metric row is what the rubric scores.</figcaption>
</figure>

## The four pieces worth reading first

### 1. One dataset, four targets (`pets.py`)

The dataset is asked for the targets a script needs, and never more:

```python
ds = Pets("val", size=224, targets=("breed", "mask", "box"))
item = ds[0]          # {"image": (3,224,224), "breed": (), "mask": (224,224), "box": (4,)}
```

The one method that matters is `geometry`. Image, mask and box go through the **same** random crop and flip:

```python
i, j, h, w = RandomResizedCrop.get_params(image, scale=(0.7, 1.0), ratio=(3 / 4, 4 / 3))
image = TF.resized_crop(image, i, j, h, w, [self.size, self.size], antialias=True)
mask = resize_mask(mask[i:i + h, j:j + w], self.size, self.size)   # nearest, always
box = torch.stack([(box[0] - j) * s, (box[1] - i) * s, ...]).clamp(0, self.size)
```

If the crop moves the image but not the mask, you are training on noise and the loss will plateau at a
plausible-looking number. That is the most expensive bug in this project.

The box convention is converted once, in `read_box`:

```python
def read_box(xml):
    """PASCAL VOC (1-based, inclusive) -> (x1, y1, x2, y2), 0-based half-open."""
    x1, y1, x2, y2 = (float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
    return torch.tensor([x1 - 1, y1 - 1, x2, y2])
```

### 2. The split that cannot leak (`pets.py`)

`make_split` stratifies by breed, asserts no overlap, and writes one file that every script reads:

```python
split = {"train": sorted(train), "val": sorted(val), "test": test}
assert not set(train) & set(val) and not set(train + val) & set(test)
Path(path).write_text(json.dumps(split, indent=0))
```

Because `test` comes from `test.txt` and the other two from `trainval.txt`, the assert is cheap and
catches the classic mistake of building the val set from all images. Keep it in the code.

### 3. Grad-CAM for both a CNN and a ViT (`models.py`)

A CNN's last stage is already a 4D map. A ViT block outputs tokens, so the CLS token is dropped and the
rest are folded back into a square grid:

```python
@staticmethod
def _grid(a):
    if a.dim() == 4:
        return a
    a = a[:, 1:]                       # drop the CLS token
    side = int(round(a.shape[1] ** 0.5))
    return a.transpose(1, 2).reshape(a.shape[0], a.shape[2], side, side)
```

Then the usual recipe: channel weights = mean gradient, map = ReLU(sum(weight * activation)),
upsample to the input size. On a 224 px input the ViT map is 14x14 upsampled - blockier than a CNN map,
which is itself worth a sentence in the report.

### 4. Metrics you can check (`metrics.py`)

Every metric is a pure function on tensors: `confusion`, `per_class_iou`, `dice`, `box_iou`, `nms`,
`voc_ap`, `average_precision`, `detection_map`, `recall_at_k`, `retrieval_map`.

The honest test: match `detection_map` against `pycocotools` on a tiny fixture (5 predicted boxes, 3 ground
truth). If they disagree by more than a point or two, one of the two is being fed the wrong box
convention - usually `[x, y, w, h]` where `[x1, y1, x2, y2]` was expected. `pycocotools` is the reference
in the report; the readable version exists so you can debug it.

## Run it

```bash
uv pip install -r requirements.txt
python -c "from pets import make_split; make_split()"          # commit splits.json

python train_cls.py --model small --epochs 30 --size 128
python train_cls.py --model resnet18 --freeze --epochs 5
python train_cls.py --model resnet18 --epochs 15 --aug a3
python train_seg.py --size 128 --loss ce_dice
python train_det.py --epochs 8
python embed.py --backbone resnet18 --weights runs/resnet18-a1-ft-s0/best.pt
python explain.py --weights runs/convnext_tiny-a1-ft-s0/best.pt --model convnext_tiny
python export.py --weights runs/resnet18-a1-ft-s0/best.pt --model resnet18
python serve.py predict data/oxford-iiit-pet/images/Abyssinian_1.jpg
```

Every run writes `runs/<tag>/metrics.json` and a checkpoint. The tag is
`<model>-<aug>-<frozen|ft>-s<seed>` for the classifier, so two runs never overwrite each other.

## What a correct run looks like

These are sanity ranges for the 550-image validation split, not targets to copy:

| Run | Metric | Expected |
|---|---|---|
| Majority breed | top-1 | about 0.03 |
| 16x16 gray + logistic | top-1 | 0.10 - 0.15 |
| SmallCNN, 128 px | top-1 / macro-F1 | 0.25 - 0.35 / 0.2 - 0.3 |
| ResNet-18 linear probe | top-1 | 0.70 - 0.80 |
| ResNet-18 fine-tuned | top-1 | 0.85 - 0.92 |
| ConvNeXt-T fine-tuned | top-1 | 0.90 - 0.95 |
| U-Net, 3-class | mIoU | 0.70 - 0.80 (boundary 0.3 - 0.5) |
| Head detector | AP50 | 0.80 - 0.95 |
| DINOv2 ViT-S/14 | R@1 | 0.55 - 0.70 |

If your number is far outside the range, check the split and the mask/box convention before you
check the model. You can also compare with published numbers on the official split, but remember yours
is a different subset - you cannot copy their number into your table.

## What this solution does not do

- No MixUp / CutMix (recipe A3 is colour jitter only). Add it in the training loop and rerun the ablation.
- One seed per run. The ablation needs three; `--seed` exists, run it twelve times.
- `serve.py` reads paths, not uploads. Add `UploadFile` if you want bytes over HTTP.
- The detector baseline is the whole image only. A 60% center box is a second, stronger baseline.
- No tracking, depth or SAM. Those are stretch goals in page 02.

Each of those is a small, self-contained extension. Doing one of them well is worth more than
half-finishing all five.

## Done check for this page

- You have run at least one command from each of M1, M2 and M7 and have the `metrics.json` to show it.
- Your numbers are in the ranges above, or you can say why they are not.
- You can explain the difference between your result and a paper's number on the official split.
