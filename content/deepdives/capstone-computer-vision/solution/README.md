# Reference solution: Pet Photo Organizer (Part 07 capstone)

One working answer, not the only one. Read a milestone in `02-milestones.md`, try it, then
come here. Every script is a plain `argparse` program with a docstring at the top.

## Layout

| File | What it does | Milestone |
|---|---|---|
| `pets.py` | Oxford-IIIT Pet dataset: one split, four targets, paired geometry for image, mask and box | M0 |
| `models.py` | SmallCNN, U-Net, torchvision classifier factory, feature hook, Grad-CAM | M1-M3, M5-M6 |
| `metrics.py` | confusion, macro-F1, mIoU, Dice, box IoU, NMS, VOC AP, detection mAP, R@k, retrieval mAP | every table |
| `train_cls.py` | breed classifier, baselines, frozen vs fine-tuned, augmentation recipes | M1-M2 |
| `train_seg.py` | U-Net on the trimap, CE vs CE + Dice, 128 vs 256 | M3 |
| `train_det.py` | Faster R-CNN head detector, COCO mAP, whole-image baseline | M4 |
| `embed.py` | embeddings for the photo index, R@k and mAP, trivial baseline | M5 |
| `explain.py` | Grad-CAM, occlusion, deletion test, weight-randomisation check, corruptions | M6 |
| `export.py` | ONNX export + check, INT8 quantization, p50/p95 latency | M7 |
| `serve.py` | CLI and FastAPI app over the same `predict()` | M7 |

## Data

```bash
mkdir -p data && cd data
wget https://thor.robots.ox.ac.uk/~vgg/data/pets/images.tar.gz
wget https://thor.robots.ox.ac.uk/~vgg/data/pets/annotations.tar.gz
tar xf images.tar.gz && tar xf annotations.tar.gz && cd ..
# expected: data/oxford-iiit-pet/{images,annotations/{trimaps,xmls,trainval.txt,test.txt}}
```

The exact URLs move; if they 404, get the two archives from
<https://www.robots.ox.ac.uk/~vgg/data/pets/>. Or let torchvision download it:
`torchvision.datasets.OxfordIIITPet("data", download=True)` puts it in the same layout.

## Run

```bash
uv pip install -r requirements.txt
python -c "from pets import make_split; make_split()"    # writes splits.json, commit it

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

Every run writes `runs/<tag>/metrics.json` and a checkpoint. Tags are
`<model>-<aug>-<frozen|ft>-s<seed>` for the classifier and `<task>-<setting>` elsewhere.
Nothing is written into the repo except `splits.json` and the report figures.

## Expected numbers

These are the ranges a correct run lands in on the Oxford-IIIT Pet split (37 classes, 550 val
images). They are for checking that your pipeline is sane, not for copying.

| Run | Metric | Expected |
|---|---|---|
| Majority breed | top-1 | about 0.03 (one class is 1/37, several are 2x that) |
| 16x16 gray + logistic | top-1 | 0.10 - 0.15 |
| SmallCNN, 128 px, 30 ep | top-1 / macro-F1 | 0.25 - 0.35 / 0.2 - 0.3 |
| ResNet-18 linear probe | top-1 | 0.70 - 0.80 |
| ResNet-18 fine-tuned | top-1 | 0.85 - 0.92 |
| ConvNeXt-T fine-tuned | top-1 | 0.90 - 0.95 |
| ViT-B/16 fine-tuned | top-1 | 0.92 - 0.96 |
| U-Net, 3-class mIoU | mIoU | 0.70 - 0.80 (boundary often 0.3 - 0.5) |
| Faster R-CNN head, AP50 | AP50 | 0.85 - 0.95 (whole-image box: about 0.0 - 0.05, the head is far under half the image) |
| DINOv2 ViT-S/14, R@1 | R@1 | 0.55 - 0.70 |
| 16x16 gray, R@1 | R@1 | 0.05 - 0.10 |

The exact numbers depend on the split seed, the epochs and the machine. Report what you got.

## Two conventions that bite

- **Boxes:** PASCAL VOC XML is 1-based and inclusive; torchvision and COCO are 0-based
  half-open. `read_box` does the conversion (`xmin - 1, ymin - 1, xmax, ymax`).
- **Masks:** image resize uses bilinear, mask resize uses nearest. `Pets.geometry` pairs them,
  so a crop or flip always hits image, mask and box together.

## Optional installs

`metrics.py` works with numpy and torch alone. These unlock the rest:

| Package | Needed for | Without it |
|---|---|---|
| `pycocotools` | reference detection mAP | `metrics.detection_map` is used, and the report says so |
| `onnx`, `onnxruntime` | export, INT8, ONNX latency | `export.py` still times PyTorch and prints the install line |
| `fastapi`, `uvicorn` | the HTTP API | the CLI still works |
| `tqdm`, `matplotlib` | progress bars, figures | remove the import lines |

## What this solution leaves to you

- The augmentation ablation needs 3 seeds per recipe: `train_cls.py` takes `--seed`, run it 12 times.
- MixUp / CutMix is not implemented (recipe A3 is colour jitter only). Add it in the loop and rerun.
- The detector uses the whole-image box as its only baseline; add a "center crop, 60%" box if you want a second.
- `serve.py` reads image paths, not uploads. Add `UploadFile` if you want bytes over HTTP.
