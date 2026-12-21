"""Every metric this project reports, in one place, so the tables stay comparable.

All functions are small and pure: give them tensors or numpy arrays, get numbers back.
Test them on a fixture before you trust your mAP (page 04 shows how).
"""
import numpy as np
import torch


# ---------------------------------------------------------------- classification
def confusion(pred, target, num_classes):
    """Rows = truth, columns = prediction."""
    idx = target.flatten() * num_classes + pred.flatten()
    return torch.bincount(idx, minlength=num_classes ** 2).reshape(num_classes, num_classes)


def macro_f1(cm):
    """Mean per-class F1 from a confusion matrix. The honest headline for 37 imbalanced classes."""
    tp = cm.diag().double()
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    f1 = 2 * tp / (2 * tp + fp + fn).clamp(min=1)
    present = (cm.sum(1) > 0)
    return float(f1[present].mean())


# ---------------------------------------------------------------- segmentation
def per_class_iou(cm):
    """IoU per class from a confusion matrix. A class with no truth and no prediction is nan."""
    cm = cm.double()
    tp = cm.diag()
    union = cm.sum(0) + cm.sum(1) - tp
    iou = tp / union.clamp(min=1)
    iou[union == 0] = float("nan")
    return iou.numpy()


def miou(cm):
    """Mean IoU over classes that actually appear."""
    iou = per_class_iou(cm)
    return float(np.nanmean(iou)), iou


def dice(pred, target, eps=1e-6):
    """Dice for one binary mask. Dice = 2·IoU / (1 + IoU)."""
    pred, target = pred.bool(), target.bool()
    inter = (pred & target).sum().item()
    return float(2 * inter / (pred.sum().item() + target.sum().item() + eps))


# ---------------------------------------------------------------- boxes
def box_iou(a, b):
    """a: (N, 4), b: (M, 4), xyxy. Returns (N, M)."""
    lt = torch.max(a[:, None, :2], b[None, :, :2])
    rb = torch.min(a[:, None, 2:], b[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None] - inter).clamp(min=1e-9)


def nms(boxes, scores, iou_thr=0.5):
    """Greedy non-maximum suppression. Returns kept indices, highest score first."""
    order = scores.argsort(descending=True)
    keep = []
    while order.numel():
        i = order[0]
        keep.append(int(i))
        if order.numel() == 1:
            break
        iou = box_iou(boxes[i][None], boxes[order[1:]])[0]
        order = order[1:][iou <= iou_thr]
    return keep


def voc_ap(recall, precision):
    """Area under the PR curve, VOC 2010+ style (exact), not the old 11-point version."""
    mrec = np.concatenate([[0], recall, [1]])
    mpre = np.concatenate([[0], precision, [0]])
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return float(((mrec[i + 1] - mrec[i]) * mpre[i + 1]).sum())


def average_precision(pred_boxes, pred_scores, gt_boxes, iou_thr=0.5):
    """AP for one class over a whole set.

    pred_boxes: (N, 4) xyxy, pred_scores: (N,), gt_boxes: (M, 4) xyxy.
    Each ground-truth box can be matched once, by the highest-scoring prediction.
    """
    if gt_boxes.numel() == 0:
        return 0.0
    if pred_boxes.numel() == 0:
        return 0.0
    order = pred_scores.argsort(descending=True)
    pred_boxes = pred_boxes[order]
    unmatched = gt_boxes.clone()
    tp, fp = [], []
    for box in pred_boxes:
        if unmatched.numel() == 0:
            tp.append(0), fp.append(1)
            continue
        iou = box_iou(box[None], unmatched)[0]
        best = int(iou.argmax())
        if iou[best] >= iou_thr:
            tp.append(1), fp.append(0)
            unmatched = torch.cat([unmatched[:best], unmatched[best + 1:]])
        else:
            tp.append(0), fp.append(1)
    tp, fp = np.cumsum(tp), np.cumsum(fp)
    return voc_ap(tp / len(gt_boxes), tp / np.maximum(tp + fp, 1e-9))


def detection_map(preds, gts, iou_thresholds=np.arange(0.5, 0.96, 0.05)):
    """COCO-style AP: mean over IoU thresholds of mean AP over classes.

    preds: list of {image, boxes (N,4), scores (N,), labels (N,)}
    gts:   list of {image, boxes (M,4), labels (M,)}
    This is the readable version. pycocotools is the reference; numbers should agree within
    a point or two (COCO uses 101 interpolation points and area ranges this function ignores).
    """
    images = sorted({g["image"] for g in gts})
    classes = sorted({int(l) for g in gts for l in g["labels"].tolist()})
    per_thr = []
    for thr in iou_thresholds:
        aps = []
        for cls in classes:
            pb, ps, gb = [], [], []
            for img in images:
                gt = next(g for g in gts if g["image"] == img)
                gb.append(gt["boxes"][gt["labels"] == cls])
                for p in preds:
                    if p["image"] != img:
                        continue
                    keep = p["labels"] == cls
                    if keep.any():
                        pb.append(p["boxes"][keep])
                        ps.append(p["scores"][keep])
            boxes = torch.cat(pb) if pb else torch.zeros(0, 4)
            scores = torch.cat(ps) if ps else torch.zeros(0)
            truth = torch.cat(gb) if gb else torch.zeros(0, 4)
            aps.append(average_precision(boxes, scores, truth, thr))
        per_thr.append(float(np.mean(aps)) if aps else 0.0)
    return float(np.mean(per_thr)), per_thr


# ---------------------------------------------------------------- retrieval
def _rank(qx, qy, gx, gy, exclude_self=True):
    """Similarity matrix and relevance, with the query itself removed when it is in the gallery."""
    sim = qx @ gx.T
    if exclude_self and sim.shape[0] == sim.shape[1]:
        sim.diagonal().fill_(-1.0)  # query is in the gallery: drop it from its own ranking
    order = sim.argsort(dim=1, descending=True)
    return (gy[order] == qy[:, None]).float()


def recall_at_k(qx, qy, gx, gy, k=(1, 5, 10)):
    """Fraction of queries with a same-label item in the top k.

    qx/gx are L2-normalised embeddings, qy/gy integer labels. Pass the same set as query and
    gallery to drop each query from its own ranking; with a subset query, remove it from the
    gallery yourself first, or it will match itself.
    """
    hits = _rank(qx, qy, gx, gy)
    return {f"R@{n}": float(hits[:, :n].any(1).float().mean()) for n in k}


def retrieval_map(qx, qy, gx, gy):
    """Mean average precision over queries, relevance = same label."""
    hits = _rank(qx, qy, gx, gy)
    ranks = torch.arange(1, hits.shape[1] + 1)
    precision = hits.cumsum(1) / ranks
    ap = (precision * hits).sum(1) / hits.sum(1).clamp(min=1)
    return float(ap.mean())
