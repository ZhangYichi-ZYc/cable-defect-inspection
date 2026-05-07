"""Evaluation metrics: MAE for diameter, mAP/mIoU/Recall for defects, accuracy for OCR."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class DiameterMetric:
    mae_um: float
    rmse_um: float
    p95_um: float
    n: int


def diameter_mae(pred_um: np.ndarray, gt_um: np.ndarray) -> DiameterMetric:
    err = np.abs(pred_um - gt_um)
    return DiameterMetric(
        mae_um=float(err.mean()),
        rmse_um=float(np.sqrt(((pred_um - gt_um) ** 2).mean())),
        p95_um=float(np.percentile(err, 95)),
        n=int(len(err)),
    )


def iou(box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]) -> float:
    ax0, ay0, ax1, ay1 = box_a
    bx0, by0, bx1, by1 = box_b
    inter_x0, inter_y0 = max(ax0, bx0), max(ay0, by0)
    inter_x1, inter_y1 = min(ax1, bx1), min(ay1, by1)
    iw = max(0, inter_x1 - inter_x0)
    ih = max(0, inter_y1 - inter_y0)
    inter = iw * ih
    ua = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return inter / max(ua, 1)


def detection_recall_small(
    preds: list[tuple[int, int, int, int]],
    gts: list[tuple[int, int, int, int, float]],   # (x0,y0,x1,y1,size_um)
    size_max_um: float = 100.0,
    iou_thresh: float = 0.3,
) -> float:
    """Recall on ground-truth defects whose physical size is <= size_max_um."""
    small = [g for g in gts if g[4] <= size_max_um]
    if not small:
        return 1.0
    matched = 0
    for g in small:
        gb = g[:4]
        for p in preds:
            if iou(p, gb) >= iou_thresh:
                matched += 1
                break
    return matched / len(small)


def cer(pred: str, gt: str) -> float:
    """Character error rate (Levenshtein / len(gt))."""
    if not gt:
        return 0.0 if not pred else 1.0
    n, m = len(pred), len(gt)
    dp = np.arange(m + 1, dtype=np.int32)
    for i, c1 in enumerate(pred, start=1):
        prev = dp[0]
        dp[0] = i
        for j, c2 in enumerate(gt, start=1):
            tmp = dp[j]
            dp[j] = min(
                dp[j] + 1,        # delete
                dp[j - 1] + 1,    # insert
                prev + (0 if c1 == c2 else 1),
            )
            prev = tmp
    return dp[m] / m
