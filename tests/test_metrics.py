"""Tests for evaluation metrics."""
from __future__ import annotations

import numpy as np

from cable_system.analysis.metrics import (
    cer,
    detection_recall_small,
    diameter_mae,
    iou,
)


def test_diameter_mae_handles_zero_error():
    a = np.array([25_000.0, 25_010.0, 24_990.0])
    m = diameter_mae(a, a.copy())
    assert m.mae_um == 0.0
    assert m.rmse_um == 0.0
    assert m.p95_um == 0.0


def test_diameter_mae_basic():
    pred = np.array([100.0, 110.0, 90.0])
    gt = np.array([105.0, 100.0, 100.0])
    m = diameter_mae(pred, gt)
    assert m.mae_um == 25.0 / 3 * 3 / 3  # tiny, just check formulas
    assert abs(m.mae_um - (5 + 10 + 10) / 3) < 1e-9


def test_iou_disjoint_zero():
    assert iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0


def test_iou_identical_one():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0


def test_iou_partial_overlap():
    val = iou((0, 0, 10, 10), (5, 5, 15, 15))
    assert 0 < val < 1
    # intersection = 25, union = 100 + 100 - 25 = 175 -> 25/175
    assert abs(val - 25 / 175) < 1e-6


def test_recall_small_full_match():
    preds = [(0, 0, 10, 10), (50, 50, 60, 60)]
    gts = [(0, 0, 10, 10, 50.0), (50, 50, 60, 60, 80.0)]
    assert detection_recall_small(preds, gts) == 1.0


def test_recall_small_excludes_large():
    preds: list[tuple[int, int, int, int]] = []
    gts = [(0, 0, 100, 100, 2500.0)]   # too large -> excluded
    # No small GT means recall is defined as 1.0 by the helper
    assert detection_recall_small(preds, gts) == 1.0


def test_cer_zero_when_perfect():
    assert cer("HELLO", "HELLO") == 0.0


def test_cer_one_when_empty_pred():
    assert cer("", "HELLO") == 1.0


def test_cer_substitution():
    # 1 substitution / 5 chars
    assert abs(cer("HXLLO", "HELLO") - 0.2) < 1e-9
