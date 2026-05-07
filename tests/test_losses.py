"""Tests for the multi-task losses, especially Sample-Centric joint loss."""
from __future__ import annotations

import torch

from cable_system.models.losses import (
    focal_loss,
    dice_loss,
    sample_centric_loss,
)


def test_focal_loss_zero_when_perfect():
    # extreme positive logit on the right class -> ~0 loss
    logits = torch.zeros(4, 5)
    logits[torch.arange(4), torch.tensor([0, 1, 2, 3])] = 30.0
    target = torch.tensor([0, 1, 2, 3])
    loss = focal_loss(logits, target)
    assert loss.item() < 1e-6


def test_dice_loss_zero_when_perfect():
    pred = torch.full((2, 1, 8, 8), 30.0)
    target = torch.ones(2, 1, 8, 8)
    loss = dice_loss(pred, target)
    assert loss.item() < 1e-3


def test_sample_centric_seg_gradient_zero_for_all_negative_batch():
    """Critical: when no sample has a defect, the segmentation gradient must
    be zero so the network is not pulled toward predicting all-zero masks.
    """
    torch.manual_seed(0)
    cls_logits = torch.randn(4, 5, requires_grad=True)
    cls_target = torch.zeros(4, dtype=torch.long)  # all 'normal' class 0
    seg_logits = torch.randn(4, 1, 16, 16, requires_grad=True)
    seg_target = torch.zeros(4, 1, 16, 16)
    has_defect = torch.zeros(4)
    loss, parts = sample_centric_loss(
        cls_logits, cls_target, seg_logits, seg_target, has_defect
    )
    loss.backward()
    assert seg_logits.grad is not None
    # seg gradient must be exactly zero -- the multiplier was zero
    assert seg_logits.grad.abs().sum().item() == 0.0
    assert parts["n_defect"] == 0
    # cls gradient must be non-zero (we still trained the classifier)
    assert cls_logits.grad.abs().sum().item() > 0.0


def test_sample_centric_seg_gradient_nonzero_for_mixed_batch():
    torch.manual_seed(0)
    cls_logits = torch.randn(4, 5, requires_grad=True)
    cls_target = torch.tensor([0, 1, 2, 0])
    seg_logits = torch.randn(4, 1, 16, 16, requires_grad=True)
    seg_target = torch.zeros(4, 1, 16, 16)
    seg_target[1, :, 4:8, 4:8] = 1.0
    seg_target[2, :, 2:6, 10:14] = 1.0
    has_defect = torch.tensor([0, 1, 1, 0]).float()
    loss, parts = sample_centric_loss(
        cls_logits, cls_target, seg_logits, seg_target, has_defect
    )
    loss.backward()
    assert parts["n_defect"] == 2
    # only samples 1 and 2 should drive seg gradient
    g = seg_logits.grad
    assert g[0].abs().sum().item() == 0.0
    assert g[3].abs().sum().item() == 0.0
    assert g[1].abs().sum().item() > 0.0
    assert g[2].abs().sum().item() > 0.0


def test_total_loss_equals_alpha_cls_plus_beta_seg_for_full_defect_batch():
    """When all samples have defects, SC-loss should be alpha*cls + beta*seg."""
    torch.manual_seed(1)
    cls_logits = torch.randn(3, 5)
    cls_target = torch.tensor([1, 2, 3])
    seg_logits = torch.randn(3, 1, 8, 8)
    seg_target = (torch.rand(3, 1, 8, 8) > 0.5).float()
    has_defect = torch.ones(3)
    total, parts = sample_centric_loss(
        cls_logits, cls_target, seg_logits, seg_target, has_defect, alpha=2.0, beta=3.0
    )
    expected = 2.0 * parts["cls"] + 3.0 * parts["seg"]
    assert torch.allclose(total, expected, atol=1e-5)
