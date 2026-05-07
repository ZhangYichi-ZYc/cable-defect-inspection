"""Loss functions for the multi-task network.

Includes:
- Focal loss for imbalanced classification
- Dice + BCE for pixel segmentation
- Sample-Centric joint loss: avoids 'pixel bias' from background-only frames
  by zeroing the segmentation gradient on samples without any defect.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def focal_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    gamma: float = 2.0,
    alpha: float = 0.25,
) -> torch.Tensor:
    """Multi-class focal loss. logits: [B, C], target: [B] long."""
    log_p = F.log_softmax(logits, dim=-1)
    p = log_p.exp()
    nll = F.nll_loss(log_p, target, reduction="none")
    pt = p.gather(1, target.unsqueeze(1)).squeeze(1)
    loss = alpha * (1 - pt) ** gamma * nll
    return loss.mean()


def dice_loss(pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Soft Dice. pred: [B, 1, H, W] sigmoid-able logits, target: [B, 1, H, W] in {0,1}."""
    p = torch.sigmoid(pred)
    p = p.flatten(1)
    t = target.flatten(1)
    inter = (p * t).sum(dim=1)
    union = p.sum(dim=1) + t.sum(dim=1) + eps
    dice = (2 * inter + eps) / union
    return (1.0 - dice).mean()


def bce_seg_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(pred, target)


def sample_centric_loss(
    cls_logits: torch.Tensor,
    cls_target: torch.Tensor,
    seg_logits: torch.Tensor,
    seg_target: torch.Tensor,
    has_defect: torch.Tensor,
    alpha: float = 1.0,
    beta: float = 1.0,
) -> tuple[torch.Tensor, dict]:
    """Joint loss whose seg term only fires on defect-bearing samples.

    Args:
        cls_logits: [B, C]
        cls_target: [B] long
        seg_logits: [B, 1, H, W]
        seg_target: [B, 1, H, W] in {0, 1}
        has_defect: [B] in {0, 1} -- 1 iff sample contains any defect mask
        alpha: weight of cls
        beta: weight of seg

    Returns:
        total_loss, components dict.
    """
    cls_l = focal_loss(cls_logits, cls_target)

    # Per-sample seg loss, then mask to defect-bearing samples
    p = torch.sigmoid(seg_logits)
    inter = (p * seg_target).flatten(1).sum(dim=1)
    union = (p.flatten(1).sum(dim=1) + seg_target.flatten(1).sum(dim=1) + 1e-6)
    dice_per = (2 * inter + 1e-6) / union  # [B]
    seg_dice_per = 1.0 - dice_per

    bce_per = F.binary_cross_entropy_with_logits(
        seg_logits, seg_target, reduction="none"
    ).flatten(1).mean(dim=1)

    seg_per = 0.5 * seg_dice_per + 0.5 * bce_per  # [B]
    mask = has_defect.float()
    denom = mask.sum().clamp_min(1.0)
    seg_l = (seg_per * mask).sum() / denom

    total = alpha * cls_l + beta * seg_l
    return total, {
        "cls": cls_l.detach(),
        "seg": seg_l.detach(),
        "n_defect": int(mask.sum().item()),
    }
