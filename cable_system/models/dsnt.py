"""DSNT (Differentiable Spatial to Numerical Transform) layer.

Reference: Nibali et al., "Numerical Coordinate Regression with Convolutional
Neural Networks", 2018.

Given a heatmap, returns the expected coordinate of the activation peak as
a fully differentiable, sub-pixel quantity. This is the core algorithmic
ingredient that lets DiameterNet exceed the discrete pixel quantization
floor and reach < 1 um effective edge precision.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def soft_argmax_1d(heatmap: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Return sub-pixel expected x coordinate of the peak in each row.

    Args:
        heatmap: shape [..., W] -- raw logits (will be softmaxed).
        temperature: scaling for the softmax. Smaller -> sharper.

    Returns:
        coords: shape [...] -- expected x position in [0, W-1].
    """
    if heatmap.dim() < 1:
        raise ValueError("heatmap must have at least 1 dim")
    W = heatmap.shape[-1]
    p = F.softmax(heatmap / temperature, dim=-1)
    coords = torch.arange(W, device=heatmap.device, dtype=p.dtype)
    return (p * coords).sum(dim=-1)


def dsnt_regularization(
    heatmap: torch.Tensor,
    target: torch.Tensor,
    temperature: float = 1.0,
    sigma: float = 1.0,
) -> torch.Tensor:
    """Optional Jensen-Shannon regularizer that encourages the predicted
    softmax to look like a Gaussian centered on `target`.

    Mirrors the auxiliary loss from the DSNT paper. We use it on top of an
    L1/L2 loss on the regressed coordinate to stabilize training.
    """
    W = heatmap.shape[-1]
    p = F.softmax(heatmap / temperature, dim=-1)
    coords = torch.arange(W, device=heatmap.device, dtype=p.dtype)
    diff = coords[None, :] - target[..., None]
    target_dist = torch.exp(-(diff ** 2) / (2 * sigma ** 2))
    target_dist = target_dist / target_dist.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    # symmetric KL (JS-like)
    eps = 1e-8
    kl_pq = (p * (torch.log(p + eps) - torch.log(target_dist + eps))).sum(dim=-1)
    kl_qp = (target_dist * (torch.log(target_dist + eps) - torch.log(p + eps))).sum(dim=-1)
    return (kl_pq + kl_qp).mean() * 0.5
