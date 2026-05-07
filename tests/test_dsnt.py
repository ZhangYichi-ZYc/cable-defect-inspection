"""Tests for the DSNT sub-pixel regression layer."""
from __future__ import annotations

import math

import numpy as np
import torch

from cable_system.models.dsnt import soft_argmax_1d, dsnt_regularization


def _gaussian_heatmap(W: int, mu: float, sigma: float) -> torch.Tensor:
    x = torch.arange(W).float()
    h = -((x - mu) ** 2) / (2 * sigma ** 2)
    return h  # logits-like; softmax will produce a Gaussian


def test_soft_argmax_recovers_subpixel_center():
    """A Gaussian heatmap at sub-pixel position mu must be recovered to <0.05 px.
    Edges of the buffer are excluded because softmax-based expectation is
    biased there by truncation; the test focuses on the operating range
    where DSNT is meant to be applied (away from boundaries).
    """
    W = 256
    for mu in (32.37, 100.5, 128.001, 175.84, 200.499):
        h = _gaussian_heatmap(W, mu, sigma=2.5).unsqueeze(0)  # [1, W]
        est = soft_argmax_1d(h, temperature=1.0).item()
        assert abs(est - mu) < 0.05, f"mu={mu}, est={est:.4f}"


def test_soft_argmax_invariant_to_logit_shift():
    """Adding a constant to logits should not change the result (softmax invariant)."""
    W = 128
    h = _gaussian_heatmap(W, 64.42, sigma=2.0).unsqueeze(0)
    a = soft_argmax_1d(h).item()
    b = soft_argmax_1d(h + 7.5).item()
    assert abs(a - b) < 1e-5


def test_soft_argmax_is_differentiable():
    W = 64
    h = _gaussian_heatmap(W, 30.5, sigma=2.0).unsqueeze(0).requires_grad_(True)
    coord = soft_argmax_1d(h)
    coord.sum().backward()
    assert h.grad is not None
    assert torch.isfinite(h.grad).all()


def test_quick_train_reaches_subpixel_precision():
    """Train a tiny linear projection -> heatmap on synthetic data and check that
    the model reaches <0.1 px MAE on held-out samples. This is the smoke
    test that backs the paper's 'sub-pixel breakthrough' claim end-to-end.
    """
    torch.manual_seed(0)
    W = 256
    # Input feature: a 1D intensity profile with a step edge at sub-pixel mu.
    # Model: 1D conv -> heatmap -> DSNT -> coord.
    class TinyEdgeNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net = torch.nn.Sequential(
                torch.nn.Conv1d(1, 16, 7, padding=3),
                torch.nn.ReLU(),
                torch.nn.Conv1d(16, 1, 7, padding=3),
            )

        def forward(self, x):
            h = self.net(x).squeeze(1)  # [B, W]
            return soft_argmax_1d(h)

    def make_batch(B: int):
        mus = torch.rand(B) * (W - 8) + 4
        x = torch.arange(W).float().unsqueeze(0).expand(B, -1)
        # smooth step from 0 to 1 across mu, with sigma=1.5 px (mimics PSF)
        sig = 1.5
        prof = 0.5 * (1 + torch.tanh((x - mus.unsqueeze(1)) / sig))
        prof += torch.randn_like(prof) * 0.02
        return prof.unsqueeze(1), mus

    model = TinyEdgeNet()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    for step in range(1500):
        x, mu = make_batch(32)
        pred = model(x)
        loss = (pred - mu).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        x, mu = make_batch(256)
        pred = model(x)
        mae = (pred - mu).abs().mean().item()
    assert mae < 0.1, f"sub-pixel MAE {mae:.4f} px not below 0.1"


def test_dsnt_regularization_is_minimal_when_predicted_matches_target():
    W = 64
    target = torch.tensor([30.0])
    # logits already shaped as a Gaussian centered at 30 with sigma matching the regularizer
    h = _gaussian_heatmap(W, 30.0, sigma=1.0).unsqueeze(0)
    reg = dsnt_regularization(h, target, sigma=1.0).item()
    # not exactly zero because of softmax temperature, but should be small
    assert reg < 0.05, f"reg={reg}"

    # Mismatched: target far from peak -> regularization should be much larger
    target_far = torch.tensor([5.0])
    reg_far = dsnt_regularization(h, target_far, sigma=1.0).item()
    assert reg_far > reg * 5
