"""Simplified DDPM (Denoising Diffusion Probabilistic Model) for the
'In&Out' mask-guided defect data augmentation step.

For the demo we use a small U-Net with a cosine beta schedule and only 200
sampling steps. The goal here is not to match SOTA generative quality but
to make the augmentation pipeline executable end-to-end so the multitask
network can train on synthetically diversified defects.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class DDPMSchedule:
    betas: torch.Tensor
    alphas: torch.Tensor
    alpha_bars: torch.Tensor

    @classmethod
    def cosine(cls, T: int = 200, s: float = 0.008) -> "DDPMSchedule":
        steps = torch.arange(T + 1, dtype=torch.float32)
        f = torch.cos(((steps / T) + s) / (1 + s) * math.pi / 2) ** 2
        alpha_bars = f / f[0]
        betas = (1 - alpha_bars[1:] / alpha_bars[:-1]).clamp(1e-5, 0.999)
        alphas = 1.0 - betas
        return cls(betas=betas, alphas=alphas, alpha_bars=alpha_bars[1:])


class _SinusoidalTime(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10_000.0) * torch.arange(half, device=t.device) / max(half - 1, 1)
        )
        ang = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class _Block(nn.Module):
    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1),
            nn.GroupNorm(8, c_out),
            nn.SiLU(),
            nn.Conv2d(c_out, c_out, 3, padding=1),
            nn.GroupNorm(8, c_out),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


class TinyUNet(nn.Module):
    """Compact U-Net for noise prediction on grayscale 64x64 patches."""

    def __init__(self, base: int = 32, t_dim: int = 64) -> None:
        super().__init__()
        self.t_emb = nn.Sequential(
            _SinusoidalTime(t_dim),
            nn.Linear(t_dim, base * 4),
            nn.SiLU(),
            nn.Linear(base * 4, base * 4),
        )
        self.in_conv = nn.Conv2d(1, base, 3, padding=1)
        self.t_proj_d1 = nn.Linear(base * 4, base * 2)
        self.t_proj_d2 = nn.Linear(base * 4, base * 4)
        self.t_proj_b = nn.Linear(base * 4, base * 4)
        self.t_proj_u1 = nn.Linear(base * 4, base * 2)
        self.t_proj_u2 = nn.Linear(base * 4, base)

        self.d1 = _Block(base, base * 2)
        self.d2 = _Block(base * 2, base * 4)
        self.bot = _Block(base * 4, base * 4)
        self.u1 = _Block(base * 4 + base * 2, base * 2)
        self.u2 = _Block(base * 2 + base, base)
        self.out = nn.Conv2d(base, 1, 1)

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        emb = self.t_emb(t)
        x = self.in_conv(x)
        d1 = self.d1(F.avg_pool2d(x, 2)) + self.t_proj_d1(emb)[:, :, None, None]
        d2 = self.d2(F.avg_pool2d(d1, 2)) + self.t_proj_d2(emb)[:, :, None, None]
        b = self.bot(d2) + self.t_proj_b(emb)[:, :, None, None]
        u1 = self.u1(torch.cat([F.interpolate(b, scale_factor=2), d1], dim=1)) \
            + self.t_proj_u1(emb)[:, :, None, None]
        u2 = self.u2(torch.cat([F.interpolate(u1, scale_factor=2), x], dim=1)) \
            + self.t_proj_u2(emb)[:, :, None, None]
        return self.out(u2)


class DDPM(nn.Module):
    def __init__(self, T: int = 200) -> None:
        super().__init__()
        self.unet = TinyUNet()
        self.T = T
        sch = DDPMSchedule.cosine(T)
        self.register_buffer("betas", sch.betas)
        self.register_buffer("alphas", sch.alphas)
        self.register_buffer("alpha_bars", sch.alpha_bars)

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        ab = self.alpha_bars[t][:, None, None, None]
        return ab.sqrt() * x0 + (1 - ab).sqrt() * noise

    def training_loss(self, x0: torch.Tensor) -> torch.Tensor:
        B = x0.shape[0]
        t = torch.randint(0, self.T, (B,), device=x0.device)
        noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t, noise)
        pred = self.unet(xt, t)
        return F.mse_loss(pred, noise)

    @torch.inference_mode()
    def sample(
        self,
        shape: tuple[int, int, int, int],
        device: str = "cpu",
        mask: torch.Tensor | None = None,
        x_known: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Reverse process. If `mask` and `x_known` are given, performs
        mask-guided generation: at each step, pixels outside the mask are
        re-sampled from the forward process applied to x_known so the
        background stays photorealistic.
        """
        x = torch.randn(shape, device=device)
        for t in reversed(range(self.T)):
            tt = torch.full((shape[0],), t, device=device, dtype=torch.long)
            ab = self.alpha_bars[t]
            a = self.alphas[t]
            beta = self.betas[t]
            pred_noise = self.unet(x, tt)
            mean = (1 / a.sqrt()) * (x - beta / (1 - ab).sqrt() * pred_noise)
            if t > 0:
                noise = torch.randn_like(x)
                x = mean + beta.sqrt() * noise
            else:
                x = mean
            if mask is not None and x_known is not None:
                # Replace outside-mask region with a forward-step from x_known
                if t > 0:
                    forward_known = self.q_sample(
                        x_known, tt - 1, torch.randn_like(x_known)
                    )
                else:
                    forward_known = x_known
                x = mask * x + (1 - mask) * forward_known
        return x.clamp(-1, 1)
