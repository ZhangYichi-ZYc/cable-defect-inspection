"""Quick-train MultiTaskNet on synthetic 256x256 cable patches.

Patches are extracted from the SimulationPipeline output and downsampled.
The Sample-Centric loss avoids 'pixel bias' from the >99% of normal-class
background samples.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import cv2

from cable_system.config import CFG
from cable_system.models.losses import sample_centric_loss
from cable_system.models.multitask_net import build_default_multitask
from cable_system.simulation.pipeline import SimulationPipeline


CLASS_NAMES = list(CFG.model.multitask_classes)
CLASS_TO_ID = {c: i for i, c in enumerate(CLASS_NAMES)}


def _patch_from_frame(sim: SimulationPipeline, sz: int) -> tuple[np.ndarray, int, np.ndarray, int]:
    """Run sim one step, return (patch_uint8, cls_id, mask01, has_defect).

    Sampling strategy: with 60% probability, center the patch on a randomly
    chosen GT defect (so the network learns to localize anomalies at any
    radial position). With 40% probability sample a random position along
    the cable surface — these are typically negative samples and teach
    the network to suppress reflections / shading on clean cable.
    """
    f = sim.step()
    img = f.image
    H, W = img.shape

    rng = np.random.default_rng()
    pick_defect = bool(f.defects) and rng.random() < 0.6
    if pick_defect:
        d = f.defects[int(rng.integers(0, len(f.defects)))]
        x0d, y0d, x1d, y1d = d.bbox
        cx = (x0d + x1d) // 2
        cy = (y0d + y1d) // 2
    else:
        # Sample anywhere along the cable surface.
        cable_cx = float(f.cable_gt.center_px)
        radius_px = (f.cable_gt.diameter_um / 2.0) / (25.0)  # 25 um/px
        rel = float(rng.uniform(-0.85, 0.85))
        cx = int(cable_cx + rel * radius_px)
        cy = int(rng.integers(sz // 2, max(sz // 2 + 1, H - sz // 2)))

    cx = int(np.clip(cx, sz // 2, W - sz // 2))
    cy = int(np.clip(cy, sz // 2, H - sz // 2))

    patch = img[cy - sz // 2:cy + sz // 2, cx - sz // 2:cx + sz // 2]
    if patch.shape != (sz, sz):
        patch = cv2.resize(patch, (sz, sz))

    # Build mask & label by remapping all GT defect bboxes into patch coords.
    mask = np.zeros((sz, sz), dtype=np.float32)
    cls_id = 0
    has_def = 0
    for d in f.defects:
        x0, y0, x1, y1 = d.bbox
        rx0 = max(0, x0 - (cx - sz // 2))
        rx1 = min(sz, x1 - (cx - sz // 2))
        ry0 = max(0, y0 - (cy - sz // 2))
        ry1 = min(sz, y1 - (cy - sz // 2))
        if rx1 > rx0 and ry1 > ry0:
            mask[ry0:ry1, rx0:rx1] = 1.0
            cls_id = CLASS_TO_ID.get(d.cls, 0)
            has_def = 1
    return patch, cls_id, mask, has_def


def _make_dataset(sim: SimulationPipeline, N: int, sz: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pre-render N patches once."""
    imgs = np.empty((N, sz, sz), dtype=np.uint8)
    labels = np.empty(N, dtype=np.int64)
    masks = np.empty((N, sz, sz), dtype=np.float32)
    has_def = np.empty(N, dtype=np.float32)
    for i in range(N):
        p, c, m, h = _patch_from_frame(sim, sz)
        imgs[i] = p
        labels[i] = c
        masks[i] = m
        has_def[i] = h
    return imgs, labels, masks, has_def


def _sample_batch(ds, B: int, device: str = "cpu"):
    imgs_all, lbl_all, msk_all, hd_all = ds
    idx = np.random.choice(len(imgs_all), B, replace=False)
    img_t = torch.tensor(imgs_all[idx], dtype=torch.float32, device=device).unsqueeze(1) / 255.0
    lbl = torch.tensor(lbl_all[idx], dtype=torch.long, device=device)
    msk = torch.tensor(msk_all[idx], dtype=torch.float32, device=device).unsqueeze(1)
    hd_t = torch.tensor(hd_all[idx], dtype=torch.float32, device=device)
    return img_t, lbl, msk, hd_t


def _make_batch(sim: SimulationPipeline, B: int, sz: int, device: str = "cpu"):
    imgs, labels, masks, hd = [], [], [], []
    for _ in range(B):
        p, c, m, h = _patch_from_frame(sim, sz)
        imgs.append(p)
        labels.append(c)
        masks.append(m)
        hd.append(h)
    img_t = torch.tensor(np.stack(imgs), dtype=torch.float32, device=device).unsqueeze(1) / 255.0
    lbl = torch.tensor(labels, dtype=torch.long, device=device)
    msk = torch.tensor(np.stack(masks), dtype=torch.float32, device=device).unsqueeze(1)
    hd_t = torch.tensor(hd, dtype=torch.float32, device=device)
    return img_t, lbl, msk, hd_t


def train(
    steps: int = 600,
    batch_size: int = 16,
    lr: float = 1e-3,
    out_path: Path | None = None,
    device: str | None = None,
) -> Path:
    device = device or CFG.model.device
    sz = CFG.model.multitask_input_size
    out_path = out_path or CFG.model.weights_dir / "multitask_net.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sim = SimulationPipeline(seed=2024)
    # Boost defect probability while training so each batch sees defects
    CFG.simulation.defect_per_frame_prob = 0.85
    sim2 = SimulationPipeline(seed=4096)  # held-out

    print("[multitask] pre-rendering training data ...")
    ds_train = _make_dataset(sim, 1024, sz)
    ds_val = _make_dataset(sim2, 256, sz)

    torch.manual_seed(0)
    np.random.seed(0)
    model = build_default_multitask().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    t0 = time.time()
    for step in range(steps):
        x, y, m, hd = _sample_batch(ds_train, batch_size, device=device)
        cls_logits, seg_logits = model(x)
        loss, parts = sample_centric_loss(
            cls_logits, y, seg_logits, m, hd, alpha=1.0, beta=1.5
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()

        if step % 100 == 0 or step == steps - 1:
            with torch.inference_mode():
                xv, yv, mv, hdv = _sample_batch(ds_val, 32, device=device)
                cls_v, seg_v = model(xv)
                acc = (cls_v.argmax(-1) == yv).float().mean().item()
                # IoU on defect-bearing samples only
                hits = (hdv > 0)
                if hits.any():
                    pmask = (torch.sigmoid(seg_v) > 0.5).float()
                    inter = (pmask * mv).flatten(1).sum(1)
                    union = (pmask + mv - pmask * mv).flatten(1).sum(1).clamp_min(1)
                    iou = (inter / union)[hits].mean().item()
                else:
                    iou = float("nan")
            print(
                f"[multitask] step {step:4d}  loss={loss.item():.4f}  "
                f"cls={parts['cls'].item():.3f}  seg={parts['seg'].item():.3f}  "
                f"acc={acc:.3f}  iou={iou:.3f}"
            )

    # restore default
    CFG.simulation.defect_per_frame_prob = 0.30
    elapsed = time.time() - t0
    torch.save(model.state_dict(), out_path)
    print(f"[multitask] saved {out_path}  ({elapsed:.1f}s)")
    return out_path


if __name__ == "__main__":
    train()
