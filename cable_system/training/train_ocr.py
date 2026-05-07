"""Quick-train CRNN+CTC on synthetic mono cable print marks.

Renders strings drawn from the same character set used by PrintRenderer
('0123456789A-Z space dash'), with random Gaussian blur and brightness
shifts to mimic the ink-jet failures the thesis cites.
"""
from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont, ImageFilter

from cable_system.config import CFG
from cable_system.models.ocr_recognizer import build_default_crnn


_CHARSET = CFG.model.ocr_charset
_FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Bold.ttf",
]


def _load_font() -> ImageFont.FreeTypeFont:
    for p in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(p, 22)
        except OSError:
            continue
    return ImageFont.load_default()


def _random_text(min_len: int = 4, max_len: int = 10) -> str:
    L = random.randint(min_len, max_len)
    pool = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    s = "".join(random.choice(pool) for _ in range(L))
    if random.random() < 0.4 and L >= 6:
        # insert a space mid-string ~ "1500M TYPE" style
        i = random.randint(2, L - 2)
        s = s[:i] + " " + s[i + 1:]
    return s


def _render_sample(
    text: str, h: int = 32, w: int = 200, font: ImageFont.FreeTypeFont = None
) -> np.ndarray:
    img = Image.new("L", (w, h), color=int(170 + random.uniform(-25, 25)))
    drw = ImageDraw.Draw(img)
    fnt = font or _load_font()
    try:
        tw, th = drw.textbbox((0, 0), text, font=fnt)[2:]
    except AttributeError:
        tw, th = drw.textsize(text, font=fnt)
    x = max(2, (w - tw) // 2 + random.randint(-3, 3))
    y = max(0, (h - th) // 2 + random.randint(-2, 2))
    drw.text((x, y), text, fill=int(40 + random.uniform(-10, 10)), font=fnt)
    if random.random() < 0.6:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.4)))
    arr = np.array(img, dtype=np.float32) / 255.0
    arr += np.random.normal(0, 0.025, arr.shape)
    return np.clip(arr, 0, 1).astype(np.float32)


def _make_batch(
    B: int,
    char_to_id: dict,
    h: int,
    w: int,
    font,
    device: str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
    imgs, targets, lengths, texts = [], [], [], []
    for _ in range(B):
        s = _random_text()
        imgs.append(_render_sample(s, h, w, font))
        ids = [char_to_id[c] for c in s if c in char_to_id]
        targets.extend(ids)
        lengths.append(len(ids))
        texts.append(s)
    img_t = torch.tensor(np.stack(imgs), dtype=torch.float32, device=device).unsqueeze(1)
    tgt_t = torch.tensor(targets, dtype=torch.long, device=device)
    len_t = torch.tensor(lengths, dtype=torch.long, device=device)
    return img_t, tgt_t, len_t, texts


def _build_dataset(N: int, char_to_id: dict, h: int, w: int, font) -> tuple:
    """Pre-render N samples once; later sample batches from this cache."""
    imgs, targets, lengths, texts = [], [], [], []
    for _ in range(N):
        s = _random_text()
        imgs.append(_render_sample(s, h, w, font))
        ids = [char_to_id[c] for c in s if c in char_to_id]
        targets.append(ids)
        lengths.append(len(ids))
        texts.append(s)
    return imgs, targets, lengths, texts


def _sample_batch(ds, B: int, device: str = "cpu"):
    imgs_all, tgts_all, lens_all, texts_all = ds
    idx = np.random.choice(len(imgs_all), B, replace=False)
    imgs = [imgs_all[i] for i in idx]
    tgts: list[int] = []
    lens: list[int] = []
    texts: list[str] = []
    for i in idx:
        tgts.extend(tgts_all[i])
        lens.append(lens_all[i])
        texts.append(texts_all[i])
    img_t = torch.tensor(np.stack(imgs), dtype=torch.float32, device=device).unsqueeze(1)
    tgt_t = torch.tensor(tgts, dtype=torch.long, device=device)
    len_t = torch.tensor(lens, dtype=torch.long, device=device)
    return img_t, tgt_t, len_t, texts


def train(
    steps: int = 1500,
    batch_size: int = 32,
    lr: float = 1e-3,
    out_path: Path | None = None,
    device: str | None = None,
) -> Path:
    device = device or CFG.model.device
    h, w = CFG.model.ocr_input_h, CFG.model.ocr_input_w
    out_path = out_path or CFG.model.weights_dir / "ocr_crnn.pt"

    model, char_to_id, id_to_char = build_default_crnn()
    model = model.to(device)
    font = _load_font()
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)

    print(f"[ocr] pre-rendering 4096 training samples ...")
    ds_train = _build_dataset(4096, char_to_id, h, w, font)
    ds_val = _build_dataset(512, char_to_id, h, w, font)

    t0 = time.time()
    for step in range(steps):
        img_t, tgt_t, len_t, _ = _sample_batch(ds_train, batch_size, device)
        log_probs = model(img_t)              # [B, T, C]
        T = log_probs.size(1)
        input_lengths = torch.full((batch_size,), T, dtype=torch.long, device=device)
        loss = F.ctc_loss(
            log_probs.transpose(0, 1),
            tgt_t,
            input_lengths,
            len_t,
            blank=0,
            zero_infinity=True,
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()

        if step % 200 == 0 or step == steps - 1:
            model.eval()
            with torch.inference_mode():
                im, _, _, gt_texts = _sample_batch(ds_val, 16, device)
                preds = model.greedy_decode(model(im), id_to_char)
                exact = sum(p == g for p, g in zip(preds, gt_texts)) / len(gt_texts)
            print(
                f"[ocr] step {step:4d}  loss={loss.item():.3f}  exact={exact:.2f}  "
                f"sample pred[0]={preds[0]!r} gt[0]={gt_texts[0]!r}"
            )
            model.train()

    elapsed = time.time() - t0
    torch.save(
        {
            "state_dict": model.state_dict(),
            "char_to_id": char_to_id,
            "id_to_char": id_to_char,
        },
        out_path,
    )
    print(f"[ocr] saved {out_path}  ({elapsed:.1f}s)")
    return out_path


if __name__ == "__main__":
    train()
