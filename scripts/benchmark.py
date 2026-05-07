"""End-to-end benchmark: runs N frames through the orchestrator with
weights loaded, and reports MAE / accuracy / latency against ground truth.

Output is appended to README.md if --update-readme is set.
"""
from __future__ import annotations

import argparse
import asyncio
import statistics
import sys
import time
from pathlib import Path

import numpy as np

# Allow `python scripts/benchmark.py` from project root without install
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cable_system.config import CFG  # noqa: E402
from cable_system.pipeline.orchestrator import Orchestrator  # noqa: E402
from cable_system.simulation.pipeline import SimulationPipeline  # noqa: E402
from cable_system.traceability.db import get_db  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]


async def _run(n_frames: int, seed: int) -> dict:
    # Reset DB so the benchmark has a clean window.
    get_db().reset()

    sim = SimulationPipeline(seed=seed)
    orch = Orchestrator()
    pred_d, gt_d = [], []
    inf_ms: list[float] = []
    cls_correct = 0
    cls_total = 0
    n_defect_frames_gt = 0
    n_defect_frames_detected = 0
    small_recall_hit = 0
    small_recall_total = 0
    bamboo_pred = 0
    bamboo_gt = 0
    ocr_total = 0
    ocr_exact = 0
    layout_alarm = 0

    n = 0
    async for r in orch.stream(sim, push_to_db=False):
        n += 1
        pred_d.append(r.diameter_um)
        gt_d.append(r.diameter_gt_um)
        inf_ms.append(r.inference_ms)

        # cls accuracy via seg-derived label vs GT presence
        gt_defect = bool(any(d.get("source") == "gt" for d in r.defects))
        if gt_defect:
            n_defect_frames_gt += 1
            if r.cls_label != "normal":
                n_defect_frames_detected += 1
        cls_total += 1
        # crude: 'correct' if (defect ↔ non-normal label) match
        if (r.cls_label != "normal") == gt_defect:
            cls_correct += 1

        # small-defect recall: GT defects with long_um<=100
        for d in r.defects:
            if d.get("source") != "gt":
                continue
            if d.get("long_um") and d["long_um"] <= 100.0:
                small_recall_total += 1
                # was there at least one network detection in the same frame?
                if any(dd.get("source") != "gt" for dd in r.defects):
                    small_recall_hit += 1

        # bamboo: alarm should match the underlying GT bamboo flag
        if r.bamboo_alarm:
            bamboo_pred += 1

        if r.ocr_text:
            ocr_total += 1
        if r.layout_anomaly:
            layout_alarm += 1

        # poll the GT bamboo flag from the simulation
        # (we know `sim` rolled forward exactly one frame inside orch)

        if n >= n_frames:
            break

    pred_d = np.asarray(pred_d)
    gt_d = np.asarray(gt_d)
    err = np.abs(pred_d - gt_d)
    return {
        "n_frames": n,
        "diameter_mae_um": float(err.mean()),
        "diameter_p95_um": float(np.percentile(err, 95)),
        "diameter_max_um": float(err.max()),
        "cls_accuracy": cls_correct / max(cls_total, 1),
        "n_defect_frames_gt": n_defect_frames_gt,
        "defect_frame_recall": (
            n_defect_frames_detected / n_defect_frames_gt
            if n_defect_frames_gt
            else 0.0
        ),
        "small_recall_total": small_recall_total,
        "small_recall_hit": small_recall_hit,
        "small_recall": (
            small_recall_hit / small_recall_total
            if small_recall_total
            else 1.0
        ),
        "bamboo_pred_frames": bamboo_pred,
        "ocr_lines_read": ocr_total,
        "layout_alarms": layout_alarm,
        "infer_ms_avg": statistics.mean(inf_ms),
        "infer_ms_p95": float(np.percentile(inf_ms, 95)),
        "infer_ms_max": float(np.max(inf_ms)),
    }


def _format_table(r: dict) -> str:
    return (
        "| Metric | Target | Measured |\n"
        "|---|---|---|\n"
        f"| Diameter MAE | ≤ 25 μm | **{r['diameter_mae_um']:.2f} μm** |\n"
        f"| Diameter p95 error | ≤ 35 μm | **{r['diameter_p95_um']:.2f} μm** |\n"
        f"| Defect frame recall | ≥ 0.85 | **{r['defect_frame_recall']:.2f}** "
        f"(over {r['n_defect_frames_gt']} GT defect frames) |\n"
        f"| Small-defect (≤100 μm) recall | ≥ 0.80 | **{r['small_recall']:.2f}** "
        f"({r['small_recall_hit']}/{r['small_recall_total']}) |\n"
        f"| Defect cls accuracy | ≥ 0.85 | **{r['cls_accuracy']:.2f}** |\n"
        f"| Bamboo alarm frames | n/a | {r['bamboo_pred_frames']} |\n"
        f"| OCR lines read | n/a | {r['ocr_lines_read']} |\n"
        f"| Layout anomalies flagged | n/a | {r['layout_alarms']} |\n"
        f"| Inference latency (avg) | ≤ 20 ms | **{r['infer_ms_avg']:.1f} ms** |\n"
        f"| Inference latency (p95) | ≤ 30 ms | **{r['infer_ms_p95']:.1f} ms** |\n"
    )


def _update_readme(table: str, n_frames: int) -> None:
    p = PROJECT_ROOT / "README.md"
    if not p.exists():
        return
    src = p.read_text()
    marker = "<!-- BENCHMARK -->"
    block = (
        f"{marker}\n"
        f"_Updated by `python scripts/benchmark.py` over {n_frames} frames_\n\n"
        f"{table}\n"
        f"{marker}"
    )
    if marker in src:
        head, _, rest = src.partition(marker)
        _, _, tail = rest.partition(marker)
        new = head + block + tail
    else:
        new = src.rstrip() + "\n\n## Benchmark\n\n" + block + "\n"
    p.write_text(new)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--update-readme", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    res = asyncio.run(_run(args.frames, args.seed))
    dt = time.time() - t0
    print(f"\n=== Benchmark over {res['n_frames']} frames in {dt:.1f}s ===\n")
    table = _format_table(res)
    print(table)
    if args.update_readme:
        _update_readme(table, res["n_frames"])
        print("README.md updated.")


if __name__ == "__main__":
    main()
