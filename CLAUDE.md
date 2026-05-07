# CLAUDE.md — Cable Inspection Demo

This is a synthetic-data simulation of a thesis on high-speed cable defect
detection. Source of truth for design/architecture: `README.md` and
`/home/zyc/.claude/plans/jazzy-moseying-pillow.md`.

## Environment

- Python: `/home/zyc/miniconda3/envs/cable/bin/python` (3.9, deps installed)
- Frontend Node: `nvm` v20.20.2; deps installed in `frontend/node_modules`
- Working tree is **not a git repo**.

## Run / verify

```bash
# unit tests
/home/zyc/miniconda3/envs/cable/bin/python -m pytest tests/ -v

# train all weights (~15 min CPU)
/home/zyc/miniconda3/envs/cable/bin/python -m cable_system.training.train_all

# benchmark — writes table into README.md
/home/zyc/miniconda3/envs/cable/bin/python scripts/benchmark.py --frames 600 --update-readme

# full demo (backend + frontend)
bash run.sh
```

## Conventions

- Python ≥3.9 syntax only (no `tuple[int, int]` without `from __future__ import annotations`).
- Models default to CPU (`CFG.model.device = "cpu"`).
- Config lives in `cable_system/config.py` — physical constants come from the
  thesis (5000 mm/s line speed, 200 kHz line rate, 25 μm/pixel).
- Synthetic data only; no real data files.
- DiameterNet input width (default 1024) must match the simulator's
  center-cropped column count from `_run_diameter` in the orchestrator —
  if you change one, change both.

## Files Claude should be careful with

- `cable_system/models/dsnt.py` — load-bearing for sub-pixel claim
- `cable_system/models/losses.py` — `sample_centric_loss` is a pinned API
- `cable_system/analysis/fft_analyzer.py` — must keep returning `FFTReport`
- `cable_system/traceability/db.py` — schema migrations are not implemented;
  if you change tables, drop the SQLite file in `data/trace.db`.
