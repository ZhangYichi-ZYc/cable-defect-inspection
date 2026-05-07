"""Global configuration for the cable inspection simulation system.

All physical constants come from the thesis:
- Line speed: 300 m/min = 5000 mm/s
- Line scan camera rate: 200 kHz
- Pixel pitch on cable surface: 25 um/pixel  (line_speed / line_rate)
- Cable diameter range: 10 ~ 40 mm
- Target diameter MAE: <= 25 um
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class PhysicalConstants:
    line_speed_mm_s: float = 5000.0          # 300 m/min
    line_rate_hz: float = 200_000.0          # line scan max
    pixel_pitch_um: float = 25.0             # line_speed / line_rate, in micrometers per pixel
    diameter_min_mm: float = 10.0
    diameter_max_mm: float = 40.0
    image_width_px: int = 2048               # one scan line width
    fov_width_mm: float = 51.2               # 2048 px * 25 um


@dataclass
class SimulationConfig:
    """Demo runs at much lower frame rate than real hardware (200 kHz)."""
    sim_fps: float = 12.0                    # frames pushed to UI per second
    rows_per_frame: int = 256                # accumulated scan lines per frame
    nominal_diameter_mm: float = 20.0
    diameter_jitter_um: float = 8.0          # gaussian noise on radius
    bamboo_period_m: float = 0.3             # spatial period of bamboo defect
    bamboo_amp_um: float = 80.0
    bamboo_probability: float = 0.05         # chance per frame to be in bamboo region
    defect_per_frame_prob: float = 0.30
    print_period_m: float = 1.0              # one mark every 1 m
    print_corruption_prob: float = 0.15      # blur/missing/misalignment chance


@dataclass
class ModelConfig:
    weights_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "weights")
    device: str = "cpu"                      # demo defaults to CPU; flip to cuda if available
    diameter_net_input_w: int = 1024         # operates on a centered crop, fully conv
    multitask_input_size: int = 128
    multitask_classes: tuple = ("normal", "color", "rough", "crack", "bump")
    ocr_charset: str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ -"
    ocr_max_len: int = 24
    ocr_input_h: int = 32
    ocr_input_w: int = 160


@dataclass
class TraceabilityConfig:
    db_url: str = f"sqlite:///{PROJECT_ROOT / 'data' / 'trace.db'}"
    pulses_per_meter: int = 40_000           # 25 um/pulse
    snapshot_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "snapshots")


@dataclass
class APIConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    cors_origins: tuple = ("http://localhost:5173", "http://127.0.0.1:5173")


@dataclass
class Config:
    physical: PhysicalConstants = field(default_factory=PhysicalConstants)
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    trace: TraceabilityConfig = field(default_factory=TraceabilityConfig)
    api: APIConfig = field(default_factory=APIConfig)


CFG = Config()
CFG.model.weights_dir.mkdir(parents=True, exist_ok=True)
CFG.trace.snapshot_dir.mkdir(parents=True, exist_ok=True)
