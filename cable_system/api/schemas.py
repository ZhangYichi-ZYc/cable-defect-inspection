"""Pydantic schemas for API payloads."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class DefectOut(BaseModel):
    cls: str
    bbox: list[int] = Field(default_factory=list)   # [x0,y0,x1,y1]
    severity: Optional[float] = None
    long_um: Optional[float] = None
    conf: Optional[float] = None
    source: Optional[str] = None


class FramePayload(BaseModel):
    pulse: int
    abs_meter: float
    diameter_um: float
    diameter_gt_um: float
    bamboo_alarm: bool
    fft_snr_db: float
    fft_peak_freq_per_m: float
    fft_peak_period_m: float
    fft_spectrum: list[float]
    fft_freqs: list[float]
    cls_probs: list[float]
    cls_label: str
    defects: list[DefectOut]
    ocr_text: str
    ocr_conf: float
    layout_anomaly: bool
    layout_note: str
    image_jpeg_b64: Optional[str] = None
    inference_ms: float


class StatsOut(BaseModel):
    frames: int
    defects: int
    bamboo_alarms: int
    prints: int
    layout_anomalies: int
    last_meter: float
    inference_ms_avg: float
    inference_ms_p95: float
    fps: float


class TraceWindow(BaseModel):
    start_m: float
    end_m: float
    n: int
    frames: list[dict]
