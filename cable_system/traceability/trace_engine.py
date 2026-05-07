"""High-level traceability engine.

Persists per-frame inspection records, indexed by encoder pulse and absolute
meter, and exposes meter-window query for the UI's traceback view.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

from sqlalchemy import select

from cable_system.traceability.db import (
    Defect,
    Diameter,
    Frame,
    PrintRow,
    TraceDB,
    get_db,
)


@dataclass
class FrameRecordIn:
    pulse: int
    abs_meter: float
    image_path: Optional[str] = None
    # diameter
    diameter_um: float = 0.0
    fft_snr_db: Optional[float] = None
    bamboo_alarm: bool = False
    # defects: list of dicts
    defects: list[dict] = None
    # print
    print_text: Optional[str] = None
    print_meter: Optional[float] = None
    print_conf: Optional[float] = None
    print_layout_anomaly: bool = False
    print_note: Optional[str] = None


class TraceEngine:
    def __init__(self, db: Optional[TraceDB] = None) -> None:
        self.db = db or get_db()

    def write(self, rec: FrameRecordIn) -> int:
        with self.db.session() as s:
            f = Frame(
                pulse=rec.pulse,
                abs_meter=rec.abs_meter,
                ts=time.time(),
                image_path=rec.image_path,
            )
            s.add(f)
            s.flush()       # populate f.id

            s.add(Diameter(
                frame_id=f.id,
                value_um=rec.diameter_um,
                fft_snr_db=rec.fft_snr_db,
                bamboo_alarm=rec.bamboo_alarm,
            ))
            for d in rec.defects or []:
                s.add(Defect(
                    frame_id=f.id,
                    cls=d.get("cls", "unknown"),
                    x0=d.get("x0", 0),
                    y0=d.get("y0", 0),
                    x1=d.get("x1", 0),
                    y1=d.get("y1", 0),
                    severity=d.get("severity"),
                    long_um=d.get("long_um"),
                    conf=d.get("conf", 1.0),
                ))
            if rec.print_text is not None:
                s.add(PrintRow(
                    frame_id=f.id,
                    text=rec.print_text,
                    abs_meter=rec.print_meter or rec.abs_meter,
                    conf=rec.print_conf,
                    layout_anomaly=rec.print_layout_anomaly,
                    note=rec.print_note,
                ))
            return f.id

    def get_meter_window(self, start_m: float, end_m: float) -> dict:
        with self.db.session() as s:
            stmt = (
                select(Frame)
                .where(Frame.abs_meter >= start_m, Frame.abs_meter <= end_m)
                .order_by(Frame.abs_meter)
            )
            frames = s.scalars(stmt).all()
            out: list[dict] = []
            for f in frames:
                out.append({
                    "id": f.id,
                    "pulse": f.pulse,
                    "abs_meter": f.abs_meter,
                    "ts": f.ts,
                    "image_path": f.image_path,
                    "diameters": [
                        {
                            "value_um": d.value_um,
                            "fft_snr_db": d.fft_snr_db,
                            "bamboo_alarm": d.bamboo_alarm,
                        }
                        for d in f.diameters
                    ],
                    "defects": [
                        {
                            "cls": d.cls,
                            "bbox": [d.x0, d.y0, d.x1, d.y1],
                            "severity": d.severity,
                            "long_um": d.long_um,
                            "conf": d.conf,
                        }
                        for d in f.defects
                    ],
                    "prints": [
                        {
                            "text": p.text,
                            "abs_meter": p.abs_meter,
                            "conf": p.conf,
                            "layout_anomaly": p.layout_anomaly,
                            "note": p.note,
                        }
                        for p in f.prints
                    ],
                })
            return {"start_m": start_m, "end_m": end_m, "n": len(out), "frames": out}

    def stats(self) -> dict:
        with self.db.session() as s:
            n_frames = s.query(Frame).count()
            n_defects = s.query(Defect).count()
            n_bamboo = s.query(Diameter).filter(Diameter.bamboo_alarm.is_(True)).count()
            n_prints = s.query(PrintRow).count()
            n_layout = s.query(PrintRow).filter(PrintRow.layout_anomaly.is_(True)).count()
            last_meter = s.query(Frame.abs_meter).order_by(Frame.abs_meter.desc()).limit(1).scalar()
            return {
                "frames": n_frames,
                "defects": n_defects,
                "bamboo_alarms": n_bamboo,
                "prints": n_prints,
                "layout_anomalies": n_layout,
                "last_meter": float(last_meter) if last_meter is not None else 0.0,
            }
