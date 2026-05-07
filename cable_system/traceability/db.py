"""SQLAlchemy + SQLite tables for traceability time-series.

Schema mirrors the data binding model in the thesis:
- frames(id, pulse, abs_meter, ts, image_path)
- diameters(frame_id, value_um, fft_snr_db, bamboo_alarm)
- defects(frame_id, cls, x0, y0, x1, y1, severity, conf)
- prints(frame_id, text, conf, layout_anomaly, abs_meter)

Encoder pulse count is the primary spatial key.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterator, Optional

from sqlalchemy import (
    Boolean,
    Column,
    Float,
    ForeignKey,
    Integer,
    String,
    create_engine,
    Index,
)
from sqlalchemy.orm import DeclarativeBase, Session, relationship, sessionmaker

from cable_system.config import CFG


class Base(DeclarativeBase):
    pass


class Frame(Base):
    __tablename__ = "frames"
    id = Column(Integer, primary_key=True)
    pulse = Column(Integer, index=True, nullable=False)
    abs_meter = Column(Float, index=True, nullable=False)
    ts = Column(Float, nullable=False)         # unix ts seconds
    image_path = Column(String(256), nullable=True)
    diameters = relationship("Diameter", backref="frame", cascade="all, delete")
    defects = relationship("Defect", backref="frame", cascade="all, delete")
    prints = relationship("PrintRow", backref="frame", cascade="all, delete")


class Diameter(Base):
    __tablename__ = "diameters"
    id = Column(Integer, primary_key=True)
    frame_id = Column(Integer, ForeignKey("frames.id"), index=True, nullable=False)
    value_um = Column(Float, nullable=False)
    fft_snr_db = Column(Float, nullable=True)
    bamboo_alarm = Column(Boolean, default=False)


class Defect(Base):
    __tablename__ = "defects"
    id = Column(Integer, primary_key=True)
    frame_id = Column(Integer, ForeignKey("frames.id"), index=True, nullable=False)
    cls = Column(String(16), nullable=False)
    x0 = Column(Integer)
    y0 = Column(Integer)
    x1 = Column(Integer)
    y1 = Column(Integer)
    severity = Column(Float, nullable=True)
    long_um = Column(Float, nullable=True)
    conf = Column(Float, nullable=True)


class PrintRow(Base):
    __tablename__ = "prints"
    id = Column(Integer, primary_key=True)
    frame_id = Column(Integer, ForeignKey("frames.id"), index=True, nullable=False)
    text = Column(String(64), nullable=False)
    abs_meter = Column(Float, nullable=False)
    conf = Column(Float, nullable=True)
    layout_anomaly = Column(Boolean, default=False)
    note = Column(String(64), nullable=True)


Index("ix_frame_meter_pulse", Frame.abs_meter, Frame.pulse)


class TraceDB:
    def __init__(self, url: Optional[str] = None) -> None:
        self.url = url or CFG.trace.db_url
        Path(self.url.replace("sqlite:///", "")).parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(self.url, future=True, echo=False)
        Base.metadata.create_all(self.engine)
        self.SessionLocal = sessionmaker(bind=self.engine, expire_on_commit=False)

    @contextmanager
    def session(self) -> Iterator[Session]:
        s = self.SessionLocal()
        try:
            yield s
            s.commit()
        except Exception:
            s.rollback()
            raise
        finally:
            s.close()

    def reset(self) -> None:
        Base.metadata.drop_all(self.engine)
        Base.metadata.create_all(self.engine)


_GLOBAL_DB: Optional[TraceDB] = None


def get_db() -> TraceDB:
    global _GLOBAL_DB
    if _GLOBAL_DB is None:
        _GLOBAL_DB = TraceDB()
    return _GLOBAL_DB
