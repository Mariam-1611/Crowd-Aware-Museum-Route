"""Phase 2 configuration (configs/phase2.yml). Phase 1 configs are reused unchanged."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from gemrl.config import CONFIG_DIR


@dataclass
class Phase2Config:
    load_stages: tuple[int, ...] = (5000, 9500, 14000, 19000)
    reference_daily_visitors: int = 19000
    adoption: float = 0.30
    adoption_train_range: tuple[float, float] = (0.10, 0.50)
    compliance: float = 0.30
    compliance_train_range: tuple[float, float] = (0.20, 1.00)
    agent_scale: int = 10
    routed_half_life_min: float = 15.0
    arrival_jitter_min: float = 15.0
    overcrowded_threshold: float = 0.90
    metric_sample_every_min: float = 5.0
    capacity_scale: float = 1.0


def load_phase2_config(path: str | Path | None = None) -> Phase2Config:
    p = Path(path) if path else CONFIG_DIR / "phase2.yml"
    d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    base = Phase2Config()
    return Phase2Config(
        load_stages=tuple(int(x) for x in d.get("load_stages", base.load_stages)),
        reference_daily_visitors=int(d.get("reference_daily_visitors", base.reference_daily_visitors)),
        adoption=float(d.get("adoption", base.adoption)),
        adoption_train_range=tuple(float(x) for x in d.get("adoption_train_range", base.adoption_train_range)),
        compliance=float(d.get("compliance", base.compliance)),
        compliance_train_range=tuple(float(x) for x in d.get("compliance_train_range", base.compliance_train_range)),
        agent_scale=int(d.get("agent_scale", base.agent_scale)),
        routed_half_life_min=float(d.get("routed_half_life_min", base.routed_half_life_min)),
        arrival_jitter_min=float(d.get("arrival_jitter_min", base.arrival_jitter_min)),
        overcrowded_threshold=float(d.get("overcrowded_threshold", base.overcrowded_threshold)),
        metric_sample_every_min=float(d.get("metric_sample_every_min", base.metric_sample_every_min)),
        capacity_scale=float(d.get("capacity_scale", base.capacity_scale)),
    )
