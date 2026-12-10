"""Configuration dataclasses and YAML loaders for the GEM simulator."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"
VISITOR_TYPES = ("solo", "couple", "family", "elderly")


@dataclass(frozen=True)
class VisitorTypeConfig:
    name: str
    share: float
    walk_multiplier: float
    fatigue_multiplier: float
    p_limited_mobility: float
    interest_boost: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class ScenarioConfig:
    name: str
    opening_window: float
    daily_visitors: int
    tour_group_share: float
    outdoor_fatigue_factor: float


@dataclass(frozen=True)
class TourRouteConfig:
    weight: float
    nodes: tuple[str, ...]


@dataclass
class EnvConfig:
    # visitor & accessibility
    budget_range: tuple[float, float] = (60.0, 180.0)
    compliance: float = 1.0
    tutankhamun_priority_prob: float = 0.85
    tutankhamun_interest_range: tuple[float, float] = (0.8, 1.0)
    base_interest_range: tuple[float, float] = (0.1, 1.0)
    p_limited_mobility: float = 0.10
    limited_mobility_walk_multiplier: float = 1.30
    visitor_types: dict[str, VisitorTypeConfig] = field(default_factory=dict)
    # fatigue & rest
    fatigue_per_walk_min: float = 0.004
    fatigue_per_dwell_min: float = 0.001
    outdoor_fatigue_factor: float = 1.5
    rest_minutes: tuple[float, float] = (15.0, 20.0)
    rest_fatigue_drop: float = 0.35
    max_rests: int = 2
    # scenario & crowd
    scenario: str = "peak_season"
    opening_window: float = 540.0
    daily_visitors: int = 5000
    tour_group_share: float = 0.35
    scenarios: dict[str, ScenarioConfig] = field(default_factory=dict)
    crowd_sharpness: float = 3.0
    default_max_wait: float = 15.0
    default_capacity: float = 300.0
    node_noise_sd: float = 0.04
    node_capacity: dict[str, float] = field(default_factory=dict)
    max_wait: dict[str, float] = field(default_factory=dict)
    base_popularity: dict[str, float] = field(default_factory=dict)
    # timed-entry & tour groups
    timed_entry_interval: float = 60.0
    timed_entry_last_slot_before_close: float = 90.0
    timed_entry_tut_prob: float = 0.85
    tour_group_windows: tuple[tuple[float, float], ...] = ((30.0, 120.0), (240.0, 330.0))
    tour_group_size_range: tuple[int, int] = (15, 40)
    tour_group_dwell_scale: float = 0.80
    tour_routes: tuple[TourRouteConfig, ...] = ()
    # reward
    w_enjoyment: float = 1.0
    w_wait: float = 0.5
    wait_tau: float = 30.0
    move_cost_per_min: float = 0.01
    revisit_factor: float = 0.3
    illegal_penalty: float = -0.1
    min_viable_visit: float = 15.0
    exit_bonus: float = 0.3
    early_exit_penalty: float = 0.2
    cannot_return_penalty: float = 0.3
    stranded_penalty: float = 1.0

    def apply_scenario(self, scenario_name: str) -> None:
        if scenario_name not in self.scenarios:
            raise ValueError(f"Unknown scenario {scenario_name!r}; expected one of {sorted(self.scenarios)}")
        sc = self.scenarios[scenario_name]
        self.scenario = sc.name
        self.opening_window = sc.opening_window
        self.daily_visitors = sc.daily_visitors
        self.tour_group_share = sc.tour_group_share
        self.outdoor_fatigue_factor = sc.outdoor_fatigue_factor


def _read_yaml(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return data


def load_env_config(
    visitors_path: str | Path | None = None,
    crowd_path: str | Path | None = None,
    reward_path: str | Path | None = None,
    scenario: str | None = None,
) -> EnvConfig:
    """Load EnvConfig from configs/{visitors,crowd,reward}.yml."""
    v = _read_yaml(Path(visitors_path) if visitors_path else CONFIG_DIR / "visitors.yml")
    c = _read_yaml(Path(crowd_path) if crowd_path else CONFIG_DIR / "crowd.yml")
    r = _read_yaml(Path(reward_path) if reward_path else CONFIG_DIR / "reward.yml")

    visitor_types = {
        name: VisitorTypeConfig(
            name=name,
            share=float(spec["share"]),
            walk_multiplier=float(spec["walk_multiplier"]),
            fatigue_multiplier=float(spec["fatigue_multiplier"]),
            p_limited_mobility=float(spec["p_limited_mobility"]),
            interest_boost={k: float(val) for k, val in spec.get("interest_boost", {}).items()},
        )
        for name, spec in v["visitor_types"].items()
    }

    scenarios = {
        name: ScenarioConfig(
            name=name,
            opening_window=float(spec["opening_window"]),
            daily_visitors=int(spec["daily_visitors"]),
            tour_group_share=float(spec["tour_group_share"]),
            outdoor_fatigue_factor=float(spec["outdoor_fatigue_factor"]),
        )
        for name, spec in c["scenarios"].items()
    }

    active_name = scenario or c.get("active_scenario", "peak_season")
    if active_name not in scenarios:
        raise ValueError(f"Unknown scenario {active_name!r}; expected one of {sorted(scenarios)}")
    active = scenarios[active_name]

    tg = c["tour_groups"]
    te = c["timed_entry"]
    fat = v["fatigue"]
    mob = v["limited_mobility"]

    tour_routes = tuple(
        TourRouteConfig(weight=float(rt["weight"]), nodes=tuple(rt["nodes"]))
        for rt in tg["routes"]
    )

    return EnvConfig(
        budget_range=(float(v["budget_range"][0]), float(v["budget_range"][1])),
        compliance=float(v["compliance"]),
        tutankhamun_priority_prob=float(v["tutankhamun_priority_prob"]),
        tutankhamun_interest_range=(float(v["tutankhamun_interest_range"][0]), float(v["tutankhamun_interest_range"][1])),
        base_interest_range=(float(v["base_interest_range"][0]), float(v["base_interest_range"][1])),
        p_limited_mobility=float(mob["p_default"]),
        limited_mobility_walk_multiplier=float(mob["walk_multiplier"]),
        visitor_types=visitor_types,
        fatigue_per_walk_min=float(fat["per_walk_min"]),
        fatigue_per_dwell_min=float(fat["per_dwell_min"]),
        outdoor_fatigue_factor=active.outdoor_fatigue_factor,
        rest_minutes=(float(fat["rest_minutes"][0]), float(fat["rest_minutes"][1])),
        rest_fatigue_drop=float(fat["rest_fatigue_drop"]),
        max_rests=int(fat["max_rests"]),
        scenario=active.name,
        opening_window=active.opening_window,
        daily_visitors=active.daily_visitors,
        tour_group_share=active.tour_group_share,
        scenarios=scenarios,
        crowd_sharpness=float(c["crowd_sharpness"]),
        default_max_wait=float(c["default_max_wait"]),
        default_capacity=float(c["default_capacity"]),
        node_noise_sd=float(c["node_noise_sd"]),
        node_capacity={k: float(val) for k, val in c["node_capacity"].items()},
        max_wait={k: float(val) for k, val in c["max_wait"].items()},
        base_popularity={k: float(val) for k, val in c["base_popularity"].items()},
        timed_entry_interval=float(te["slot_interval_minutes"]),
        timed_entry_last_slot_before_close=float(te["last_slot_before_close"]),
        timed_entry_tut_prob=float(te["tutankhamun_visit_prob"]),
        tour_group_windows=tuple((float(w[0]), float(w[1])) for w in tg["windows_minutes"]),
        tour_group_size_range=(int(tg["group_size_range"][0]), int(tg["group_size_range"][1])),
        tour_group_dwell_scale=float(tg["dwell_scale"]),
        tour_routes=tour_routes,
        w_enjoyment=float(r["w_enjoyment"]),
        w_wait=float(r["w_wait"]),
        wait_tau=float(r["wait_tau"]),
        move_cost_per_min=float(r["move_cost_per_min"]),
        revisit_factor=float(r["revisit_factor"]),
        illegal_penalty=float(r["illegal_penalty"]),
        min_viable_visit=float(r["min_viable_visit"]),
        exit_bonus=float(r["exit_bonus"]),
        early_exit_penalty=float(r["early_exit_penalty"]),
        cannot_return_penalty=float(r["cannot_return_penalty"]),
        stranded_penalty=float(r["stranded_penalty"]),
    )
