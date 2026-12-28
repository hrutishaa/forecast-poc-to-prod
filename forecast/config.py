from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import dataclass, field, asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class ModelConfig:
    name: str = "gbm_lags"
    season_length: int = 12
    lags: tuple[int, ...] = (1, 2, 3, 6, 12)
    rolling_windows: tuple[int, ...] = (3, 12)
    n_estimators: int = 300
    learning_rate: float = 0.05
    max_depth: int = 3
    random_state: int = 42

    def version_hash(self) -> str:
        """Short, deterministic hash: same config -> same model version id."""
        blob = json.dumps(asdict(self), sort_keys=True).encode()
        return hashlib.sha256(blob).hexdigest()[:10]


@dataclass(frozen=True)
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    folds: int = 3
    horizon: int = 12
    max_horizon: int = 24
    interval_level: float = 0.8
    interval_origins: int = 12
    candidates: tuple[str, ...] = ("seasonal_naive", "gbm_lags", "ets_simple", "ets_holt", "ets_holt_damped",
                                   "ets_hw_add", "ets_hw_mul")
    selection_metric: str = "mape"
    retrain_min_relative_improvement: float = 0.02
    retrain_min_coverage: float = 0.50
    retrain_max_coverage_drop: float = 0.15


def load_config(path: str | Path = ROOT / "config.toml") -> Config:
    with open(path, "rb") as fh:
        raw = tomllib.load(fh)
    m = raw.get("model", {})
    for k in ("lags", "rolling_windows"):
        if k in m:
            m[k] = tuple(m[k])
    bt, sv, iv = raw.get("backtest", {}), raw.get("serving", {}), raw.get("intervals", {})
    sel = raw.get("selection", {})
    rt = raw.get("retrain", {})
    return Config(model=ModelConfig(**m), folds=bt.get("folds", 3), horizon=bt.get("horizon", 12),
                  max_horizon=sv.get("max_horizon", 24), interval_level=iv.get("level", 0.8),
                  interval_origins=iv.get("n_origins", 12),
                  candidates=tuple(sel.get("candidates", Config.candidates)),
                  selection_metric=sel.get("metric", "mape"),
                  retrain_min_relative_improvement=rt.get("min_relative_improvement", 0.02),
                  retrain_min_coverage=rt.get("min_coverage", 0.50),
                  retrain_max_coverage_drop=rt.get("max_coverage_drop", 0.15))
