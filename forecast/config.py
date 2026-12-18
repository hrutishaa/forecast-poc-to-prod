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
    drift_mape_ratio_warning: float = 1.5
    drift_mape_ratio_alert: float = 2.0
    drift_rmse_ratio_warning: float = 1.5
    drift_rmse_ratio_alert: float = 2.0
    drift_bias_warning: float = 0.10
    drift_coverage_warning: float = 0.65
    drift_coverage_alert: float = 0.50


def load_config(path: str | Path = ROOT / "config.toml") -> Config:
    with open(path, "rb") as fh:
        raw = tomllib.load(fh)
    m = raw.get("model", {})
    for k in ("lags", "rolling_windows"):
        if k in m:
            m[k] = tuple(m[k])
    bt, sv, iv = raw.get("backtest", {}), raw.get("serving", {}), raw.get("intervals", {})
    sel = raw.get("selection", {})
    dr = raw.get("drift", {})
    return Config(model=ModelConfig(**m), folds=bt.get("folds", 3), horizon=bt.get("horizon", 12),
                  max_horizon=sv.get("max_horizon", 24), interval_level=iv.get("level", 0.8),
                  interval_origins=iv.get("n_origins", 12),
                  candidates=tuple(sel.get("candidates", Config.candidates)),
                  selection_metric=sel.get("metric", "mape"),
                  drift_mape_ratio_warning=dr.get("mape_ratio_warning", 1.5),
                  drift_mape_ratio_alert=dr.get("mape_ratio_alert", 2.0),
                  drift_rmse_ratio_warning=dr.get("rmse_ratio_warning", 1.5),
                  drift_rmse_ratio_alert=dr.get("rmse_ratio_alert", 2.0),
                  drift_bias_warning=dr.get("bias_warning", 0.10),
                  drift_coverage_warning=dr.get("coverage_warning", 0.65),
                  drift_coverage_alert=dr.get("coverage_alert", 0.50))
