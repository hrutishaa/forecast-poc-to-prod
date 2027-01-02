"""Train pipeline: python -m forecast.train [--series retail_sales] [--model auto|ets_hw_add|...]"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace

from . import registry
from .backtest import backtest
from .config import load_config
from .data import SERIES, load_series
from .intervals import calibrate, coverage
from .models import CANDIDATES, build_model
from .registry_backends import backend_name, save_registered
from .selection import select_model
from .validation import check_series


def holdout_interval_coverage(y, mc, cfg) -> float:
    """Share of the last `horizon` months that fell inside an 80% band calibrated on earlier data only."""
    H = cfg.horizon
    train, test = y.iloc[:-H], y.iloc[-H:]
    pred = build_model(mc).fit(train).predict(H)
    calib = calibrate(train, lambda: build_model(mc), H, cfg.interval_level, cfg.interval_origins)
    band = calib.apply(pred)
    return coverage(test, band["lower"], band["upper"])


def resolve_model(y, cfg, model: str | None = None):
    """Return (ModelConfig to ship, selection report or None). 'auto' = lowest backtest error wins."""
    name = model or cfg.model.name
    if name == "auto":
        sel = select_model(y, cfg)
        return replace(cfg.model, name=sel["winner"]), sel
    return replace(cfg.model, name=name), None


def train(series: str, cfg=None, root=registry.ARTIFACTS, model: str | None = None) -> dict:
    cfg = cfg or load_config()
    y = load_series(series)
    quality = check_series(y, series, season_length=cfg.model.season_length)  # bad data stops here, with dates
    mc, sel = resolve_model(y, cfg, model)
    model_bt = backtest(y, lambda: build_model(mc), cfg.horizon, cfg.folds)
    base_bt = backtest(y, lambda: build_model(replace(cfg.model, name="seasonal_naive")), cfg.horizon, cfg.folds)
    metrics = {"model": model_bt, "baseline": base_bt,
               "beats_baseline": model_bt["mape"] < base_bt["mape"], "data_quality": quality.to_dict()}
    if sel is not None:
        metrics["selection"] = sel
    fitted = build_model(mc).fit(y)
    version = f"{mc.name}-{mc.version_hash()}"
    calib = calibrate(y, lambda: build_model(mc), cfg.max_horizon, cfg.interval_level, cfg.interval_origins)
    if backend_name() == "mlflow":
        metrics["interval_coverage"] = holdout_interval_coverage(y, mc, cfg)
    save_registered(fitted, series, version, metrics, root, intervals=calib.to_dict(), horizon=cfg.horizon)
    return {"series": series, "model_name": mc.name, "version": version, **metrics, "intervals": calib.to_dict()}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--series", choices=sorted(SERIES), default=None, help="default: all")
    p.add_argument("--model", choices=("auto", *CANDIDATES), default=None, help="default: [model] name in config.toml")
    a = p.parse_args(argv)
    for s in [a.series] if a.series else sorted(SERIES):
        r = train(s, model=a.model)
        print(json.dumps({k: r[k] for k in ("series", "model_name", "version", "beats_baseline")} |
                         {"mape": round(r["model"]["mape"], 2), "smape": round(r["model"]["smape"], 2),
                          "baseline_mape": round(r["baseline"]["mape"], 2)}))


if __name__ == "__main__":
    main()
