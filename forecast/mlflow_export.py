"""Copy the file registry into MLflow runs so past versions show up in the UI.

CLI:  python -m forecast.mlflow_export [--root artifacts] [--tracking-uri ./mlruns]
"""
from __future__ import annotations

import argparse
import json
import pickle
from dataclasses import replace
from pathlib import Path

from . import registry
from .config import load_config
from .data import load_series
from .intervals import calibrate, coverage
from .mlflow_registry import MISSING_MLFLOW, list_runs, save, tracking_uri
from .models import build_model


def _holdout_coverage(series: str, version: str, meta: dict) -> float | None:
    """Honest 12-month holdout coverage for a registered version, or None if it cannot be scored."""
    if "interval_coverage" in meta.get("metrics", {}):
        return float(meta["metrics"]["interval_coverage"])
    cfg = load_config()
    y = load_series(series)
    H = cfg.horizon
    if len(y) <= H + cfg.interval_origins:
        return None
    name = version.rsplit("-", 1)[0]
    mc = replace(cfg.model, name=name)
    train, test = y.iloc[:-H], y.iloc[-H:]
    pred = build_model(mc).fit(train).predict(H)
    calib = calibrate(train, lambda: build_model(mc), H, cfg.interval_level, cfg.interval_origins)
    band = calib.apply(pred)
    return coverage(test, band["lower"], band["upper"])


def export_registry(root: Path = registry.ARTIFACTS, tracking: str | None = None) -> list[dict]:
    """Log every artifacts/<series>/<version> directory as an MLflow run. LATEST becomes champion."""
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(f"file registry not found: {root}")
    exported = []
    for series_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        series = series_dir.name
        latest_path = series_dir / "LATEST"
        latest = latest_path.read_text().strip() if latest_path.exists() else None
        versions = sorted(p for p in series_dir.iterdir() if p.is_dir() and (p / "meta.json").exists())
        # Log older versions first so the LATEST champion tag is applied last.
        versions.sort(key=lambda p: (p.name == latest, p.name))
        for d in versions:
            meta = json.loads((d / "meta.json").read_text())
            with open(d / "model.pkl", "rb") as fh:
                model = pickle.load(fh)
            metrics = dict(meta.get("metrics") or {})
            cov = _holdout_coverage(series, meta["version"], meta)
            if cov is not None:
                metrics["interval_coverage"] = cov
            cfg = load_config()
            run_id = save(model, series, meta["version"], metrics, intervals=meta.get("intervals"),
                          tracking=tracking, horizon=cfg.horizon, champion=(meta["version"] == latest))
            exported.append({"series": series, "version": meta["version"], "run_id": run_id,
                             "champion": meta["version"] == latest})
    return exported


def main(argv=None):
    p = argparse.ArgumentParser(description="Export the file registry into MLflow tracking runs")
    p.add_argument("--root", default=str(registry.ARTIFACTS), help="file registry root (default: artifacts/)")
    p.add_argument("--tracking-uri", default=None, help="MLflow tracking URI (default: MLFLOW_TRACKING_URI or ./mlruns)")
    a = p.parse_args(argv)
    try:
        rows = export_registry(Path(a.root), tracking=a.tracking_uri)
    except ImportError as exc:
        raise SystemExit(str(exc) or MISSING_MLFLOW) from exc
    uri = tracking_uri(a.tracking_uri)
    print(f"exported {len(rows)} version(s) to {uri}")
    for row in rows:
        tag = " champion" if row["champion"] else ""
        print(f"  {row['series']}/{row['version']} -> {row['run_id']}{tag}")
    print(f"{len(list_runs(a.tracking_uri))} run(s) now in experiment")


if __name__ == "__main__":
    main()
