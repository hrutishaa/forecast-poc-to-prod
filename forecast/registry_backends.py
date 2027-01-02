"""Registry backend selection: file (default) or optional MLflow.

FORECAST_REGISTRY wins over [registry] backend in config.toml. Unknown names raise.
The file backend is the existing artifacts/<series>/<version> layout and stays the
default so train, tests, Docker and the API keep working without mlflow installed.
"""
from __future__ import annotations

import os
import tomllib
from pathlib import Path

from . import registry
from .config import ROOT

BACKENDS = ("file", "mlflow")


def _config_backend(path: Path = ROOT / "config.toml") -> str | None:
    if not path.exists():
        return None
    with open(path, "rb") as fh:
        raw = tomllib.load(fh)
    value = (raw.get("registry") or {}).get("backend")
    return str(value).strip().lower() if value else None


def backend_name(config_path: Path | None = None) -> str:
    env = os.environ.get("FORECAST_REGISTRY", "").strip().lower()
    name = env or _config_backend(config_path or ROOT / "config.toml") or "file"
    if name not in BACKENDS:
        raise ValueError(f"unknown registry backend {name!r}; choose from {BACKENDS}")
    return name


def save_registered(model, series: str, version: str, metrics: dict, root: Path = registry.ARTIFACTS,
                    intervals: dict | None = None, horizon: int | None = None) -> None:
    if backend_name() == "mlflow":
        from .mlflow_registry import save as mlflow_save
        mlflow_save(model, series, version, metrics, intervals=intervals, horizon=horizon)
        return
    registry.save(model, series, version, metrics, root, intervals=intervals)


def load_registered(series: str, root: Path = registry.ARTIFACTS):
    if backend_name() == "mlflow":
        from .mlflow_registry import load_latest as mlflow_load
        return mlflow_load(series)
    return registry.load_latest(series, root)
