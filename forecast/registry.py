"""Minimal model registry: artifacts/<series>/<version>/{model.pkl, meta.json}.

version = hash of the model config, so a retrain with identical config is idempotent and
any config change produces a new, side-by-side version (easy rollback)."""
from __future__ import annotations

import json
import pickle
from datetime import datetime, timezone
from pathlib import Path

from .config import ROOT

ARTIFACTS = ROOT / "artifacts"


def save(model, series: str, version: str, metrics: dict, root: Path = ARTIFACTS, intervals: dict | None = None,
         update_latest: bool = True) -> Path:
    d = root / series / version
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "model.pkl", "wb") as fh:
        pickle.dump(model, fh)
    meta = {"series": series, "version": version, "metrics": metrics,
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if intervals is not None:
        meta["intervals"] = intervals
    (d / "meta.json").write_text(json.dumps(meta, indent=2))
    if update_latest:
        (root / series / "LATEST").write_text(version)
    return d


def _read_pointer(series: str, name: str, root: Path) -> str | None:
    path = root / series / name
    if not path.exists():
        return None
    value = path.read_text().strip()
    return value or None


def champion_version(series: str, root: Path = ARTIFACTS) -> str | None:
    """Production pointer. CHAMPION wins; LATEST is the fallback for registries trained before champions existed."""
    return _read_pointer(series, "CHAMPION", root) or _read_pointer(series, "LATEST", root)


def set_champion(series: str, version: str, root: Path = ARTIFACTS) -> None:
    """Point production at `version`. Also writes LATEST so older loaders keep working."""
    d = root / series
    d.mkdir(parents=True, exist_ok=True)
    (d / "CHAMPION").write_text(version)
    (d / "LATEST").write_text(version)


def load_version(series: str, version: str, root: Path = ARTIFACTS):
    """Only load artifacts you produced yourself: pickle is not safe for untrusted files."""
    d = root / series / version
    with open(d / "model.pkl", "rb") as fh:
        model = pickle.load(fh)
    return model, json.loads((d / "meta.json").read_text())


def load_latest(series: str, root: Path = ARTIFACTS):
    """Load the champion if one is set, otherwise LATEST. Pickle is not safe for untrusted files."""
    version = champion_version(series, root)
    if version is None:
        raise FileNotFoundError(f"no registered model for {series!r} under {root}")
    return load_version(series, version, root)
