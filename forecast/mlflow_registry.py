"""Optional MLflow registry backend. Imported only when FORECAST_REGISTRY=mlflow.

The core package never imports mlflow at module load: `pip install .` stays enough
for train, tests, Docker and the API. Selecting this backend without the extra
raises a clear ImportError that names the install command.

MLflow 3 put the classic ./mlruns file store in maintenance mode. We still default
to that path (as a local, zero-server store) and set MLFLOW_ALLOW_FILE_STORE=true
when the tracking URI is a filesystem location. Point MLFLOW_TRACKING_URI at
sqlite:///mlflow.db or a tracking server if you want the database backend.
"""
from __future__ import annotations

import json
import os
import pickle
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import unquote, urlparse

from .config import ROOT

EXPERIMENT = "forecast-poc-to-prod"
MISSING_MLFLOW = (
    "FORECAST_REGISTRY=mlflow needs the optional mlflow extra, which is not installed. "
    "Install it with: pip install '.[mlflow]'  (or pip install -r requirements-mlflow.txt)"
)


def _require_mlflow():
    try:
        import mlflow
    except ImportError as exc:
        raise ImportError(MISSING_MLFLOW) from exc
    return mlflow


def tracking_uri(uri: str | None = None) -> str:
    """Resolve the tracking URI. Default is a local ./mlruns directory next to the repo root."""
    raw = (uri if uri is not None else os.environ.get("MLFLOW_TRACKING_URI", "")).strip()
    if not raw:
        raw = str(ROOT / "mlruns")
    if "://" not in raw:
        return Path(raw).expanduser().resolve().as_uri()
    return raw


def _is_filesystem_uri(uri: str) -> bool:
    return uri.startswith("file:") or "://" not in uri


def configure(uri: str | None = None):
    """Import mlflow, point it at the tracking URI, and return the module."""
    mlflow = _require_mlflow()
    resolved = tracking_uri(uri)
    if _is_filesystem_uri(resolved):
        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    mlflow.set_tracking_uri(resolved)
    return mlflow


def _experiment_id(mlflow) -> str:
    exp = mlflow.get_experiment_by_name(EXPERIMENT)
    if exp is None:
        return mlflow.create_experiment(EXPERIMENT)
    return exp.experiment_id


def _config_hash(version: str) -> str:
    return version.rsplit("-", 1)[-1]


def _model_name(version: str, metrics: dict) -> str:
    sel = metrics.get("selection") or {}
    if sel.get("winner"):
        return str(sel["winner"])
    return version.rsplit("-", 1)[0]


def _coverage(metrics: dict) -> float | None:
    if "interval_coverage" in metrics:
        return float(metrics["interval_coverage"])
    return None


def _untag_champions(client, experiment_id: str, series: str) -> None:
    runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string=f"tags.series = '{series}' and tags.champion = 'true'",
    )
    for run in runs:
        client.set_tag(run.info.run_id, "champion", "false")


def save(model, series: str, version: str, metrics: dict, intervals: dict | None = None,
         tracking: str | None = None, horizon: int | None = None, champion: bool = True) -> str:
    """Log one training run and, by default, mark it as the series champion. Returns the run id."""
    mlflow = configure(tracking)
    client = mlflow.tracking.MlflowClient()
    experiment_id = _experiment_id(mlflow)
    if champion:
        _untag_champions(client, experiment_id, series)

    model_metrics = metrics.get("model") or {}
    params = {
        "series": series,
        "model_name": _model_name(version, metrics),
        "config_hash": _config_hash(version),
        "version": version,
    }
    if horizon is not None:
        params["horizon"] = str(horizon)
    tags = {
        "series": series,
        "version": version,
        "model_name": params["model_name"],
        "champion": "true" if champion else "false",
        "beats_baseline": str(bool(metrics.get("beats_baseline"))).lower(),
        "registry_backend": "mlflow",
    }
    log_metrics = {}
    for key in ("mape", "smape", "rmse"):
        if key in model_metrics:
            log_metrics[f"backtest_{key}"] = float(model_metrics[key])
    baseline = metrics.get("baseline") or {}
    if "mape" in baseline:
        log_metrics["baseline_mape"] = float(baseline["mape"])
    cov = _coverage(metrics)
    if cov is not None:
        log_metrics["interval_coverage"] = cov

    meta = {"series": series, "version": version, "metrics": metrics,
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if intervals is not None:
        meta["intervals"] = intervals

    with mlflow.start_run(experiment_id=experiment_id, run_name=f"{series}/{version}") as run:
        mlflow.log_params(params)
        if log_metrics:
            mlflow.log_metrics(log_metrics)
        mlflow.set_tags(tags)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            with open(d / "model.pkl", "wb") as fh:
                pickle.dump(model, fh)
            (d / "meta.json").write_text(json.dumps(meta, indent=2))
            mlflow.log_artifact(str(d / "model.pkl"), artifact_path="registry")
            mlflow.log_artifact(str(d / "meta.json"), artifact_path="registry")
            selection = metrics.get("selection")
            if selection is not None:
                (d / "leaderboard.json").write_text(json.dumps(selection, indent=2))
                mlflow.log_artifact(str(d / "leaderboard.json"), artifact_path="registry")
        return run.info.run_id


def _champion_run(client, experiment_id: str, series: str):
    runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string=f"tags.series = '{series}' and tags.champion = 'true'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if runs:
        return runs[0]
    # Fallback: newest finished run for the series (export of an older registry, or a missing tag).
    runs = client.search_runs(
        experiment_ids=[experiment_id],
        filter_string=f"tags.series = '{series}'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    return runs[0] if runs else None


def load_latest(series: str, tracking: str | None = None):
    """Load the champion model and metadata for `series` from MLflow.

    Only load artifacts you produced yourself: pickle is not safe for untrusted files."""
    mlflow = configure(tracking)
    client = mlflow.tracking.MlflowClient()
    experiment_id = _experiment_id(mlflow)
    run = _champion_run(client, experiment_id, series)
    if run is None:
        raise FileNotFoundError(f"no MLflow champion run for series {series!r} at {tracking_uri(tracking)}")
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(client.download_artifacts(run.info.run_id, "registry", tmp))
        with open(local / "model.pkl", "rb") as fh:
            model = pickle.load(fh)
        meta = json.loads((local / "meta.json").read_text())
    return model, meta


def list_runs(tracking: str | None = None) -> list[dict]:
    """Return logged runs as plain dicts (used by the demo export and the export CLI)."""
    mlflow = configure(tracking)
    client = mlflow.tracking.MlflowClient()
    experiment_id = _experiment_id(mlflow)
    rows = []
    for run in client.search_runs(experiment_ids=[experiment_id], order_by=["attributes.start_time ASC"]):
        tags, params, metrics = run.data.tags, run.data.params, run.data.metrics
        rows.append({
            "run_id": run.info.run_id,
            "run_name": tags.get("mlflow.runName", ""),
            "series": tags.get("series") or params.get("series"),
            "model_name": tags.get("model_name") or params.get("model_name"),
            "version": tags.get("version") or params.get("version"),
            "config_hash": params.get("config_hash"),
            "horizon": int(params["horizon"]) if params.get("horizon") else None,
            "champion": tags.get("champion") == "true",
            "beats_baseline": tags.get("beats_baseline") == "true",
            "backtest_mape": metrics.get("backtest_mape"),
            "backtest_smape": metrics.get("backtest_smape"),
            "backtest_rmse": metrics.get("backtest_rmse"),
            "baseline_mape": metrics.get("baseline_mape"),
            "interval_coverage": metrics.get("interval_coverage"),
            "start_time": run.info.start_time,
        })
    return rows


def filesystem_path(uri: str | None = None) -> Path | None:
    """Local path for a file-store URI, or None for sqlite/http tracking servers."""
    resolved = tracking_uri(uri)
    if resolved.startswith("file:"):
        return Path(unquote(urlparse(resolved).path))
    return None
