"""Train with the MLflow backend and write the precomputed run table for the live demo.

Needs the optional extra: pip install '.[mlflow]'
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(out: Path = ROOT / "docs" / "mlflow.json") -> dict:
    os.environ["FORECAST_REGISTRY"] = "mlflow"
    os.environ["MLFLOW_ALLOW_FILE_STORE"] = "true"
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    from forecast.data import SERIES
    from forecast.mlflow_registry import list_runs
    from forecast.train import train

    with tempfile.TemporaryDirectory() as tmp:
        tracking = str(Path(tmp) / "mlruns")
        os.environ["MLFLOW_TRACKING_URI"] = tracking
        for series in sorted(SERIES):
            train(series)
        rows = list_runs(tracking)
    payload = {
        "experiment": "forecast-poc-to-prod",
        "tracking": "local ./mlruns file store",
        "runs": [{k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()
                  if k not in ("run_id", "start_time")} for row in rows],
    }
    out.write_text(json.dumps(payload, indent=2) + "\n")
    return payload


if __name__ == "__main__":
    p = main()
    print(f"wrote docs/mlflow.json with {len(p['runs'])} run(s)")
    for row in p["runs"]:
        print(f"  {row['series']}: {row['model_name']} MAPE {row['backtest_mape']:.2f}% "
              f"coverage {row['interval_coverage']:.2f}")
