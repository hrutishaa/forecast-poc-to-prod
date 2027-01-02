import json

import pytest

mlflow = pytest.importorskip("mlflow")

from forecast.api import get_model
from forecast.mlflow_export import export_registry
from forecast.mlflow_registry import list_runs, load_latest
from forecast.train import train
from forecast import registry


@pytest.fixture
def mlflow_env(tmp_path, monkeypatch):
    tracking = tmp_path / "mlruns"
    monkeypatch.setenv("FORECAST_REGISTRY", "mlflow")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", str(tracking))
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    monkeypatch.setenv("MLFLOW_DISABLE_AGENT_HINT", "1")
    mlflow.set_tracking_uri(tracking.resolve().as_uri())
    get_model.cache_clear()
    yield tracking
    get_model.cache_clear()


def test_mlflow_train_logs_params_metrics_and_artifacts(mlflow_env, tmp_path):
    r = train("energy_demand", root=tmp_path, model="ets_simple")
    assert not (tmp_path / "energy_demand").exists()  # mlflow backend does not write the file registry
    runs = list_runs(str(mlflow_env))
    assert len(runs) == 1
    row = runs[0]
    assert row["series"] == "energy_demand"
    assert row["model_name"] == "ets_simple"
    assert row["version"] == r["version"]
    assert row["config_hash"] == r["version"].rsplit("-", 1)[1]
    assert row["horizon"] == 12
    assert row["champion"] is True
    assert row["backtest_mape"] == pytest.approx(r["model"]["mape"])
    assert row["backtest_smape"] == pytest.approx(r["model"]["smape"])
    assert row["backtest_rmse"] == pytest.approx(r["model"]["rmse"])
    assert 0.0 <= row["interval_coverage"] <= 1.0

    client = mlflow.tracking.MlflowClient()
    arts = {a.path for a in client.list_artifacts(row["run_id"], "registry")}
    assert "registry/model.pkl" in arts and "registry/meta.json" in arts


def test_mlflow_champion_load_and_forecast(mlflow_env, tmp_path):
    r = train("retail_sales", root=tmp_path)
    model, meta = load_latest("retail_sales", tracking=str(mlflow_env))
    assert meta["version"] == r["version"]
    assert "leaderboard" in meta["metrics"]["selection"]
    assert len(model.predict(4)) == 4

    fitted, name, version, calib = get_model("retail_sales", "auto")
    assert name == r["model_name"] and version == r["version"]
    assert calib.level == 0.8
    assert len(fitted.predict(3)) == 3


def test_second_train_moves_the_champion_tag(mlflow_env, tmp_path):
    first = train("energy_demand", root=tmp_path, model="seasonal_naive")
    second = train("energy_demand", root=tmp_path, model="ets_simple")
    runs = {row["version"]: row for row in list_runs(str(mlflow_env))}
    assert runs[first["version"]]["champion"] is False
    assert runs[second["version"]]["champion"] is True
    _, meta = load_latest("energy_demand", tracking=str(mlflow_env))
    assert meta["version"] == second["version"]


def test_export_file_registry_into_mlflow(mlflow_env, tmp_path, monkeypatch):
    file_root = tmp_path / "artifacts"
    monkeypatch.delenv("FORECAST_REGISTRY", raising=False)
    trained = train("energy_demand", root=file_root, model="ets_holt")
    monkeypatch.setenv("FORECAST_REGISTRY", "mlflow")
    exported = export_registry(file_root, tracking=str(mlflow_env))
    assert len(exported) == 1 and exported[0]["champion"] is True
    model, meta = load_latest("energy_demand", tracking=str(mlflow_env))
    assert meta["version"] == trained["version"]
    assert len(model.predict(2)) == 2
    leaderboard = json.loads((file_root / "energy_demand" / trained["version"] / "meta.json").read_text())
    assert leaderboard["version"] == trained["version"]
    # File registry is left untouched by the export.
    assert registry.load_latest("energy_demand", root=file_root)[1]["version"] == trained["version"]
