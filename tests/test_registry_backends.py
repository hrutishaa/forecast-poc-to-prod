import sys

import pytest

from forecast import registry
from forecast.registry_backends import backend_name, load_registered, save_registered
from forecast.train import train


def test_backend_defaults_to_file(monkeypatch):
    monkeypatch.delenv("FORECAST_REGISTRY", raising=False)
    assert backend_name() == "file"


def test_backend_reads_env(monkeypatch):
    monkeypatch.setenv("FORECAST_REGISTRY", "mlflow")
    assert backend_name() == "mlflow"
    monkeypatch.setenv("FORECAST_REGISTRY", "FILE")
    assert backend_name() == "file"


def test_unknown_backend_raises(monkeypatch):
    monkeypatch.setenv("FORECAST_REGISTRY", "wandb")
    with pytest.raises(ValueError, match="unknown registry backend"):
        backend_name()


def test_file_backend_save_and_load_unchanged(tmp_path, monkeypatch):
    monkeypatch.delenv("FORECAST_REGISTRY", raising=False)
    r = train("energy_demand", root=tmp_path, model="seasonal_naive")
    assert (tmp_path / "energy_demand" / "LATEST").read_text() == r["version"]
    model, meta = registry.load_latest("energy_demand", root=tmp_path)
    assert meta["version"] == r["version"]
    assert "interval_coverage" not in meta["metrics"]  # file backend stays on the old metadata shape
    loaded, loaded_meta = load_registered("energy_demand", root=tmp_path)
    assert loaded_meta["version"] == meta["version"]
    assert len(loaded.predict(3)) == 3
    assert len(model.predict(3)) == 3


def test_selecting_mlflow_without_package_raises_clear_error(monkeypatch):
    monkeypatch.setenv("FORECAST_REGISTRY", "mlflow")
    monkeypatch.setitem(sys.modules, "mlflow", None)
    with pytest.raises(ImportError, match=r"pip install '\.\[mlflow\]'"):
        save_registered(object(), "retail_sales", "seasonal_naive-abc", {"model": {}}, intervals=None)
