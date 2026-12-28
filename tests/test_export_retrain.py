import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_export_retrain_payload(tmp_path):
    spec = importlib.util.spec_from_file_location("export_retrain", ROOT / "scripts" / "export_retrain.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    p = mod.main(tmp_path / "retrain.json", work=tmp_path / "work")
    assert set(p["series"]) >= {"retail_sales", "ecommerce_orders", "energy_demand"}
    retail = p["series"]["retail_sales"]
    assert retail["current"]["decision"] == "keep_champion"
    assert retail["current"]["champion"]["model"] == "ets_hw_mul"
    assert retail["weaker_champion"]["decision"] == "promote"
    assert retail["weaker_champion"]["champion"]["model"] == "gbm_lags"
    assert retail["weaker_champion"]["challenger"]["mape"] < retail["weaker_champion"]["champion"]["mape"]
    assert (tmp_path / "retrain.json").stat().st_size > 200
    assert p["thresholds"]["min_relative_improvement"] == 0.02
