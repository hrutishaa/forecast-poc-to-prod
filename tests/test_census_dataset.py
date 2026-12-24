import importlib.util
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from forecast.api import app
from forecast.data import SERIES, SERIES_SOURCES, SERIES_UNITS, load_series
from forecast.train import train
from forecast.validation import check_series

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "forecast" / "datasets" / "census_retail_sales.csv"
client = TestClient(app)

SYNTHETIC_FINGERPRINTS = {
    "retail_sales": (96, "2018-01-01", "2025-12-01", 391.58, 654.28, 48804.84),
    "ecommerce_orders": (96, "2018-01-01", "2025-12-01", 769.44, 2247.46, 184594.74),
    "energy_demand": (96, "2018-01-01", "2025-12-01", 553.26, 528.46, 49867.37),
}


def _fetch_mod():
    spec = importlib.util.spec_from_file_location("fetch_census_retail", ROOT / "scripts" / "fetch_census_retail.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_census_csv_is_bundled_with_source_attribution():
    text = CSV.read_text(encoding="utf-8")
    assert CSV.is_file()
    assert "US Census Bureau" in text and "RSXFSN" in text and "millions of USD" in text
    data_lines = [ln for ln in text.splitlines() if ln and not ln.startswith("#")]
    assert data_lines[0] == "date,value"
    assert data_lines[1] == "2016-01-01,346205"
    assert data_lines[-1] == "2026-11-01,659889"
    assert len(data_lines) == 132  # header + 131 months


def test_census_retail_defaults_to_full_monthly_series():
    y = load_series("census_retail")
    assert y.name == "census_retail" and y.index.freqstr == "MS"
    assert len(y) == 131 and str(y.index[0].date()) == "2016-01-01" and str(y.index[-1].date()) == "2026-11-01"
    assert y.iloc[0] == 346205 and y.iloc[-1] == 659889
    assert y.loc[pd.Timestamp("2020-04-01")] == 373011
    assert y.index.is_monotonic_increasing and not y.isna().any() and (y > 0).all()
    pd.testing.assert_series_equal(y, load_series("census_retail"))


def test_census_retail_optional_start_and_n_months_slice():
    window = load_series("census_retail", start="2018-01-01", n_months=96)
    assert len(window) == 96 and str(window.index[0].date()) == "2018-01-01"
    assert str(window.index[-1].date()) == "2025-12-01" and window.index.freqstr == "MS"
    from_start = load_series("census_retail", n_months=12)
    assert list(from_start.index.strftime("%Y-%m-%d"))[:2] == ["2016-01-01", "2016-02-01"] and len(from_start) == 12
    tail = load_series("census_retail", start="2026-01-01")
    assert len(tail) == 11 and str(tail.index[-1].date()) == "2026-11-01"


@pytest.mark.parametrize("kwargs, match", [
    ({"start": "2015-12-01"}, "outside census_retail"),
    ({"start": "2026-12-01"}, "outside census_retail"),
    ({"start": "2018-01-15"}, "first of a month"),
    ({"start": "not-a-date"}, "YYYY-MM-DD"),
    ({"n_months": 0}, "positive integer"),
    ({"n_months": -3}, "positive integer"),
    ({"n_months": 132}, "exceeds the 131 months"),
    ({"start": "2026-11-01", "n_months": 2}, "exceeds the 1 month"),
])
def test_census_retail_slice_edge_cases(kwargs, match):
    with pytest.raises(ValueError, match=match):
        load_series("census_retail", **kwargs)


@pytest.mark.parametrize("name", sorted(SYNTHETIC_FINGERPRINTS))
def test_synthetic_series_keep_exact_default_values(name):
    n, start, end, first, last, total = SYNTHETIC_FINGERPRINTS[name]
    y = load_series(name)
    assert len(y) == n and str(y.index[0].date()) == start and str(y.index[-1].date()) == end
    assert float(y.iloc[0]) == first and float(y.iloc[-1]) == last
    assert float(y.sum()) == pytest.approx(total)
    # Passing the historical defaults explicitly must match the no-arg call.
    pd.testing.assert_series_equal(y, load_series(name, n_months=96, start="2018-01-01"))


def test_census_retail_validation_flags_covid_shock_not_hard_errors():
    y = load_series("census_retail")
    rep = check_series(y, "census_retail")
    assert rep.ok and rep.errors == []
    dates = [o["date"] for o in rep.outliers]
    assert "2020-04-01" in dates  # April 2020 COVID retail collapse
    april = next(o for o in rep.outliers if o["date"] == "2020-04-01")
    assert april["value"] == 373011 and april["robust_z"] < -3.5
    assert any("possible outlier" in w for w in rep.warnings)


def test_series_metadata_covers_units_and_sources():
    assert set(SERIES) == set(SERIES_UNITS) == set(SERIES_SOURCES)
    assert SERIES_UNITS["census_retail"] == "$M"
    assert SERIES_SOURCES["census_retail"] == "US Census Bureau via FRED RSXFSN"


def test_fetch_script_parses_filters_and_validates(tmp_path):
    fetch = _fetch_mod()
    fred = "\n".join([
        "observation_date,RSXFSN",
        "2015-12-01,100",
        "2016-01-01,346205",
        "2016-02-01,357069",
        "2016-03-01,397631",
        "2016-04-01,.",
    ])
    rows = fetch.parse_fred_csv(fred)
    # Trailing unpublished "." is dropped; pre-2016 rows are filtered out.
    assert [d.isoformat() for d, _ in rows] == ["2016-01-01", "2016-02-01", "2016-03-01"]
    fetch.validate_monthly(rows, start=fetch._parse_date("2016-01-01"))
    out = tmp_path / "out.csv"
    fetch.write_csv(rows, out)
    text = out.read_text()
    assert text.startswith("# US Census Bureau") and "RSXFSN" in text
    assert "2015-12-01" not in text and "2016-01-01,346205" in text

    gappy = fetch.parse_fred_csv("observation_date,RSXFSN\n2016-01-01,1\n2016-03-01,2\n")
    with pytest.raises(ValueError, match="missing month"):
        fetch.validate_monthly(gappy, start=fetch._parse_date("2016-01-01"))

    missing = fetch.parse_fred_csv("observation_date,RSXFSN\n2016-01-01,1\n2016-02-01,.\n2016-03-01,3\n")
    with pytest.raises(ValueError, match="missing/NaN"):
        fetch.validate_monthly(missing, start=fetch._parse_date("2016-01-01"))


def test_train_registers_census_retail(tmp_path):
    r = train("census_retail", root=tmp_path)
    assert r["series"] == "census_retail" and r["model_name"] == r["selection"]["winner"]
    assert len(r["selection"]["leaderboard"]) == 7
    assert r["data_quality"]["ok"] and r["data_quality"]["n_points"] == 131
    assert r["intervals"]["level"] == 0.8 and len(r["intervals"]["rel_q"]) == 24
    assert (tmp_path / "census_retail" / "LATEST").read_text() == r["version"]


def test_api_serves_census_retail():
    listing = client.get("/series").json()
    assert "census_retail" in listing and "$M" in listing["census_retail"]
    quality = client.get("/data-quality/census_retail").json()
    assert quality["ok"] and quality["n_points"] == 131 and quality["start"] == "2016-01-01"
    assert any(o["date"] == "2020-04-01" for o in quality["outliers"])
    board = client.get("/models/census_retail").json()
    assert board["winner"] == board["leaderboard"][0]["model"] and len(board["leaderboard"]) == 7
    body = client.post("/forecast", json={"series": "census_retail", "horizon": 6}).json()
    assert body["series"] == "census_retail" and len(body["forecast"]) == 6
    assert body["forecast"][0]["date"] == "2026-12-01"
    assert all(p["lower"] <= p["value"] <= p["upper"] for p in body["forecast"])
    assert body["model_version"].startswith(body["model"] + "-")
