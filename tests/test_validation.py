import json

import numpy as np
import pandas as pd
import pytest

from forecast import registry
from forecast.data import SERIES, load_series
from forecast.validation import (DataValidationError, check_series, find_outliers, main, read_csv_series,
                                 validate_series)


def monthly(n=48, start="2020-01-01", seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    y = 100 + t + 10 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 1, n)
    return pd.Series(y, index=pd.date_range(start, periods=n, freq="MS"), name="demo")


@pytest.mark.parametrize("name", ["ecommerce_orders", "energy_demand", "retail_sales"])
def test_builtin_series_are_clean(name):
    rep = check_series(load_series(name), name)
    assert rep.ok and rep.errors == [] and rep.outliers == [] and rep.n_points == 96


def test_census_retail_passes_hard_checks():
    y = load_series("census_retail")
    rep = check_series(y, "census_retail")
    assert rep.ok and rep.errors == [] and rep.n_points == len(y) == 131
    assert rep.start == "2016-01-01" and y.index.freqstr == "MS"
    assert any(o["date"] == "2020-04-01" for o in rep.outliers)


def test_missing_months_are_listed_by_date():
    y = monthly().drop(pd.Timestamp("2021-03-01")).drop(pd.Timestamp("2021-04-01"))
    rep = validate_series(y)
    assert not rep.ok
    assert any("2 missing month(s): 2021-03-01, 2021-04-01" in e for e in rep.errors)


def test_nan_inf_duplicates_and_order_all_reported_together():
    y = monthly()
    y.iloc[5], y.iloc[7] = np.nan, np.inf
    y = pd.concat([y, y.iloc[[10]]])  # duplicate date at the end -> also unsorted
    with pytest.raises(DataValidationError) as exc:
        check_series(y)
    errs = " | ".join(exc.value.errors)
    assert "1 missing value(s) (NaN) on: 2020-06-01" in errs
    assert "1 infinite value(s) on: 2020-08-01" in errs
    assert "1 duplicate date(s): 2020-11-01" in errs
    assert "not in increasing order" in errs
    assert isinstance(exc.value, ValueError)


def test_non_month_start_and_wrong_types():
    y = monthly()
    y.index = y.index + pd.Timedelta(days=14)
    assert any("not on the first of the month" in e for e in validate_series(y).errors)
    assert "DatetimeIndex" in validate_series(pd.Series([1.0, 2.0])).errors[0]
    assert "pandas Series" in validate_series([1, 2, 3]).errors[0]
    assert validate_series(pd.Series([], dtype=float)).errors == ["series is empty"]


def test_too_short_for_seasonal_models():
    rep = validate_series(monthly(n=18))
    assert any("only 18 months" in e and "at least 24" in e for e in rep.errors)


def test_injected_spike_is_flagged_as_outlier_not_error():
    y = load_series("retail_sales").copy()
    when = pd.Timestamp("2022-06-01")
    y[when] *= 1.4
    rep = check_series(y, "retail_sales")  # warnings don't raise
    assert [o["date"] for o in rep.outliers] == ["2022-06-01"]
    o = rep.outliers[0]
    assert o["robust_z"] > 3.5 and o["value"] > o["expected"] * 1.3
    assert any("possible outlier" in w for w in rep.warnings)


def test_seasonal_peaks_are_not_outliers():
    # Retail's December peak is +34 every year: that is seasonality, not an outlier.
    assert find_outliers(load_series("retail_sales")) == []


def test_non_positive_values_warn():
    y = monthly()
    y.iloc[3] = 0.0
    rep = validate_series(y)
    assert rep.ok and any("zero/negative" in w and "2020-04-01" in w for w in rep.warnings)


def test_csv_cli_exit_code(tmp_path, capsys):
    good, bad = tmp_path / "good.csv", tmp_path / "bad.csv"
    y = monthly()
    pd.DataFrame({"month": y.index.strftime("%Y-%m-%d"), "revenue": y.values}).to_csv(good, index=False)
    pd.DataFrame({"month": y.index.strftime("%Y-%m-%d"), "revenue": y.values}).drop(index=[12]).to_csv(bad, index=False)
    assert main(["--csv", str(good), "--date-col", "month", "--value-col", "revenue"]) == 0
    assert main(["--csv", str(bad), "--date-col", "month", "--value-col", "revenue"]) == 1
    out = [json.loads(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert out[0]["ok"] and not out[1]["ok"] and "2021-01-01" in out[1]["errors"][0]
    with pytest.raises(KeyError):
        read_csv_series(str(good), "date", "revenue")


def test_train_stores_data_quality_and_refuses_bad_data(tmp_path, monkeypatch):
    from forecast import train as train_mod
    r = train_mod.train("energy_demand", root=tmp_path, model="seasonal_naive")
    _, meta = registry.load_latest("energy_demand", tmp_path)
    assert meta["metrics"]["data_quality"]["ok"] and r["data_quality"]["n_points"] == 96

    broken = load_series("energy_demand").drop(pd.Timestamp("2020-02-01"))
    monkeypatch.setattr(train_mod, "load_series", lambda name: broken)
    with pytest.raises(DataValidationError, match="1 missing month"):
        train_mod.train("energy_demand", root=tmp_path, model="seasonal_naive")
