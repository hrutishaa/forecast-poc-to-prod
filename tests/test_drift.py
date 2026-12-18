import json
import math

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from forecast import registry
from forecast.api import app
from forecast.drift import (Baseline, DriftThresholds, build_drift_scenarios, check_drift, format_report,
                            load_baseline, main, thresholds_from_config)
from forecast.train import train

client = TestClient(app)


def _expand(value, n):
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        return np.full(n, float(arr))
    if len(arr) == n:
        return arr
    if len(arr) and n % len(arr) == 0:
        return np.tile(arr, n // len(arr))
    raise ValueError(f"cannot expand length {len(arr)} to {n}")


def rows(actual, predicted, lower=None, upper=None, n=12, start="2024-01-01"):
    actual, predicted = _expand(actual, n), _expand(predicted, n)
    lo = hi = None
    if lower is not None:
        lo, hi = _expand(lower, n), _expand(upper, n)
    out = []
    for i, date in enumerate(pd.date_range(start, periods=n, freq="MS")):
        row = {"date": str(date.date()), "actual": float(actual[i]), "predicted": float(predicted[i])}
        if lo is not None:
            row["lower"], row["upper"] = float(lo[i]), float(hi[i])
        out.append(row)
    return out


def coverage_rows(n_inside, n=10):
    """Point forecasts are perfect; the first n_inside intervals contain the actual."""
    data = rows(100.0, 100.0, lower=90.0, upper=110.0, n=n)
    for row in data[n_inside:]:
        row["lower"], row["upper"] = 101.0, 120.0
    return data


def quiet_thresholds(**overrides):
    """Thresholds that only fire on the knob a test is holding. Defaults stay out of the way."""
    base = dict(mape_ratio_warning=1.5, mape_ratio_alert=2.0, rmse_ratio_warning=1.5, rmse_ratio_alert=2.0,
                bias_warning=0.10, coverage_warning=0.65, coverage_alert=0.50)
    base.update(overrides)
    return DriftThresholds(**base)


def test_default_thresholds_match_the_published_rules():
    t = thresholds_from_config()
    assert (t.mape_ratio_warning, t.mape_ratio_alert) == (1.5, 2.0)
    assert (t.rmse_ratio_warning, t.rmse_ratio_alert) == (1.5, 2.0)
    assert t.bias_warning == pytest.approx(0.10)
    assert (t.coverage_warning, t.coverage_alert) == (0.65, 0.50)
    assert DriftThresholds() == t


def test_healthy_window_is_ok_and_reports_residuals():
    data = rows(100.0, 102.0, lower=90.0, upper=110.0)
    rep = check_drift(data, Baseline(mape=2.0, rmse=2.0, expected_coverage=0.8, series="retail_sales"))
    assert rep.status == "ok" and rep.signals == []
    assert rep.live_mape == pytest.approx(2.0, rel=1e-6)
    assert rep.live_rmse == pytest.approx(2.0)
    assert rep.live_bias == pytest.approx(-0.02)
    assert rep.mape_ratio == pytest.approx(1.0, rel=1e-6)
    assert rep.rmse_ratio == pytest.approx(1.0, rel=1e-6)
    assert rep.live_coverage == pytest.approx(1.0)
    assert rep.n == 12 and len(rep.residuals) == 12
    assert rep.residuals[0]["residual"] == pytest.approx(-2.0)
    assert rep.residuals[0]["pct_error"] == pytest.approx(-0.02)
    assert rep.residuals[0]["inside"] is True
    assert rep.reasons and "Within thresholds" in rep.reasons[0]
    assert rep.recommendation.startswith("No action")
    assert "No action" in format_report(rep) and "status: ok" in format_report(rep)


def test_mape_ratio_warns_at_1_5_and_alerts_at_2():
    # Alternating signs keep bias at 0 so the ratio is the only signal.
    warning = check_drift(rows(100.0, [116.0, 84.0]), Baseline(mape=10.0, rmse=20.0),
                          quiet_thresholds(bias_warning=1))
    assert warning.mape_ratio == pytest.approx(1.6, abs=1e-6)
    assert warning.status == "warning" and warning.signals == ["mape_ratio"]
    assert "warning threshold 1.50" in warning.reasons[0]
    assert "schedule a retrain" in warning.recommendation

    alert = check_drift(rows(100.0, [125.0, 75.0]), Baseline(mape=10.0, rmse=30.0),
                        quiet_thresholds(bias_warning=1))
    assert alert.mape_ratio == pytest.approx(2.5)
    assert alert.live_bias == pytest.approx(0.0)
    assert alert.status == "alert" and alert.signals == ["mape_ratio"]
    assert "alert threshold 2.00" in alert.reasons[0]
    assert alert.recommendation.startswith("Retrain")

    # The cut-off is inclusive: a ratio equal to the threshold counts.
    ratio = warning.mape_ratio
    on_line = check_drift(rows(100.0, [116.0, 84.0]), Baseline(mape=10.0, rmse=20.0),
                          quiet_thresholds(bias_warning=1, mape_ratio_warning=ratio, mape_ratio_alert=ratio + 1))
    assert on_line.status == "warning"
    on_alert = check_drift(rows(100.0, [116.0, 84.0]), Baseline(mape=10.0, rmse=20.0),
                           quiet_thresholds(bias_warning=1, mape_ratio_warning=ratio, mape_ratio_alert=ratio))
    assert on_alert.status == "alert"


def test_rmse_ratio_alerts_when_mape_does_not():
    rep = check_drift(rows(100.0, 101.0), Baseline(mape=1.0, rmse=0.4, expected_coverage=0.8))
    assert rep.mape_ratio == pytest.approx(1.0, abs=1e-6)
    assert rep.rmse_ratio == pytest.approx(2.5)
    assert rep.status == "alert" and rep.signals == ["rmse_ratio"]
    assert rep.live_coverage is None  # no bounds supplied, coverage is not scored


def test_bias_warns_at_10_percent_and_names_the_direction():
    low = check_drift(rows(100.0, 90.0, lower=50.0, upper=150.0), Baseline(mape=10.0, rmse=10.0))
    assert low.live_bias == pytest.approx(0.10)
    assert low.mape_ratio == pytest.approx(1.0, abs=1e-6)
    assert low.status == "warning" and low.signals == ["bias"]
    assert "under-forecasting" in low.reasons[0]
    assert "running low" in low.recommendation

    high = check_drift(rows(100.0, 110.0, lower=50.0, upper=150.0), Baseline(mape=10.0, rmse=10.0))
    assert high.live_bias == pytest.approx(-0.10)
    assert high.status == "warning" and "over-forecasting" in high.reasons[0]
    assert "running high" in high.recommendation

    under = check_drift(rows(100.0, 90.2, lower=50.0, upper=150.0), Baseline(mape=10.0, rmse=10.0))
    assert abs(under.live_bias) < 0.10 and under.status == "ok"


def test_interval_coverage_drop_warns_then_alerts():
    base = Baseline(mape=1.0, rmse=1.0, expected_coverage=0.8)
    assert check_drift(coverage_rows(8), base).status == "ok"
    warning = check_drift(coverage_rows(6), base)  # 60% < 65%, still above the 50% alert
    assert warning.live_coverage == pytest.approx(0.6)
    assert warning.status == "warning" and warning.signals == ["coverage"]
    assert "warning threshold 65%" in warning.reasons[0]
    exactly_half = check_drift(coverage_rows(5), base)  # 50% is a warning, not yet an alert
    assert exactly_half.live_coverage == pytest.approx(0.5) and exactly_half.status == "warning"
    alert = check_drift(coverage_rows(4), base)  # 40%
    assert alert.status == "alert" and alert.signals == ["coverage"]
    assert "alert threshold 50%" in alert.reasons[0]
    assert alert.residuals[0]["inside"] is True and alert.residuals[-1]["inside"] is False


def test_alert_wins_when_a_warning_fires_too():
    rep = check_drift(rows(100.0, 70.0, lower=0.0, upper=1000.0), Baseline(mape=10.0, rmse=30.0))
    assert rep.mape_ratio == pytest.approx(3.0)
    assert rep.live_bias == pytest.approx(0.30)
    assert rep.status == "alert" and rep.signals == ["mape_ratio", "bias"]
    assert rep.recommendation.startswith("Retrain") and "running low" in rep.recommendation


def test_zero_backtest_mape_is_safe():
    perfect = check_drift(rows(100.0, 100.0), Baseline(mape=0.0, rmse=0.0))
    assert perfect.mape_ratio == 1.0 and perfect.rmse_ratio == 1.0 and perfect.status == "ok"
    assert perfect.to_dict()["mape_ratio"] == 1.0

    diverged = check_drift(rows(100.0, 110.0), Baseline(mape=0.0, rmse=10.0))
    assert math.isinf(diverged.mape_ratio) and diverged.status == "alert"
    assert diverged.to_dict()["mape_ratio"] is None
    assert "undefined" in diverged.reasons[0]
    assert "inf" in format_report(diverged)


def test_input_validation():
    base = Baseline(mape=1.0, rmse=1.0)
    with pytest.raises(ValueError, match="empty"):
        check_drift([], base)
    with pytest.raises(ValueError, match="empty"):
        check_drift(pd.DataFrame(columns=["date", "actual", "predicted"]), base)

    bad = rows(100.0, 101.0)
    bad[2]["actual"] = float("nan")
    with pytest.raises(ValueError, match="non-finite actual on: 2024-03-01"):
        check_drift(bad, base)
    bad = rows(100.0, 101.0)
    bad[0]["predicted"] = float("inf")
    with pytest.raises(ValueError, match="non-finite predicted"):
        check_drift(bad, base)

    crossed = rows(100.0, 101.0, lower=110.0, upper=90.0)
    with pytest.raises(ValueError, match="lower exceeds upper on: 2024-01-01"):
        check_drift(crossed, base)
    one_sided = rows(100.0, 101.0)
    one_sided[0]["lower"] = 90.0
    with pytest.raises(ValueError, match="both lower and upper"):
        check_drift(one_sided, base)
    partial = rows(100.0, 101.0, lower=90.0, upper=110.0)
    partial[3]["upper"] = None
    with pytest.raises(ValueError, match="invalid bounds"):
        check_drift(partial, base)

    with pytest.raises(ValueError, match="contain 0"):
        check_drift(rows(0.0, 1.0), base)
    with pytest.raises(ValueError, match="invalid date"):
        check_drift([{"date": "not-a-date", "actual": 1.0, "predicted": 1.0}], base)
    with pytest.raises(ValueError, match="missing column"):
        check_drift([{"date": "2024-01-01", "actual": 1.0}], base)

    with pytest.raises(ValueError, match="backtest MAPE"):
        Baseline(mape=-1.0, rmse=1.0)
    with pytest.raises(ValueError, match="expected coverage"):
        Baseline(mape=1.0, rmse=1.0, expected_coverage=0.0)
    with pytest.raises(ValueError, match="mape_ratio_alert"):
        DriftThresholds(mape_ratio_warning=3.0, mape_ratio_alert=2.0)
    with pytest.raises(ValueError, match="coverage thresholds"):
        DriftThresholds(coverage_warning=0.4, coverage_alert=0.5)

    # A dataframe with the documented columns scores the same as a list of dicts.
    frame = pd.DataFrame(rows(100.0, 102.0, lower=90.0, upper=110.0, n=4))
    assert check_drift(frame, Baseline(mape=2.0, rmse=2.0)).status == "ok"


def test_demo_scenarios_carry_the_fields_the_page_renders():
    data = rows(100.0, 102.0, lower=90.0, upper=110.0)
    payload = build_drift_scenarios(data, Baseline(mape=2.0, rmse=2.0, expected_coverage=0.8), shift=1.30)
    healthy, drifted = payload["healthy"], payload["drifted"]
    assert payload["shift"] == pytest.approx(1.30)
    assert healthy["status"] == "ok"
    assert drifted["status"] == "alert"
    for block in (healthy, drifted):
        for field in ("live_mape", "live_rmse", "live_bias", "live_coverage", "mape_ratio", "rmse_ratio",
                      "residuals", "reasons", "recommendation", "status", "backtest_mape", "thresholds"):
            assert field in block
        assert block["live_coverage"] is not None
        assert block["thresholds"]["mape_ratio_alert"] == 2.0
    assert drifted["mape_ratio"] > healthy["mape_ratio"]
    assert drifted["live_coverage"] < 0.5
    assert drifted["live_bias"] > 0.10
    assert "Retrain" in drifted["recommendation"]
    assert healthy["residuals"][0]["date"] == "2024-01-01"
    # The regime shift keeps the forecast and the band, and only moves the actual.
    assert drifted["residuals"][0]["predicted"] == healthy["residuals"][0]["predicted"]
    assert drifted["residuals"][0]["actual"] == pytest.approx(healthy["residuals"][0]["actual"] * 1.30)


def test_cli_exit_codes(tmp_path, capsys):
    ok_path = tmp_path / "ok.csv"
    pd.DataFrame(rows(100.0, 101.0, lower=90.0, upper=110.0)).to_csv(ok_path, index=False)
    assert main(["--csv", str(ok_path), "--backtest-mape", "2", "--backtest-rmse", "2", "--json"]) == 0
    body = json.loads(capsys.readouterr().out)
    assert body["status"] == "ok" and body["live_coverage"] == 1.0

    warn_path = tmp_path / "warn.csv"
    pd.DataFrame(rows(100.0, [116.0, 84.0])).to_csv(warn_path, index=False)
    assert main(["--csv", str(warn_path), "--backtest-mape", "10", "--backtest-rmse", "20",
                 "--bias-warning", "1"]) == 1
    text = capsys.readouterr().out
    assert "status: warning" in text and "recommendation:" in text

    alert_path = tmp_path / "alert.csv"
    pd.DataFrame(rows(130.0, 100.0, lower=90.0, upper=110.0)).to_csv(alert_path, index=False)
    assert main(["--csv", str(alert_path), "--backtest-mape", "1", "--backtest-rmse", "1", "--json"]) == 2
    body = json.loads(capsys.readouterr().out)
    assert body["status"] == "alert" and body["live_coverage"] == 0.0

    assert main(["--csv", str(ok_path)]) == 3  # neither a series nor an explicit baseline
    assert "provide --series" in capsys.readouterr().err
    assert main(["--csv", str(tmp_path / "missing.csv"), "--backtest-mape", "1", "--backtest-rmse", "1"]) == 3
    assert main(["--csv", str(ok_path), "--backtest-mape", "1", "--backtest-rmse", "1",
                 "--mape-ratio-alert", "0.5", "--mape-ratio-warning", "1.5"]) == 3


def test_cli_reads_the_registered_baseline(tmp_path, monkeypatch, capsys):
    train("energy_demand", root=tmp_path, model="seasonal_naive")
    monkeypatch.setattr(registry, "ARTIFACTS", tmp_path)
    baseline = load_baseline("energy_demand")
    assert baseline.series == "energy_demand" and baseline.model_version.startswith("seasonal_naive-")
    assert baseline.expected_coverage == pytest.approx(0.8) and baseline.mape > 0

    path = tmp_path / "live.csv"
    pd.DataFrame(rows(100.0, 100.0, n=6)).to_csv(path, index=False)
    assert main(["--csv", str(path), "--series", "energy_demand", "--json"]) == 0
    body = json.loads(capsys.readouterr().out)
    assert body["series"] == "energy_demand"
    assert body["backtest_mape"] == pytest.approx(baseline.mape, abs=1e-4)
    assert body["backtest_rmse"] == pytest.approx(baseline.rmse, abs=1e-4)
    assert body["model_version"] == baseline.model_version
    assert body["status"] == "ok"

    assert main(["--csv", str(path), "--series", "not_a_series"]) == 3


def test_drift_endpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "ARTIFACTS", tmp_path)
    missing = {"series": "retail_sales", "observations": rows(100.0, 100.0, n=3)}
    assert client.post("/drift/check", json=missing).status_code == 404
    assert client.post("/drift/check", json={"series": "nope", "observations": rows(100.0, 100.0, n=1)}).status_code == 404
    assert client.post("/drift/check", json={"series": "retail_sales", "observations": []}).status_code == 422

    train("retail_sales", root=tmp_path, model="seasonal_naive")
    baseline = load_baseline("retail_sales")
    ok = client.post("/drift/check", json={"series": "retail_sales", "observations": rows(100.0, 100.0, lower=90, upper=110, n=4)})
    assert ok.status_code == 200, ok.text
    body = ok.json()
    assert body["series"] == "retail_sales" and body["status"] == "ok"
    assert body["model_version"] == baseline.model_version
    assert body["backtest_mape"] == pytest.approx(baseline.mape, abs=1e-4)
    assert body["backtest_rmse"] == pytest.approx(baseline.rmse, abs=1e-4)
    assert body["expected_coverage"] == pytest.approx(0.8)
    assert body["live_mape"] == pytest.approx(0.0) and body["live_coverage"] == pytest.approx(1.0)
    assert body["n"] == 4 and len(body["residuals"]) == 4

    loose = {"mape_ratio_warning": 100, "mape_ratio_alert": 100, "rmse_ratio_warning": 100, "rmse_ratio_alert": 100,
             "bias_warning": 10, "coverage_warning": 0, "coverage_alert": 0}
    watched = rows(200.0, 100.0, lower=90.0, upper=110.0, n=4)
    overridden = client.post("/drift/check", json={"series": "retail_sales", "observations": watched, "thresholds": loose})
    assert overridden.status_code == 200 and overridden.json()["status"] == "ok"
    tight = client.post("/drift/check", json={"series": "retail_sales", "observations": watched,
                                              "thresholds": {"mape_ratio_warning": 0.5, "mape_ratio_alert": 0.5}})
    assert tight.status_code == 200 and tight.json()["status"] == "alert"

    bad_bounds = rows(100.0, 100.0, lower=110.0, upper=90.0, n=2)
    assert client.post("/drift/check", json={"series": "retail_sales", "observations": bad_bounds}).status_code == 422
    bad_thresholds = {"mape_ratio_warning": 3, "mape_ratio_alert": 1}
    assert client.post("/drift/check", json={"series": "retail_sales", "observations": rows(100.0, 100.0, n=2),
                                             "thresholds": bad_thresholds}).status_code == 422
