"""v0.4: damped trend + multiplicative Holt-Winters."""
import numpy as np
import pandas as pd
import pytest

from forecast.backtest import backtest
from forecast.config import load_config
from forecast.data import load_series
from forecast.ets import ETSForecaster, damped_sum, smooth
from forecast.intervals import calibrate, coverage
from forecast.selection import select_model

IDX = lambda n: pd.date_range("2020-01-01", periods=n, freq="MS")  # noqa: E731


def _mul_series(n):
    t = np.arange(n)
    return (100 + 2.0 * t) * (1 + 0.3 * np.sin(2 * np.pi * t / 12))


def test_damped_sum_matches_closed_form_and_reduces_to_h_without_damping():
    np.testing.assert_allclose(damped_sum(1.0, 5), [1, 2, 3, 4, 5])
    np.testing.assert_allclose(damped_sum(0.5, 3), [0.5, 0.75, 0.875])
    phi = 0.9  # geometric series: sum_{i=1..h} phi^i = phi * (1 - phi^h) / (1 - phi)
    np.testing.assert_allclose(damped_sum(phi, 24)[-1], phi * (1 - phi ** 24) / (1 - phi))


def test_multiplicative_recursion_matches_hand_computation():
    # m=2, flat level 10, seasons [0.5, 1.5], no trend; alpha=gamma=0.5.
    # t0: forecast 10*0.5=5, y=6 -> err 1, level .5*12+.5*10=11, s .5*0.6+.5*.5=0.55
    # t1: forecast 11*1.5=16.5, y=15 -> err -1.5, level .5*10+.5*11=10.5
    sse, level, slope, season = smooth([6.0, 15.0], 0.5, 0.0, 0.5, m=2, seasonal="mul",
                                       init=(10.0, 0.0, np.array([0.5, 1.5])))
    assert sse == pytest.approx(1 + 2.25) and level == pytest.approx(10.5) and slope == 0
    np.testing.assert_allclose(season, [0.55, 0.5 * 15 / 11 + 0.75])


def test_holt_winters_mul_recovers_season_that_scales_with_level_where_additive_cannot():
    y = pd.Series(_mul_series(72), index=IDX(72))
    truth = _mul_series(84)[72:]
    mul = ETSForecaster("holt_winters_mul").fit(y).predict(12).values
    add = ETSForecaster("holt_winters_add").fit(y).predict(12).values
    assert np.abs(mul / truth - 1).max() < 1e-3          # within 0.1% of the truth
    assert np.abs(add / truth - 1).max() > 0.02          # additive misses the growing swings by >2%


def test_damped_trend_levels_off_and_fits_phi_inside_bounds():
    y = pd.Series(10 + 3.0 * np.arange(30), index=IDX(30))
    m = ETSForecaster("holt_damped").fit(y)
    assert 0.8 <= m.params["phi"] <= 0.98 and set(m.params) == {"alpha", "beta", "phi"}
    steps = np.diff(m.predict(120).values)
    assert (steps > 0).all() and steps[-1] < 0.1 * steps[0]   # still rising, but the trend dies out
    undamped = ETSForecaster("holt").fit(y).predict(120).values
    assert m.predict(120).values[-1] < undamped[-1]


def test_damped_trend_beats_holt_on_a_saturating_series():
    t = np.arange(60)
    y = pd.Series(200 - 150 * np.exp(-t / 15), index=IDX(60))   # growth that slows down
    holt = backtest(y, lambda: ETSForecaster("holt"), 12, 3)["mape"]
    damped = backtest(y, lambda: ETSForecaster("holt_damped"), 12, 3)["mape"]
    assert damped < 0.5 * holt


def test_multiplicative_needs_a_positive_series():
    y = pd.Series(_mul_series(36) - 150, index=IDX(36))
    with pytest.raises(ValueError, match="strictly positive"):
        ETSForecaster("holt_winters_mul").fit(y)


def test_selection_picks_multiplicative_for_ecommerce_and_intervals_cover_holdout():
    y = load_series("ecommerce_orders")
    sel = select_model(y, load_config())
    rows = {r["model"]: r["mape"] for r in sel["leaderboard"]}
    assert sel["winner"] == "ets_hw_mul" and rows["ets_hw_mul"] < rows["ets_hw_add"]
    train, test = y.iloc[:-12], y.iloc[-12:]
    make = lambda: ETSForecaster("holt_winters_mul")  # noqa: E731
    band = calibrate(train, make, horizon=12, level=0.8, n_origins=12).apply(make().fit(train).predict(12))
    assert (band.lower <= band.point).all() and (band.point <= band.upper).all()
    assert coverage(test, band.lower, band.upper) >= 0.6
