"""Monthly series behind one `load_series` interface.

The original three series are synthetic but realistic (trend + seasonality + promos/shocks + noise),
seeded so results are reproducible. `census_retail` is real US Census Bureau Monthly Retail Trade
Survey data (Advance Retail Sales: Retail Trade, not seasonally adjusted, millions of USD),
bundled from FRED series RSXFSN so training and tests work offline.
"""
from __future__ import annotations

from importlib.resources import files

import numpy as np
import pandas as pd

SERIES = {
    "retail_sales": "Monthly retail sales ($K): growth trend, strong Nov/Dec holiday peak",
    "ecommerce_orders": "Monthly e-commerce orders: fast growth, multiplicative seasonality",
    "energy_demand": "Monthly electricity demand (GWh): summer + winter double peak, flat trend",
    "census_retail": "US Census retail sales ($M, NSA): real Advance Retail Trade from FRED RSXFSN, 2016-01 onward",
}

SERIES_UNITS = {
    "retail_sales": "$K",
    "ecommerce_orders": "orders",
    "energy_demand": "GWh",
    "census_retail": "$M",
}

SERIES_SOURCES = {
    "retail_sales": "synthetic, seeded for reproducibility",
    "ecommerce_orders": "synthetic, seeded for reproducibility",
    "energy_demand": "synthetic, seeded for reproducibility",
    "census_retail": "US Census Bureau via FRED RSXFSN",
}

SYNTHETIC_SERIES = ("retail_sales", "ecommerce_orders", "energy_demand")
CENSUS_RETAIL_START = "2016-01-01"
_SYNTHETIC_N_MONTHS = 96
_SYNTHETIC_START = "2018-01-01"


def _census_csv():
    return files("forecast.datasets").joinpath("census_retail_sales.csv")


def load_census_retail_frame() -> pd.DataFrame:
    """Read the bundled Census CSV (comment lines starting with # are attribution, not data)."""
    with _census_csv().open("r", encoding="utf-8") as fh:
        df = pd.read_csv(fh, comment="#")
    if list(df.columns) != ["date", "value"]:
        raise ValueError(f"census retail CSV must have columns date,value; got {list(df.columns)}")
    return df


def _as_month_start(value: str, label: str) -> pd.Timestamp:
    try:
        ts = pd.Timestamp(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{label} must be a date like YYYY-MM-DD, got {value!r}") from exc
    if pd.isna(ts):
        raise ValueError(f"{label} must be a date like YYYY-MM-DD, got {value!r}")
    month_start = ts.to_period("M").to_timestamp()
    if ts != month_start:
        raise ValueError(f"{label} must be the first of a month, got {value!r}")
    return month_start


def _load_census_retail(n_months: int | None, start: str | None) -> pd.Series:
    """Full bundled series by default; optional start/n_months slice a contiguous window."""
    df = load_census_retail_frame()
    idx = pd.DatetimeIndex(pd.to_datetime(df["date"], errors="raise"))
    values = pd.to_numeric(df["value"], errors="coerce")
    y = pd.Series(values.to_numpy(dtype=float), index=idx, name="census_retail")
    y.index = pd.DatetimeIndex(y.index, freq="MS")

    if start is not None:
        start_ts = _as_month_start(start, "start")
        if start_ts < y.index[0] or start_ts > y.index[-1]:
            raise ValueError(
                f"start {start_ts.date()} is outside census_retail "
                f"({y.index[0].date()} to {y.index[-1].date()})"
            )
        if start_ts not in y.index:
            raise ValueError(f"start {start_ts.date()} is not in census_retail")
        y = y.loc[start_ts:]

    if n_months is not None:
        if not isinstance(n_months, (int, np.integer)) or isinstance(n_months, bool) or int(n_months) <= 0:
            raise ValueError(f"n_months must be a positive integer, got {n_months!r}")
        n_months = int(n_months)
        if n_months > len(y):
            window = f"from {y.index[0].date()}" if start is not None else "in the bundled series"
            unit = "month" if len(y) == 1 else "months"
            raise ValueError(
                f"n_months={n_months} exceeds the {len(y)} {unit} available {window}"
            )
        y = y.iloc[:n_months]

    y = y.copy()
    y.index = pd.DatetimeIndex(y.index, freq="MS")
    y.name = "census_retail"
    return y


def _load_synthetic(name: str, n_months: int, start: str) -> pd.Series:
    rng = np.random.default_rng(sum(map(ord, name)))  # stable across processes (hash() is salted)
    t = np.arange(n_months)
    m = t % 12
    if name == "retail_sales":
        season = np.array([-8, -10, -2, 0, 3, 2, 1, 4, 0, 3, 18, 34])
        y = 400 + 2.2 * t + season[m] * (1 + t / 150) + rng.normal(0, 6, n_months)
    elif name == "ecommerce_orders":
        season = 1 + 0.25 * np.sin(2 * np.pi * (m - 2) / 12) + np.where(m == 10, 0.35, 0)
        y = 1000 * np.exp(0.012 * t) * season * rng.normal(1, 0.03, n_months)
    else:
        season = 30 * np.cos(2 * np.pi * (m - 0.5) / 6) + 10 * np.cos(2 * np.pi * m / 12)
        y = 520 + season + rng.normal(0, 8, n_months)
    idx = pd.date_range(start, periods=n_months, freq="MS")
    return pd.Series(np.round(y, 2), index=idx, name=name)


def load_series(name: str, n_months: int | None = None, start: str | None = None) -> pd.Series:
    """Load a monthly series.

    Synthetic series keep the historical defaults: 96 months starting 2018-01-01.
    `census_retail` returns the full bundled history unless `start` and/or `n_months`
    are passed, in which case the result is sliced from `start` (or the series start)
    for `n_months` observations.
    """
    if name not in SERIES:
        raise KeyError(f"unknown series {name!r}; choose from {sorted(SERIES)}")
    if name == "census_retail":
        return _load_census_retail(n_months=n_months, start=start)
    n = _SYNTHETIC_N_MONTHS if n_months is None else n_months
    origin = _SYNTHETIC_START if start is None else start
    return _load_synthetic(name, n, origin)


def train_test_split(y: pd.Series, horizon: int) -> tuple[pd.Series, pd.Series]:
    if horizon <= 0 or horizon >= len(y):
        raise ValueError("horizon must be between 1 and len(y)-1")
    return y.iloc[:-horizon], y.iloc[-horizon:]
