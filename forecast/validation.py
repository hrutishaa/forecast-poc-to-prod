"""Data validation on load: catch broken input before it silently becomes a bad forecast.

Hard errors stop training (DataValidationError lists every problem at once, with dates):
  wrong type / index, empty, duplicate or unsorted dates, dates not on month starts,
  missing months, NaN or infinite values, too little history for seasonal models.
Warnings are reported but don't block: non-positive values (multiplicative models will refuse them)
and outliers, found with a robust z-score on what's left after removing trend and seasonality.

    python -m forecast.validation                       # check the built-in series
    python -m forecast.validation --csv sales.csv --date-col month --value-col revenue
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd


class DataValidationError(ValueError):
    """Raised when a series has problems that would make any forecast from it wrong."""

    def __init__(self, name: str, errors: list[str]):
        self.name, self.errors = name, errors
        super().__init__(f"series {name!r} failed validation:\n  - " + "\n  - ".join(errors))


@dataclass
class ValidationReport:
    series: str
    n_points: int
    start: str | None
    end: str | None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    outliers: list[dict] = field(default_factory=list)  # [{"date", "value", "expected", "robust_z"}]

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict:
        return asdict(self) | {"ok": self.ok}


def _fmt_dates(dates, limit: int = 6) -> str:
    ds = [str(pd.Timestamp(d).date()) for d in dates]
    return ", ".join(ds[:limit]) + (f" (+{len(ds) - limit} more)" if len(ds) > limit else "")


def find_outliers(y: pd.Series, season_length: int = 12, threshold: float = 3.5) -> list[dict]:
    """Robust outlier check: remove a rolling-median trend and a median seasonal profile, then score
    the leftover with the modified z-score (0.6745 * |x - median| / MAD, Iglewicz & Hoaglin).
    Positive series are checked on the log scale, so a seasonal swing that grows with the level
    (multiplicative seasonality, e.g. e-commerce) isn't mistaken for outliers in later years."""
    if len(y) < 2 * season_length:
        return []
    raw, log = y, bool((y > 0).all())
    y = np.log(y) if log else y
    trend = y.rolling(season_length + 1, center=True, min_periods=season_length // 2 + 1).median()
    detrended = y - trend
    pos = np.arange(len(y)) % season_length
    seasonal = detrended.groupby(pos).transform("median")
    resid = detrended - seasonal
    med = resid.median()
    mad = (resid - med).abs().median()
    if not np.isfinite(mad) or mad == 0:
        return []
    z = 0.6745 * (resid - med) / mad
    expected = np.exp(trend + seasonal) if log else trend + seasonal
    return [{"date": str(d.date()), "value": round(float(raw[d]), 2), "expected": round(float(expected[d]), 2),
             "robust_z": round(float(z[d]), 1)} for d in y.index[(z.abs() > threshold).to_numpy()]]


def validate_series(y, name: str | None = None, season_length: int = 12, min_length: int | None = None,
                    outlier_threshold: float = 3.5) -> ValidationReport:
    """Check a monthly series and return every problem found (never raises for bad data)."""
    name = name or (getattr(y, "name", None) or "series")
    min_length = min_length or 2 * season_length
    if not isinstance(y, pd.Series):
        return ValidationReport(str(name), 0, None, None, errors=[f"expected a pandas Series, got {type(y).__name__}"])
    rep = ValidationReport(str(name), len(y), None, None)
    if len(y) == 0:
        rep.errors.append("series is empty")
        return rep
    if not isinstance(y.index, pd.DatetimeIndex):
        rep.errors.append(f"index must be dates (DatetimeIndex), got {type(y.index).__name__}")
        return rep
    rep.start, rep.end = str(y.index.min().date()), str(y.index.max().date())
    if not pd.api.types.is_numeric_dtype(y):
        rep.errors.append(f"values must be numeric, got dtype {y.dtype}")
        return rep

    dup = y.index[y.index.duplicated()]
    if len(dup):
        rep.errors.append(f"{len(dup)} duplicate date(s): {_fmt_dates(dup.unique())}")
    if not y.index.is_monotonic_increasing:
        rep.errors.append("dates are not in increasing order (sort the series first)")
    off = y.index[y.index != y.index.to_period("M").to_timestamp()]
    if len(off):
        rep.errors.append(f"{len(off)} date(s) not on the first of the month: {_fmt_dates(off)}")
    else:
        full = pd.date_range(y.index.min(), y.index.max(), freq="MS")
        missing = full.difference(y.index)
        if len(missing):
            rep.errors.append(f"{len(missing)} missing month(s): {_fmt_dates(missing)}")

    vals = y.to_numpy(dtype=float)
    nan, inf = np.isnan(vals), np.isinf(vals)
    if nan.any():
        rep.errors.append(f"{int(nan.sum())} missing value(s) (NaN) on: {_fmt_dates(y.index[nan])}")
    if inf.any():
        rep.errors.append(f"{int(inf.sum())} infinite value(s) on: {_fmt_dates(y.index[inf])}")
    if len(y) < min_length:
        rep.errors.append(f"only {len(y)} months of history; need at least {min_length} "
                          f"(two full seasons of {season_length}) to fit seasonal models")

    finite = np.isfinite(vals)
    nonpos = finite & (vals <= 0)
    if nonpos.any():
        rep.warnings.append(f"{int(nonpos.sum())} zero/negative value(s) on {_fmt_dates(y.index[nonpos])}: "
                            "multiplicative Holt-Winters will be skipped and MAPE is undefined there")
    if rep.ok:
        rep.outliers = find_outliers(y.astype(float), season_length, outlier_threshold)
        if rep.outliers:
            rep.warnings.append(f"{len(rep.outliers)} possible outlier(s) (robust z > {outlier_threshold}): "
                                + ", ".join(f"{o['date']} = {o['value']:g} vs ~{o['expected']:g} expected"
                                            for o in rep.outliers[:6]))
    return rep


def check_series(y, name: str | None = None, **kw) -> ValidationReport:
    """validate_series, but raise DataValidationError if there are any hard errors."""
    rep = validate_series(y, name, **kw)
    if not rep.ok:
        raise DataValidationError(rep.series, rep.errors)
    return rep


def read_csv_series(path: str, date_col: str, value_col: str) -> pd.Series:
    """Load a monthly series from a CSV without fixing anything, so validation sees the raw data."""
    df = pd.read_csv(path)
    for c in (date_col, value_col):
        if c not in df.columns:
            raise KeyError(f"column {c!r} not in {path}; found {list(df.columns)}")
    idx = pd.DatetimeIndex(pd.to_datetime(df[date_col], errors="raise"))
    return pd.Series(pd.to_numeric(df[value_col], errors="coerce").to_numpy(), index=idx, name=value_col)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Validate monthly series before training.")
    p.add_argument("--csv")
    p.add_argument("--date-col", default="date")
    p.add_argument("--value-col", default="value")
    a = p.parse_args(argv)
    if a.csv:
        reports = [validate_series(read_csv_series(a.csv, a.date_col, a.value_col), name=a.csv)]
    else:
        from .data import SERIES, load_series
        reports = [validate_series(load_series(s), s) for s in sorted(SERIES)]
    for r in reports:
        print(json.dumps(r.to_dict()))
    return 0 if all(r.ok for r in reports) else 1


if __name__ == "__main__":
    sys.exit(main())
