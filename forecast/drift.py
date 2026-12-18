"""Drift monitoring: compare a live window of forecast errors with the backtest baseline.

A model that was fine in the backtest can go quiet-wrong in production when the series
changes regime. This module scores a batch of live observations (what actually happened
versus what the model predicted, and whether it landed inside the prediction interval)
against the MAPE, RMSE and expected coverage stored with the registered model.

Status is one of "ok", "warning" or "alert". Thresholds are explicit so the reason
for an alert is the same thing a person can read off the report:

  warning  mape_ratio >= 1.5 or rmse_ratio >= 1.5 or |bias| >= 10% or coverage < 65%
  alert    mape_ratio >= 2.0 or rmse_ratio >= 2.0 or coverage < 50%

`live_bias` is the mean signed percentage error as a fraction, mean((actual - predicted) / actual).
Positive means the forecast ran low. MAPE and RMSE use the same definitions as the backtest,
so the ratios are live / backtest. A backtest metric of 0 ratios to 1 when live is also 0,
and to infinity when live is not (that is an alert).

    python -m forecast.drift --series retail_sales --csv live.csv
    python -m forecast.drift --csv live.csv --backtest-mape 0.91 --backtest-rmse 4.2 --json

Exit codes (so a scheduled job can gate on alert): 0 ok, 1 warning, 2 alert, 3 the check
could not run.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .backtest import mape, rmse
from .intervals import coverage as interval_coverage

_EXIT = {"ok": 0, "warning": 1, "alert": 2}


@dataclass(frozen=True)
class DriftThresholds:
    """Cut-offs for live / backtest ratios, absolute bias, and interval coverage.

    Coverage thresholds are absolute (0.65 means 65% of actuals inside the band),
    and alert is the worse side, so alert <= warning. Ratio thresholds go the other
    way: alert >= warning.
    """

    mape_ratio_warning: float = 1.5
    mape_ratio_alert: float = 2.0
    rmse_ratio_warning: float = 1.5
    rmse_ratio_alert: float = 2.0
    bias_warning: float = 0.10
    coverage_warning: float = 0.65
    coverage_alert: float = 0.50

    def __post_init__(self) -> None:
        named = (
            ("mape_ratio_warning", self.mape_ratio_warning),
            ("mape_ratio_alert", self.mape_ratio_alert),
            ("rmse_ratio_warning", self.rmse_ratio_warning),
            ("rmse_ratio_alert", self.rmse_ratio_alert),
            ("bias_warning", self.bias_warning),
            ("coverage_warning", self.coverage_warning),
            ("coverage_alert", self.coverage_alert),
        )
        for name, value in named:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be a finite number")
        if self.mape_ratio_warning <= 0 or self.rmse_ratio_warning <= 0:
            raise ValueError("ratio warning thresholds must be > 0")
        if self.mape_ratio_alert < self.mape_ratio_warning:
            raise ValueError("mape_ratio_alert must be >= mape_ratio_warning")
        if self.rmse_ratio_alert < self.rmse_ratio_warning:
            raise ValueError("rmse_ratio_alert must be >= rmse_ratio_warning")
        if self.bias_warning < 0:
            raise ValueError("bias_warning must be >= 0")
        if not 0 <= self.coverage_alert <= self.coverage_warning <= 1:
            raise ValueError("coverage thresholds must satisfy 0 <= alert <= warning <= 1")


@dataclass(frozen=True)
class Baseline:
    """Backtest metrics the live window is compared with. `mape` is in percent, matching backtest.py."""

    mape: float
    rmse: float
    expected_coverage: float = 0.80
    series: str | None = None
    model_version: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.mape, bool) or not isinstance(self.mape, (int, float)) or not math.isfinite(self.mape) or self.mape < 0:
            raise ValueError("backtest MAPE must be a finite number >= 0")
        if isinstance(self.rmse, bool) or not isinstance(self.rmse, (int, float)) or not math.isfinite(self.rmse) or self.rmse < 0:
            raise ValueError("backtest RMSE must be a finite number >= 0")
        if (isinstance(self.expected_coverage, bool) or not isinstance(self.expected_coverage, (int, float))
                or not math.isfinite(self.expected_coverage) or not 0 < self.expected_coverage <= 1):
            raise ValueError("expected coverage must be in (0, 1]")


@dataclass
class DriftReport:
    status: str
    n: int
    live_mape: float
    live_rmse: float
    live_bias: float
    live_coverage: float | None
    backtest_mape: float
    backtest_rmse: float
    expected_coverage: float
    mape_ratio: float
    rmse_ratio: float
    residuals: list[dict]
    reasons: list[str]
    recommendation: str
    signals: list[str]
    thresholds: DriftThresholds
    series: str | None = None
    model_version: str | None = None

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "series": self.series,
            "model_version": self.model_version,
            "n": self.n,
            "live_mape": _num(self.live_mape, 4),
            "live_rmse": _num(self.live_rmse, 4),
            "live_bias": _num(self.live_bias, 6),
            "live_coverage": _num(self.live_coverage, 4),
            "backtest_mape": _num(self.backtest_mape, 4),
            "backtest_rmse": _num(self.backtest_rmse, 4),
            "expected_coverage": _num(self.expected_coverage, 4),
            "mape_ratio": _num(self.mape_ratio, 4),
            "rmse_ratio": _num(self.rmse_ratio, 4),
            "signals": list(self.signals),
            "reasons": list(self.reasons),
            "recommendation": self.recommendation,
            "thresholds": {k: _num(v, 4) for k, v in asdict(self.thresholds).items()},
            "residuals": [_residual_dict(row) for row in self.residuals],
        }


def thresholds_from_config(cfg=None) -> DriftThresholds:
    """Thresholds from config.toml's [drift] section, so ops can tune them without a code change."""
    if cfg is None:
        from .config import load_config
        cfg = load_config()
    return DriftThresholds(
        mape_ratio_warning=cfg.drift_mape_ratio_warning,
        mape_ratio_alert=cfg.drift_mape_ratio_alert,
        rmse_ratio_warning=cfg.drift_rmse_ratio_warning,
        rmse_ratio_alert=cfg.drift_rmse_ratio_alert,
        bias_warning=cfg.drift_bias_warning,
        coverage_warning=cfg.drift_coverage_warning,
        coverage_alert=cfg.drift_coverage_alert,
    )


def load_baseline(series: str, root=None) -> Baseline:
    """Backtest MAPE/RMSE and interval level from the latest registered model for `series`."""
    from . import registry

    root = registry.ARTIFACTS if root is None else root
    try:
        _, meta = registry.load_latest(series, root)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"no registered model for series {series!r} under {root}. Run python -m forecast.train."
        ) from exc
    metrics = (meta.get("metrics") or {}).get("model") or {}
    if "mape" not in metrics or "rmse" not in metrics:
        raise ValueError(f"registered model for {series!r} has no backtest MAPE/RMSE")
    level = float((meta.get("intervals") or {}).get("level", 0.8))
    return Baseline(mape=float(metrics["mape"]), rmse=float(metrics["rmse"]), expected_coverage=level,
                    series=series, model_version=meta.get("version"))


def check_drift(observations, baseline: Baseline, thresholds: DriftThresholds | None = None) -> DriftReport:
    """Score `observations` against `baseline` and classify ok / warning / alert.

    Each observation needs date, actual and predicted. lower and upper are optional;
    when both are present on every row, live_coverage is the share of actuals inside
    the band. Raises ValueError on empty input, non-finite numbers, actuals of 0
    (MAPE and bias undefined) or invalid bounds.
    """
    if not isinstance(baseline, Baseline):
        raise TypeError("baseline must be a Baseline")
    thresholds = thresholds or DriftThresholds()
    frame = _frame(observations)
    actual = frame["actual"].to_numpy(dtype=float)
    predicted = frame["predicted"].to_numpy(dtype=float)
    lower, upper = _bounds(frame)

    live_mape = mape(actual, predicted)
    live_rmse = rmse(actual, predicted)
    pct = (actual - predicted) / actual
    live_bias = float(np.mean(pct))
    live_coverage = None if lower is None else interval_coverage(actual, lower, upper)
    mape_ratio = _ratio(live_mape, baseline.mape)
    rmse_ratio = _ratio(live_rmse, baseline.rmse)

    residuals = []
    for i, date in enumerate(frame["date"]):
        inside = None if lower is None else bool(lower[i] <= actual[i] <= upper[i])
        residuals.append({
            "date": date,
            "actual": float(actual[i]),
            "predicted": float(predicted[i]),
            "residual": float(actual[i] - predicted[i]),
            "pct_error": float(pct[i]),
            "inside": inside,
        })

    signals: list[str] = []
    reasons: list[str] = []

    def breach(signal: str, is_alert: bool, message: str) -> None:
        signals.append(signal)
        reasons.append(message)
        breach.alert = breach.alert or is_alert
        breach.warn = True

    breach.alert = False
    breach.warn = False

    ratio_hit = _ratio_breach("MAPE", mape_ratio, live_mape, baseline.mape,
                              thresholds.mape_ratio_warning, thresholds.mape_ratio_alert, "%")
    if ratio_hit is not None:
        breach("mape_ratio", *ratio_hit)
    ratio_hit = _ratio_breach("RMSE", rmse_ratio, live_rmse, baseline.rmse,
                              thresholds.rmse_ratio_warning, thresholds.rmse_ratio_alert, "")
    if ratio_hit is not None:
        breach("rmse_ratio", *ratio_hit)
    if abs(live_bias) >= thresholds.bias_warning:
        direction = "under-forecasting, actuals above the forecast" if live_bias > 0 else "over-forecasting, actuals below the forecast"
        breach("bias", False, f"Mean bias is {live_bias:+.1%}, at or above ±{thresholds.bias_warning:.0%} ({direction}).")
    if live_coverage is not None and live_coverage < thresholds.coverage_warning:
        is_alert = live_coverage < thresholds.coverage_alert
        line = "alert" if is_alert else "warning"
        cut = thresholds.coverage_alert if is_alert else thresholds.coverage_warning
        breach("coverage", is_alert,
               f"Interval coverage {live_coverage:.0%} is below the {line} threshold {cut:.0%} "
               f"(expected {baseline.expected_coverage:.0%}).")

    if breach.alert:
        status = "alert"
    elif breach.warn:
        status = "warning"
    else:
        status = "ok"
        reasons.append(_ok_reason(live_mape, baseline.mape, mape_ratio, rmse_ratio, live_bias, live_coverage, baseline.expected_coverage))

    return DriftReport(
        status=status, n=len(frame), live_mape=live_mape, live_rmse=live_rmse, live_bias=live_bias,
        live_coverage=live_coverage, backtest_mape=baseline.mape, backtest_rmse=baseline.rmse,
        expected_coverage=baseline.expected_coverage, mape_ratio=mape_ratio, rmse_ratio=rmse_ratio,
        residuals=residuals, reasons=reasons, recommendation=_recommendation(status, signals, live_bias),
        signals=signals, thresholds=thresholds, series=baseline.series, model_version=baseline.model_version,
    )


def build_drift_scenarios(observations, baseline: Baseline, shift: float = 1.30,
                          thresholds: DriftThresholds | None = None) -> dict:
    """A healthy live window beside the same forecasts with actuals scaled by `shift`.

    The shifted window is a level regime change: predictions and interval bounds stay
    put, demand does not. Both reports come from check_drift, so the demo cannot drift
    from the engine.
    """
    if isinstance(shift, bool) or not isinstance(shift, (int, float)) or not math.isfinite(float(shift)) or shift <= 0:
        raise ValueError("shift must be a finite number > 0")
    frame = _frame(observations)
    healthy = check_drift(frame, baseline, thresholds)
    drifted = frame.copy()
    drifted["actual"] = drifted["actual"].astype(float) * float(shift)
    drifted_rep = check_drift(drifted, baseline, thresholds)
    return {
        "shift": float(shift),
        "baseline": {"mape": baseline.mape, "rmse": baseline.rmse, "expected_coverage": baseline.expected_coverage},
        "healthy": healthy.to_dict(),
        "drifted": drifted_rep.to_dict(),
    }


def format_report(rep: DriftReport) -> str:
    cov = "n/a" if rep.live_coverage is None else f"{rep.live_coverage:.0%}"
    lines = []
    if rep.series:
        model = f"   model: {rep.model_version}" if rep.model_version else ""
        lines.append(f"series: {rep.series}{model}")
    lines.extend([
        f"status: {rep.status}",
        f"live MAPE: {rep.live_mape:.2f}%   backtest MAPE: {rep.backtest_mape:.2f}%   ratio: {_fmt_ratio(rep.mape_ratio)}",
        f"live RMSE: {rep.live_rmse:.4g}   backtest RMSE: {rep.backtest_rmse:.4g}   ratio: {_fmt_ratio(rep.rmse_ratio)}",
        f"bias: {rep.live_bias:+.1%}",
        f"coverage: {cov}   expected: {rep.expected_coverage:.0%}",
        "reasons:",
        *(f"  - {reason}" for reason in rep.reasons),
        f"recommendation: {rep.recommendation}",
    ])
    return "\n".join(lines)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Compare live forecast errors with the backtest baseline.")
    p.add_argument("--csv", required=True, help="observations with columns date, actual, predicted, and optional lower, upper")
    p.add_argument("--series", help="registered series whose backtest MAPE, RMSE and interval level are the baseline")
    p.add_argument("--backtest-mape", type=float, help="explicit backtest MAPE in percent (overrides --series)")
    p.add_argument("--backtest-rmse", type=float, help="explicit backtest RMSE (overrides --series)")
    p.add_argument("--expected-coverage", type=float, help="expected interval coverage, default 0.80 or the registered level")
    p.add_argument("--json", action="store_true", help="print the report as one JSON object")
    p.add_argument("--mape-ratio-warning", type=float)
    p.add_argument("--mape-ratio-alert", type=float)
    p.add_argument("--rmse-ratio-warning", type=float)
    p.add_argument("--rmse-ratio-alert", type=float)
    p.add_argument("--bias-warning", type=float)
    p.add_argument("--coverage-warning", type=float)
    p.add_argument("--coverage-alert", type=float)
    args = p.parse_args(argv)
    try:
        baseline = _baseline_from_args(args)
        thresholds = _thresholds_from_args(args)
        frame = pd.read_csv(args.csv)
        frame.columns = [str(c).strip().lower() for c in frame.columns]
        report = check_drift(frame, baseline, thresholds)
    except (ValueError, FileNotFoundError, OSError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
    if args.json:
        print(json.dumps(report.to_dict()))
    else:
        print(format_report(report))
    return _EXIT[report.status]


def _baseline_from_args(args) -> Baseline:
    if args.series:
        baseline = load_baseline(args.series)
        mape_v = baseline.mape if args.backtest_mape is None else args.backtest_mape
        rmse_v = baseline.rmse if args.backtest_rmse is None else args.backtest_rmse
        cov = baseline.expected_coverage if args.expected_coverage is None else args.expected_coverage
        if (mape_v, rmse_v, cov) == (baseline.mape, baseline.rmse, baseline.expected_coverage):
            return baseline
        return Baseline(mape=mape_v, rmse=rmse_v, expected_coverage=cov, series=baseline.series,
                        model_version=baseline.model_version)
    if args.backtest_mape is None or args.backtest_rmse is None:
        raise ValueError("provide --series or both --backtest-mape and --backtest-rmse")
    cov = 0.80 if args.expected_coverage is None else args.expected_coverage
    return Baseline(mape=args.backtest_mape, rmse=args.backtest_rmse, expected_coverage=cov)


def _thresholds_from_args(args) -> DriftThresholds:
    base = thresholds_from_config()
    overrides = {
        "mape_ratio_warning": args.mape_ratio_warning,
        "mape_ratio_alert": args.mape_ratio_alert,
        "rmse_ratio_warning": args.rmse_ratio_warning,
        "rmse_ratio_alert": args.rmse_ratio_alert,
        "bias_warning": args.bias_warning,
        "coverage_warning": args.coverage_warning,
        "coverage_alert": args.coverage_alert,
    }
    overrides = {k: v for k, v in overrides.items() if v is not None}
    if not overrides:
        return base
    from dataclasses import replace
    return replace(base, **overrides)


def _frame(observations) -> pd.DataFrame:
    if isinstance(observations, pd.DataFrame):
        df = observations.copy()
    else:
        try:
            rows = list(observations)
        except TypeError as exc:
            raise ValueError("observations must be a table of date, actual, predicted rows") from exc
        if len(rows) == 0:
            raise ValueError("observations are empty")
        df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("observations are empty")
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in ("date", "actual", "predicted") if c not in df.columns]
    if missing:
        raise ValueError("observations missing column(s): " + ", ".join(missing))
    dates = []
    for value in df["date"]:
        try:
            stamp = pd.Timestamp(value)
        except (ValueError, TypeError) as exc:
            raise ValueError(f"invalid date {value!r}") from exc
        if pd.isna(stamp):
            raise ValueError("observations contain a missing date")
        dates.append(str(stamp.date()))
    out = pd.DataFrame({
        "date": dates,
        "actual": _finite_column(df, "actual", dates),
        "predicted": _finite_column(df, "predicted", dates),
    })
    if "lower" in df.columns or "upper" in df.columns:
        if "lower" not in df.columns or "upper" not in df.columns:
            raise ValueError("invalid bounds: provide both lower and upper, or neither")
        out["lower"] = pd.to_numeric(df["lower"], errors="coerce").to_numpy(dtype=float)
        out["upper"] = pd.to_numeric(df["upper"], errors="coerce").to_numpy(dtype=float)
    if np.any(out["actual"].to_numpy() == 0):
        raise ValueError("MAPE and bias are undefined when actuals contain 0")
    return out.reset_index(drop=True)


def _finite_column(df: pd.DataFrame, column: str, dates: list[str]) -> np.ndarray:
    values = pd.to_numeric(df[column], errors="coerce").to_numpy(dtype=float)
    bad = ~np.isfinite(values)
    if bad.any():
        when = ", ".join(dates[i] for i in np.flatnonzero(bad)[:6])
        raise ValueError(f"non-finite {column} on: {when}")
    return values


def _bounds(frame: pd.DataFrame) -> tuple[np.ndarray | None, np.ndarray | None]:
    if "lower" not in frame.columns:
        return None, None
    lower = frame["lower"].to_numpy(dtype=float)
    upper = frame["upper"].to_numpy(dtype=float)
    missing = ~np.isfinite(lower) | ~np.isfinite(upper)
    if missing.all():
        return None, None
    if missing.any():
        when = ", ".join(frame["date"].iloc[i] for i in np.flatnonzero(missing)[:6])
        raise ValueError(f"invalid bounds: lower and upper must both be finite on every row (missing on {when})")
    crossed = lower > upper
    if crossed.any():
        when = ", ".join(frame["date"].iloc[i] for i in np.flatnonzero(crossed)[:6])
        raise ValueError(f"invalid bounds: lower exceeds upper on: {when}")
    return lower, upper


def _ratio(live: float, base: float) -> float:
    """live / base. Both zero means nothing changed (ratio 1). A zero baseline with live error diverges."""
    if base == 0:
        return 1.0 if live == 0 else math.inf
    return float(live / base)


def _ratio_breach(name: str, ratio: float, live: float, base: float, warn: float, alert: float,
                  suffix: str) -> tuple[bool, str] | None:
    live_s, base_s = _fmt_metric(live, suffix), _fmt_metric(base, suffix)
    if math.isinf(ratio):
        return True, (f"{name} ratio is undefined: live {name} is {live_s} but the backtest {name} is 0. "
                      "Treated as an alert.")
    if ratio >= alert:
        level, cut, is_alert = "alert", alert, True
    elif ratio >= warn:
        level, cut, is_alert = "warning", warn, False
    else:
        return None
    return is_alert, (f"{name} ratio {ratio:.2f} is at or above the {level} threshold {cut:.2f} "
                      f"(live {live_s} vs backtest {base_s}).")


def _fmt_metric(value: float, suffix: str) -> str:
    if suffix == "%":
        return f"{value:.2f}{suffix}"
    return f"{value:.4g}"


def _fmt_ratio(value: float) -> str:
    if not math.isfinite(value):
        return "inf"
    return f"{value:.2f}"


def _ok_reason(live_mape, backtest_mape, mape_ratio, rmse_ratio, bias, coverage, expected) -> str:
    parts = [
        f"Live MAPE {live_mape:.2f}% vs backtest {backtest_mape:.2f}% (ratio {_fmt_ratio(mape_ratio)})",
        f"RMSE ratio {_fmt_ratio(rmse_ratio)}",
        f"bias {bias:+.1%}",
    ]
    if coverage is not None:
        parts.append(f"coverage {coverage:.0%} vs {expected:.0%} expected")
    return "Within thresholds: " + ", ".join(parts) + "."


def _recommendation(status: str, signals: list[str], bias: float) -> str:
    bias_note = ""
    if "bias" in signals:
        if bias > 0:
            bias_note = " Forecasts are running low: actuals are above the predictions."
        elif bias < 0:
            bias_note = " Forecasts are running high: actuals are below the predictions."
    if status == "ok":
        return ("No action. Live errors are in line with the backtest. "
                "Keep the registered model and score the next window the same way.")
    if status == "warning":
        return ("Watch this series." + bias_note + " Live error has crossed the warning line versus the backtest. "
                "Keep serving the current model, but schedule a retrain and only promote a version that beats it.")
    return ("Retrain before the next planning cycle." + bias_note + " Live error has diverged from the backtest. "
            "Fit on data that includes the new regime and promote the new version only if its backtest beats the current one.")


def _num(value, digits: int):
    if value is None:
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return round(number, digits)


def _residual_dict(row: dict) -> dict:
    return {
        "date": row["date"],
        "actual": round(row["actual"], 4),
        "predicted": round(row["predicted"], 4),
        "residual": round(row["residual"], 4),
        "pct_error": round(row["pct_error"], 6),
        "inside": row["inside"],
    }


if __name__ == "__main__":
    sys.exit(main())
