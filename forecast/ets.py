"""Exponential smoothing (ETS) forecasters, implemented from scratch with numpy + scipy.optimize.

Five members of the family, all special cases of one damped Holt-Winters recursion:

    simple (SES)         level only                          y_hat(t+h) = l_t
    holt                 level + linear trend                y_hat(t+h) = l_t + h * b_t
    holt_damped          level + damped trend                y_hat(t+h) = l_t + (phi + ... + phi^h) * b_t
    holt_winters_add     level + trend + additive season     y_hat(t+h) = l_t + h * b_t + s_{t+h-m}
    holt_winters_mul     level + trend + multiplicative      y_hat(t+h) = (l_t + h * b_t) * s_{t+h-m}
                         season (season scales with level)

Update equations (Hyndman & Athanasopoulos, "Forecasting: Principles and Practice", ch. 8), with
phi = 1 for undamped trends and "-" / "+" read as "/" / "*" for the multiplicative season:

    l_t = alpha * (y_t - s_{t-m}) + (1 - alpha) * (l_{t-1} + phi * b_{t-1})
    b_t = beta  * (l_t - l_{t-1}) + (1 - beta)  * phi * b_{t-1}
    s_t = gamma * (y_t - l_{t-1} - phi * b_{t-1}) + (1 - gamma) * s_{t-m}

The smoothing weights (alpha, beta, gamma, and phi for the damped trend) are chosen by minimising the
sum of squared one-step-ahead errors on the training data (L-BFGS-B inside bounds, started from the
best point of a small grid so the fit is deterministic). alpha/beta/gamma live in (0, 1); phi lives in
[0.8, 0.98], the usual range: below 0.8 the trend dies almost at once, above 0.98 it is barely damped.
Initial states use the standard heuristic: level = mean of the first season, trend = average change
between the first two seasons, season = first season minus (or divided by) that trend line, all placed
at time -1, just before the first observation.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from scipy.optimize import minimize

KINDS = ("simple", "holt", "holt_damped", "holt_winters_add", "holt_winters_mul")
_GRID = (0.05, 0.2, 0.5, 0.8)
_PHI_GRID = (0.8, 0.9, 0.98)
_PHI_BOUNDS = (0.8, 0.98)
_EPS = 1e-4  # keep weights strictly inside (0, 1)


def initial_states(y: np.ndarray, trend: bool, m: int | None,
                   seasonal: str = "add") -> tuple[float, float, np.ndarray]:
    """Heuristic starting states *at time -1* (just before the first observation), so the very first
    one-step forecast already lines up with y[0]. Additive season sums to 0, multiplicative averages 1."""
    if m:
        slope = float((y[m:2 * m].mean() - y[:m].mean()) / m) if trend else 0.0
        center = (m - 1) / 2                      # the first season's mean sits at its middle
        mean = float(y[:m].mean())
        level = mean - slope * (center + 1)
        line = mean + slope * (np.arange(m) - center)
        season = y[:m] / line if seasonal == "mul" else y[:m] - line   # detrended
    else:
        slope = float(y[1] - y[0]) if trend else 0.0
        level = float(y[0]) - slope
        season = np.zeros(0)
    return level, slope, np.asarray(season, dtype=float)


def damped_sum(phi: float, horizon: int) -> np.ndarray:
    """phi + phi^2 + ... + phi^h for h = 1..horizon (equals h when phi = 1)."""
    return np.cumsum(phi ** np.arange(1, horizon + 1))


def smooth(y, alpha: float, beta: float = 0.0, gamma: float = 0.0, *, trend: bool = False,
           m: int | None = None, init: tuple | None = None, phi: float = 1.0, seasonal: str = "add"):
    """Run the smoothing recursions over y.

    Returns (sse of one-step-ahead errors, final level, final slope, last m seasonal states).
    For the multiplicative season a non-positive level forecast makes the model invalid: sse is inf."""
    y = np.asarray(y, dtype=float)
    mul = bool(m) and seasonal == "mul"
    level, slope, season = init if init is not None else initial_states(y, trend, m, seasonal)
    s = list(season)
    sse = 0.0
    for t, yt in enumerate(y):
        base = level + phi * slope               # level + trend part of the forecast made at t-1
        if mul:
            st = s[t]                            # s_{t-m}
            if base <= 0 or st <= 0:
                return np.inf, level, slope, np.asarray(s[-m:])
            err = yt - base * st
            new_level = alpha * (yt / st) + (1 - alpha) * base
            s.append(gamma * (yt / base) + (1 - gamma) * st)
        else:
            st = s[t] if m else 0.0
            err = yt - (base + st)
            new_level = alpha * (yt - st) + (1 - alpha) * base
            if m:
                s.append(gamma * (yt - base) + (1 - gamma) * st)
        sse += err * err
        if trend:
            slope = beta * (new_level - level) + (1 - beta) * phi * slope
        level = new_level
    return sse, level, slope, (np.asarray(s[-m:]) if m else np.zeros(0))


class ETSForecaster:
    """Exponential smoothing forecaster with the same fit/predict interface as the other models."""

    def __init__(self, kind: str = "holt_winters_add", season_length: int = 12):
        if kind not in KINDS:
            raise ValueError(f"unknown ETS kind {kind!r}; choose from {KINDS}")
        self.kind, self.m = kind, season_length

    @property
    def trend(self) -> bool:
        return self.kind != "simple"

    @property
    def damped(self) -> bool:
        return self.kind == "holt_damped"

    @property
    def seasonal(self) -> str | None:
        return {"holt_winters_add": "add", "holt_winters_mul": "mul"}.get(self.kind)

    def _n_params(self) -> int:
        return 1 + self.trend + bool(self.seasonal)

    def fit(self, y: pd.Series) -> "ETSForecaster":
        need = 2 * self.m if self.seasonal else (3 if self.trend else 2)
        if len(y) < need:
            raise ValueError(f"{self.kind} needs at least {need} observations, got {len(y)}")
        v = y.to_numpy(dtype=float)
        if not np.isfinite(v).all():
            raise ValueError("series contains NaN or inf")
        if self.seasonal == "mul" and (v <= 0).any():
            raise ValueError("multiplicative seasonality needs a strictly positive series")
        m = self.m if self.seasonal else None
        init = initial_states(v, self.trend, m, self.seasonal or "add")
        k = self._n_params()

        def unpack(p):
            w = list(p[:k]) + [0.0] * (3 - k)
            return w[0], w[1], w[2], (float(p[k]) if self.damped else 1.0)

        def objective(p):
            a, b, g, phi = unpack(p)
            return smooth(v, a, b, g, trend=self.trend, m=m, init=init, phi=phi, seasonal=self.seasonal or "add")[0]

        grids = [_GRID] * k + ([_PHI_GRID] if self.damped else [])
        bounds = [(_EPS, 1 - _EPS)] * k + ([_PHI_BOUNDS] if self.damped else [])
        start = np.array(min(itertools.product(*grids), key=objective))
        res = minimize(objective, start, method="L-BFGS-B", bounds=bounds)
        best = res.x if np.isfinite(res.fun) and res.fun <= objective(start) else start
        if not np.isfinite(objective(best)):
            raise ValueError(f"{self.kind} could not be fitted: forecasts went non-positive for every weight tried")
        self.alpha_, self.beta_, self.gamma_, self.phi_ = (float(x) for x in unpack(best))
        self.sse_, self.level_, self.slope_, self.season_ = smooth(
            v, self.alpha_, self.beta_, self.gamma_, trend=self.trend, m=m, init=init,
            phi=self.phi_, seasonal=self.seasonal or "add")
        self.n_obs_ = len(v)
        self.last_date_ = y.index[-1]
        return self

    @property
    def params(self) -> dict:
        p = {"alpha": round(self.alpha_, 4)}
        if self.trend:
            p["beta"] = round(self.beta_, 4)
        if self.seasonal:
            p["gamma"] = round(self.gamma_, 4)
        if self.damped:
            p["phi"] = round(self.phi_, 4)
        return p

    def predict(self, horizon: int) -> pd.Series:
        h = np.arange(1, horizon + 1)
        vals = self.level_ + damped_sum(self.phi_, horizon) * self.slope_
        if self.seasonal:
            # season_ holds the last m seasonal states in time order; step h reuses s_{n+h-m}
            s = self.season_[(h - 1) % self.m]
            vals = vals * s if self.seasonal == "mul" else vals + s
        idx = pd.date_range(self.last_date_, periods=horizon + 1, freq="MS")[1:]
        return pd.Series(vals, index=idx)
