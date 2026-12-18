# Changelog

## [0.6.0] - 2026-12-17
### Added
- `forecast/drift.py`: compare a live window `(date, actual, predicted, lower?, upper?)` with the registered model's backtest MAPE, RMSE and expected interval coverage. Reports `live_mape`, `live_rmse`, `live_bias` (mean signed percentage error), `live_coverage`, `mape_ratio`, `rmse_ratio` and per-point residuals.
- Status is `ok`, `warning` or `alert`. Warning at a MAPE or RMSE ratio ≥ 1.5, |bias| ≥ 10%, or coverage < 65%. Alert at a ratio ≥ 2 or coverage < 50%. A backtest metric of 0 ratios to 1 when live is also 0, and to an alert otherwise. Each report includes the rules that fired and a retrain recommendation. Thresholds are in `config.toml` `[drift]` and overridable per call.
- CLI: `python -m forecast.drift --series retail_sales --csv live.csv` (or pass `--backtest-mape` and `--backtest-rmse`). `--json` prints the report. Exit code 2 on alert, 1 on warning, so a scheduled job can gate on it.
- `POST /drift/check` looks up the registered baseline (404 for an unknown series or a series with no artifact) and returns the same report.
- Live demo: a Drift monitor panel per series, fed by real `check_drift` runs on the 12 months after the training cutoff and on that same forecast with actuals raised 30%.
- 13 new tests (76 total).

## [0.5.0] - 2026-12-09
### Added
- `forecast/validation.py`: data validation on load. Hard errors (all listed at once, with dates) for missing months,
  NaN/infinite values, duplicate or unsorted dates, dates not on the 1st of the month, non-numeric values and less than
  two seasons of history. Warnings for zero/negative values and for outliers, found with a modified z-score
  (Iglewicz & Hoaglin, threshold 3.5) on the residual after a rolling-median trend and a median seasonal profile;
  positive series are scored on the log scale so growing multiplicative seasonality isn't flagged.
- `python -m forecast.train` refuses bad data with a `DataValidationError` (a `ValueError`) and stores the report in
  the registry as `metrics.data_quality`.
- `GET /data-quality/{series}` and a CLI for your own files:
  `python -m forecast.validation --csv sales.csv --date-col month --value-col revenue` (exit code 1 on errors).
- Live demo: a "Data checks before training" panel per series, and a messy copy of retail sales (one month missing,
  one blank, one ×1.35 spike) showing the errors that stop training and the spike still flagged after the gaps are filled.
- 13 new tests (63 total). The three built-in series pass with zero outliers; a ×1.4 spike is the only point flagged.

## [0.4.0] - 2026-12-01
### Added
- `forecast/ets.py`: **multiplicative Holt-Winters** (`ets_hw_mul`, season scales with the level; rejects non-positive series)
  and **damped-trend Holt** (`ets_holt_damped`, damping factor φ fitted in [0.8, 0.98] alongside α/β). One shared
  recursion now covers all 5 ETS kinds; `damped_sum()` gives the φ + … + φʰ forecast multiplier.
- Both are selection candidates (7 in total) in `config.toml`, the API `model` field and the live demo.
- 7 new tests (50 total): hand-computed multiplicative recursion, damped-sum closed form, multiplicative recovers a
  trend × season series within 0.1% (additive misses by >2%), damped trend levels off and beats Holt on a saturating
  series by >2x, positivity check, e-commerce selection + interval coverage.
### Changed
- Auto-selection now ships Holt-Winters multiplicative for e-commerce (backtest MAPE 4.54% → 4.19%; 12-month holdout
  5.08% → 4.28%) and retail (0.94% → 0.91%); energy keeps Holt-Winters additive (1.54% vs 1.55%). Production versions:
  `ets_hw_mul-4531438972` (retail, e-commerce) and `ets_hw_add-705b00b4ca` (energy).
- Retail Holt-Winters additive backtest MAPE prints as 0.94% instead of 0.95% (same model; floating-point order in the
  shared recursion moved the third decimal across the rounding boundary).

## [0.3.0] - 2026-11-21
### Added
- `forecast/ets.py`: exponential smoothing written from scratch: simple (SES), Holt linear trend and additive
  Holt-Winters, with smoothing weights fitted by minimising one-step-ahead squared error (grid start + L-BFGS-B).
- `forecast/selection.py`: automatic model selection. All 5 candidates get the same rolling backtest and the lowest
  MAPE (or sMAPE/RMSE) wins per series. CLI: `python -m forecast.selection`.
- sMAPE metric in every backtest.
- `[model] name = "auto"` + `[selection]` section in `config.toml`; `python -m forecast.train --model ...` to pin a model.
- The registry stores the selection leaderboard with the model; the API adds `GET /models/{series}` and an optional
  `model` field on `POST /forecast` (default `auto`), and the response now includes `model`.
- Live demo: all 5 models, the auto-selected model (chosen on the training window only) drawn with its 80% band,
  a sMAPE column and a selection leaderboard.
- 14 new tests (43 total).
### Changed
- Holt-Winters additive is auto-selected for all three demo series (backtest MAPE 0.95% / 4.54% / 1.54% for
  retail / e-commerce / energy, vs 1.34% / 8.73% / 1.94% for GBM). Production version is now `ets_hw_add-705b00b4ca`.

## [0.2.0] - 2026-11-19
### Added
- `forecast/intervals.py`: split conformal prediction intervals (per-step relative errors from 12 past origins,
  finite-sample conformal quantile, non-decreasing width), plus a `coverage` metric.
- `[intervals]` section in `config.toml` (`level = 0.8`, `n_origins = 12`).
- Training saves the interval calibration with each registered model; `/forecast` returns `lower`, `upper`
  and `interval_level` for every point.
- Live demo: shaded 80% band for the GBM model in both views and a holdout coverage KPI.
- 9 new tests (29 total).

## [0.1.0] - 2026-10-28
### Added
- MVP: seasonal-naive baseline, GBM with lag features, rolling-origin backtests, config-hash versioning,
  file registry, FastAPI `/forecast`, Docker, CI and the GitHub Pages live demo.
