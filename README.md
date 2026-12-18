# Forecast: PoC → Production

[![CI](https://github.com/hrutishaa/forecast-poc-to-prod/actions/workflows/ci.yml/badge.svg)](https://github.com/hrutishaa/forecast-poc-to-prod/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**🔴 Live demo: https://hrutishaa.github.io/forecast-poc-to-prod/** (pick a series, drag the horizon, see which of 7 models the backtest auto-selected, compare it with the baseline against actuals, with an 80% prediction-interval band, and toggle a live window between healthy and drifted)

Most forecasting projects stop at a notebook with a nice chart. This repo goes further: it takes that notebook to something you can deploy, with
**a baseline you have to beat → leak-free features → rolling backtests → automatic model selection → prediction intervals → data validation → drift monitoring → versioned config → model registry → FastAPI `/forecast` → Docker → CI**.

| Series (monthly, 96 pts) | Seasonal-naive MAPE | GBM + lags MAPE | Holt-Winters add. MAPE | Holt-Winters mult. MAPE | Auto-selected | Error reduction vs baseline |
|---|---|---|---|---|---|---|
| retail_sales | 4.61% | 1.34% | 0.94% | **0.91%** | Holt-Winters multiplicative | −80% |
| ecommerce_orders | 13.16% | 8.73% | 4.54% | **4.19%** | Holt-Winters multiplicative | −68% |
| energy_demand | 1.95% | 1.94% | **1.54%** | 1.55% | Holt-Winters additive | −21% |

*3-fold rolling-origin backtest, 12-month horizon. These numbers are recomputed in CI.*

### Drift monitoring (v0.6)

A model can pass its backtest and still go wrong in production, quietly, when the series changes regime. `forecast/drift.py` scores a live window of `(date, actual, predicted, lower?, upper?)` against the **backtest MAPE, RMSE and expected interval coverage** stored with the registered model:

| | Rule |
|---|---|
| live MAPE, RMSE | same definitions as the backtest, so `mape_ratio = live / backtest` (a backtest of 0 stays a ratio of 1 when live is also 0, and is an alert otherwise) |
| live bias | mean of `(actual − predicted) / actual`. `+0.10` means actuals ran 10% above the forecast |
| live coverage | share of actuals inside the prediction interval, when bounds are present |
| warning | MAPE or RMSE ratio ≥ 1.5, \|bias\| ≥ 10%, or coverage < 65% |
| alert | MAPE or RMSE ratio ≥ 2, or coverage < 50% |

Thresholds live in `config.toml` under `[drift]` and can be overridden per call. Every report lists the rules that fired and a recommendation: keep the model, schedule a retrain, or retrain before trusting it. Alert is exit code **2**, so a cron job or CI step can gate on it.

```bash
python -m forecast.drift --series retail_sales --csv live.csv          # human-readable; exit 2 on alert
python -m forecast.drift --csv live.csv --backtest-mape 0.91 --backtest-rmse 4.2 --json
curl -X POST localhost:8000/drift/check -H 'Content-Type: application/json' \
  -d '{"series":"retail_sales","observations":[{"date":"2026-01-01","actual":100,"predicted":101,"lower":90,"upper":110}]}'
```

The live demo's Drift monitor panel runs this same check on two real windows per series: the 12 months right after the training cutoff, and that same forecast with actuals raised 30% (a level shift). Healthy stays **OK**; the regime shift comes back **ALERT** with a retrain recommendation.

### Data validation on load (v0.5)

Bad input is the most common way a forecast goes wrong in production, and it usually fails silently: a month missing from an export just shifts every lag feature by one. So training now checks the data first and **stops with a clear, dated error** instead of fitting on it:

| Check | Result |
|---|---|
| Missing months, blank (NaN) or infinite values | error: `1 missing month(s): 2021-05-01` |
| Duplicate, unsorted, or not-on-the-1st dates; non-numeric values | error |
| Less than two full seasons (24 months) of history | error |
| Zero/negative values | warning (multiplicative Holt-Winters and MAPE can't use them) |
| Outliers: modified z-score > 3.5 after removing trend + seasonality (log scale for positive data) | warning, with the value and what was expected |

```bash
python -m forecast.validation                                                # the built-in series: all pass, 0 outliers
python -m forecast.validation --csv sales.csv --date-col month --value-col revenue   # your own file, exit code 1 on errors
curl localhost:8000/data-quality/retail_sales                                # same report from the API
```

On a messy copy of retail sales (one month dropped, one value blanked, one month ×1.35) it reports `1 missing month(s): 2021-05-01` and `1 missing value(s) (NaN) on: 2023-02-01`; after filling the gaps it trains and still flags `2022-08-01 = 698.72 vs ~525.09 expected` for a person to look at. Seasonal peaks like retail's December jump are not flagged. The report is saved next to each model in the registry, and the live demo shows it.

### Damped trend + multiplicative Holt-Winters (v0.4)

Two more exponential-smoothing candidates, still written from scratch in `forecast/ets.py` on the same recursion:
- **Holt-Winters multiplicative** (`ets_hw_mul`): the seasonal swing is a *percentage* of the level, so it grows as the series grows
  (forecast = (level + trend) × season). That is how e-commerce, retail and most sales data behave. It refuses series with zeros or negatives.
- **Damped-trend Holt** (`ets_holt_damped`): the trend fades out over the horizon by a factor φ per step, fitted in [0.8, 0.98]
  (forecast = level + (φ + φ² + … + φʰ) × trend), so long-range forecasts level off instead of running away in a straight line.

Selection now ranks **7 candidates** per series (3-fold rolling backtest, MAPE):

| Rank | retail_sales | ecommerce_orders | energy_demand |
|---|---|---|---|
| 1 | **HW multiplicative 0.91%** | **HW multiplicative 4.19%** | **HW additive 1.54%** |
| 2 | HW additive 0.94% | HW additive 4.54% | HW multiplicative 1.55% |
| 3 | GBM + lags 1.34% | GBM + lags 8.73% | GBM + lags 1.94% |
| 4 | ETS simple 3.70% | Seasonal naive 13.16% | Seasonal naive 1.95% |
| 5 | Holt damped 4.35% | Holt damped 22.38% | Holt damped 3.68% |
| 6 | Seasonal naive 4.61% | ETS simple 22.58% | ETS simple 4.23% |
| 7 | ETS Holt 9.13% | ETS Holt 23.89% | ETS Holt 4.58% |

What changed, honestly:
- **Multiplicative wins where the data is multiplicative.** E-commerce (generated with multiplicative seasonality) drops from 4.54% to 4.19% MAPE in the backtest
  and from 5.08% to 4.28% on the unseen 12-month demo holdout, with a much tighter 80% band (±4.7% vs ±7.8%). The trade-off: coverage is 8/12 vs 9/12, so the tighter band is slightly over-confident there.
- **On retail it's a near tie** (0.91% vs 0.94%; holdout 1.15% vs 1.20%), and on energy (flat trend, constant swing) additive keeps the job. Selection on the training window
  picks multiplicative for energy by a hair and it lands 1.74% vs 1.71% for additive on the holdout: a reminder that a 0.01-point backtest gap is noise.
- **Damping fixes Holt's runaway trend** (4.35% vs 9.13% on retail, 3.68% vs 4.58% on energy) but can't replace a seasonal model. On a synthetic saturating curve it cuts
  Holt's error by more than half (unit-tested).
- Unit tests check the multiplicative model recovers a trend × season series to within 0.1% (additive misses by >2%), the damped sum matches the geometric-series closed form,
  and both recursions match hand-computed values.

### Exponential smoothing + automatic model selection (v0.3)

`forecast/ets.py` adds three exponential-smoothing models, written from scratch (numpy recursions + `scipy.optimize`, no stats library):
**simple (SES)** = level only, **Holt** = level + linear trend, **Holt-Winters additive** = level + trend + additive 12-month season.
The smoothing weights (α, β, γ) are fitted by minimising one-step-ahead squared error inside (0, 1), starting from the best point of a
small grid, so every fit is deterministic. Unit tests check that Holt reproduces a straight line exactly and Holt-Winters recovers a
known trend + season exactly.

`forecast/selection.py` then gives **all five candidates the same rolling backtest and ships the lowest-error one per series**
(`[model] name = "auto"` in `config.toml`; rank by MAPE, sMAPE or RMSE; ties go to the simpler model). The full leaderboard is saved
in the registry with the model and served at `GET /models/{series}`:

| Rank (by MAPE) | retail_sales | ecommerce_orders | energy_demand |
|---|---|---|---|
| 1 | **Holt-Winters 0.95%** | **Holt-Winters 4.54%** | **Holt-Winters 1.54%** |
| 2 | GBM + lags 1.34% | GBM + lags 8.73% | GBM + lags 1.94% |
| 3 | ETS simple 3.70% | Seasonal naive 13.16% | Seasonal naive 1.95% |
| 4 | Seasonal naive 4.61% | ETS simple 22.58% | ETS simple 4.23% |
| 5 | ETS Holt 9.13% | ETS Holt 23.89% | ETS Holt 4.58% |

What the numbers say, honestly:
- **Holt-Winters wins all three series.** The data really is trend + season + noise, which is exactly what Holt-Winters models. sMAPE gives the same winner (0.94%, 4.55%, 1.54%).
- **Models without a season lose badly.** SES and Holt can't see the November/December peaks. Holt is worst, because it extends whatever slope the last peak or dip left behind.
- **Selection also holds up on unseen months.** In the demo, selection runs on the training window only, and the selected model is still the best one on the 12-month holdout for every series (retail 1.20% vs 1.85% for GBM, e-commerce 5.08% vs 11.99% for the baseline, energy 1.71% vs 1.97%).
- **It fixes the v0.2 interval miss on e-commerce.** The Holt-Winters 80% band covers 9/12 holdout months (GBM: 4/12), at ±7.8% average width (GBM: ±9.4%). Retail is 12/12 at ±3.2% and energy is 11/12 at ±4.7%.
- **Cross-check:** on the same backtest, `statsmodels`' Holt-Winters (heuristic init) scores 1.02% / 5.21% / 1.43%, against 0.95% / 4.54% / 1.54% for this implementation. That's close enough to trust the from-scratch version (statsmodels is used only for this check and isn't a dependency).
- On this synthetic data, e-commerce has *multiplicative* seasonality, so a multiplicative Holt-Winters variant is the obvious next candidate (added in v0.4 above).

### Prediction intervals (v0.2)

A single number is not enough for planning, so every forecast now comes with an **80% prediction interval** built with
**split conformal calibration** (`forecast/intervals.py`): re-fit the model at 12 past cut-offs, measure its real relative
error at each step ahead, and use the finite-sample conformal quantile of those errors as the band's half-width. No extra
model and no normal-distribution assumption, and the band widens the further out you forecast.

Honest check on the demo's 12-month holdout for the v0.2 GBM model (band calibrated on the training window only; see v0.3 above for the auto-selected model):

| Series | GBM band coverage (target 80%) | Avg. band width |
|---|---|---|
| retail_sales | 12/12 = 100% | ±7.2% |
| energy_demand | 9/12 = 75% | ±4.6% |
| ecommerce_orders | 4/12 = 33% | ±9.4% |

The e-commerce miss is a real finding, not a bug: on a fast, exponentially growing series the recursive GBM's errors on
unseen months are bigger than its past errors, so the band is too narrow. That is exactly what intervals plus a coverage
check are for, and it is the motivation for the drift monitoring shipped in v0.6. (In v0.3 the auto-selected Holt-Winters model
covers 9/12 on the same months.)

## Architecture

```mermaid
flowchart LR
    subgraph PoC
      NB[notebooks/01_poc_exploration.ipynb]
    end
    NB -->|promote what worked| PKG
    subgraph PKG[forecast/ package]
      D[data.py<br/>load_series] --> F[features.py<br/>lags, rolling means, calendar<br/>shared by train + serve]
      F --> M[models.py<br/>SeasonalNaive baseline<br/>GBMForecaster recursive]
      E[ets.py<br/>SES, Holt, damped Holt,<br/>Holt-Winters add + mult] --> M
      M --> B[backtest.py<br/>rolling-origin MAPE / sMAPE / RMSE]
      B --> S[selection.py<br/>lowest backtest error wins]
      B --> DR[drift.py<br/>live vs backtest alert]
      M --> I[intervals.py<br/>split conformal 80% bands]
      CFG[config.toml] -->|version = hash of config| T[train.py]
      S --> T --> R[(registry<br/>artifacts/series/version<br/>+ leaderboard)]
      I --> T
    end
    R --> API[FastAPI<br/>POST /forecast<br/>POST /drift/check]
    DR --> API
    API --> DK[Docker image]
    T --> EX[scripts/export_demo.py] --> GP[GitHub Pages<br/>live demo]
    CI[GitHub Actions] -.tests, train, export, docker smoke test.-> PKG
```

### Design decisions
- **Baseline first.** Seasonal naive gets the same backtest as every candidate model. If the model doesn't beat it, the model doesn't ship (`beats_baseline` is saved in the model's metadata).
- **No train/serve skew.** Training and recursive inference both call the same `make_features`, and a unit test checks that no feature can see the value it's predicting.
- **Selection by backtest, not by taste.** Every candidate gets the same folds and the winner is chosen by error, per series. A simple classical model winning against GBM is a result worth shipping, not hiding.
- **Trees can't extrapolate trends,** so the GBM learns *first differences* and the predictions are added back up to levels.
- **Intervals from real errors.** Bands come from out-of-sample errors per step ahead (split conformal), are stored with the model in the registry, and refuse to claim a level the calibration data can't support (e.g. 95% from 10 errors raises an error).
- **Drift is a comparison, not a new model.** Live MAPE, RMSE, bias and interval coverage are scored against the backtest stored with the registered model. The thresholds are explicit (1.5× warns, 2× alerts), so the reason on the report is the reason an on-call engineer sees.
- **Versioning by config hash.** `ets_hw_mul-4531438972` means "this exact config". Retraining with the same config overwrites the same version, and any config change creates a new version alongside the old one, which makes rollback easy.
- **Free, instant demo.** The static page reads results that the pipeline precomputed (`docs/data.json`), so there are no servers or keys to keep running.

## Quickstart

```bash
git clone https://github.com/hrutishaa/forecast-poc-to-prod && cd forecast-poc-to-prod
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest                                                  # 76 tests
python -m forecast.selection                            # print the backtest leaderboard per series
python -m forecast.train                                # select + backtest + register all series
python -m forecast.train --model gbm_lags               # or pin one model instead of "auto"
uvicorn forecast.api:app --reload                       # http://localhost:8000/docs
```

```bash
curl -X POST localhost:8000/forecast -H 'Content-Type: application/json' \
  -d '{"series": "retail_sales", "horizon": 12}'                    # model defaults to "auto"
curl localhost:8000/models/retail_sales                             # selection leaderboard
curl -X POST localhost:8000/drift/check -H 'Content-Type: application/json' \
  -d '{"series": "retail_sales", "observations": [{"date": "2026-01-01", "actual": 100, "predicted": 101, "lower": 90, "upper": 110}]}'
```

With Docker:

```bash
docker build -t forecast . && docker run -p 8000:8000 forecast
```

## API

| Method | Path | Description |
|---|---|---|
| GET | `/health` | liveness + app version |
| GET | `/series` | available series |
| GET | `/models/{series}` | model-selection leaderboard (MAPE, sMAPE, RMSE per candidate) and the winner |
| POST | `/forecast` | `{"series": str, "horizon": 1..24, "model": "auto" \| "seasonal_naive" \| "gbm_lags" \| "ets_simple" \| "ets_holt" \| "ets_holt_damped" \| "ets_hw_add" \| "ets_hw_mul"}` → dated forecast with `lower`/`upper` 80% interval + `interval_level` + `model` + `model_version` |
| POST | `/drift/check` | `{"series": str, "observations": [{date, actual, predicted, lower?, upper?}], "thresholds?": {...}}` → live vs backtest MAPE/RMSE/bias/coverage, status `ok` \| `warning` \| `alert`, reasons and a retrain recommendation. 404 if the series has no registered model |

## Project layout

```
forecast/      config, data, features, models, ets, backtest, selection, intervals, validation, drift, registry, train, api
tests/         76 pytest tests (leakage, metrics, models, ETS, selection, intervals, validation, drift, registry, API, demo export)
notebooks/     the original PoC notebook (the "before" picture)
scripts/       export_demo.py → docs/data.json
docs/          static live demo (GitHub Pages)
config.toml    the one place to change model hyperparameters
```

The sample data is synthetic: seeded trend, seasonality and noise, so every result can be reproduced. To use real data, replace `load_series` with a warehouse query.

See [ROADMAP.md](ROADMAP.md) for what's next and [CHANGELOG.md](CHANGELOG.md) for what changed.

## License

MIT © 2026 Hrutishaa Nanduti
