# Roadmap

## v0.1: MVP ✅
- [x] Seasonal-naive baseline + gradient boosting with lag/rolling/calendar features
- [x] Rolling-origin backtests (MAPE, RMSE), `beats_baseline` gate
- [x] Config-hash model versioning + file-based registry
- [x] FastAPI `/forecast` with validation, Dockerfile, container smoke test in CI
- [x] Live demo on GitHub Pages using precomputed results

## v0.2: Prediction intervals ✅
- [x] Split conformal 80% intervals per step ahead, stored in the registry, returned by `/forecast`
- [x] Interval band + honest holdout coverage in the live demo

## v0.3: Exponential smoothing + automatic model selection ✅
- [x] SES, Holt and additive Holt-Winters implemented from scratch (no statsmodels dependency)
- [x] Automatic per-series selection by rolling-backtest MAPE/sMAPE/RMSE, leaderboard in registry + `GET /models/{series}`
- [x] Live demo shows all candidates, the auto-selected model and its interval band

## v0.4: Damped trend + multiplicative seasonality ✅
- [x] Multiplicative Holt-Winters and damped-trend Holt as extra candidates (7 in total), from scratch on the same recursion
- [x] Multiplicative auto-selected for e-commerce (backtest MAPE 4.54% → 4.19%) and retail; leaderboard + demo updated

## Next
- [ ] Real public dataset (e.g. US Census retail sales) behind the same `load_series` interface
- [ ] Data validation on load (missing months, outliers) with clear errors
- [ ] Drift monitoring: compare live errors with backtest errors and alert when they diverge
- [ ] Scheduled retraining workflow that opens a PR when a new version beats the current one
- [ ] MLflow tracking as an optional registry backend
- [ ] Deploy the API to a free tier (Render/Fly) and link it from the demo
