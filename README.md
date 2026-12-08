# Perpetual-Funding-Cost-VaR

Code accompanying **"Forecasting the Tail of Cumulative Funding Costs in
Perpetual Futures"** (Tina Prodromou, Mesias Alfeus).

## What this is

A reproducible pipeline for:

- building an hourly Deribit BTC-PERPETUAL panel from raw ticker/trade data, with an
  explicit missing-hour convention (unobserved, never interpolated, never silently
  dropped);
- eleven out-of-sample forecasting models for the 95% quantile of cumulative funding
  cost at 72h and 168h horizons (historical simulation, quantile regression, CAViaR,
  HAR-QR, ARX-GARCH-t, GAS-t, MS-GARCH-t, SV-t, SVJ-t, a fractional-kernel quantile
  model, and a stationary block bootstrap);
- backtest diagnostics (Kupiec, Christoffersen, Diebold-Mariano with HAC variance and
  Benjamini-Hochberg FDR control, adaptive conformal recalibration);
- a Stage 1 test of whether forecast funding-cost VaR predicts price-only VaR
  failures (logit and Firth-penalised);
- a collateral-erosion / peak-additional-collateral-requirement (PACR) analysis and a
  reserve-policy comparison (McNemar's exact test).

## What is not included

Raw Deribit/Binance ticker and trade data are not redistributed here (see the paper's
Data paragraph for provider and sample details). `analysis/output/` (run artifacts)
is likewise not included; running `run_pipeline.py` and the `run_*.py` scripts
against your own data reproduces it.

## Layout

```
analysis/
  config.py              paths, horizons, leverage grid, estimation windows
  data_loading.py         raw file readers
  data_validation.py      funding-convention checks (Deribit continuous accrual vs.
                          Binance's discrete settlement)
  panel.py                hourly panel construction (missing-hour handling)
  funding_cost.py         C^g, C^s, L^P, L^N, collateral drain
  forecast_set.py         predictor construction
  backtesting.py          Kupiec, Christoffersen, quantile loss, Diebold-Mariano
  recalibration.py        adaptive conformal recalibration (Gibbs & Candes, 2021)
  stage1_omission.py      Stage 1: does funding-cost VaR predict price-only VaR failures?
  omission_gap.py         omission-gap (G_t) construction and regressions
  collateral_erosion.py   PACR identity, reserve-policy shortfall tests
  models/                 the eleven forecasting models
  tests/                  automated tests, incl. missing-hour/lag-alignment adversarial tests
  run_pipeline.py         main entry point (python -m analysis.run_pipeline --horizon 72 ...)
  run_*.py                auxiliary analyses (collateral erosion, recalibration, cash timing, ...)
```

## Scripts behind the article's tables

`run_pipeline.py` produces the headline backtest. The scripts below build the
robustness results and the online appendix tables, and each reads the per-origin
backtest CSVs that `run_pipeline.py` writes rather than re-estimating any model,
so their output is consistent with the main table by construction.

| Script | Produces |
| --- | --- |
| `run_frl_robustness_2026_11_26.py` | Other quantile levels, shifted origins, sub-periods, short positions, contract-rule ablation (Appendix Tables A2-A9) |
| `run_frl_dq_test_2026_11_26.py` | Dynamic quantile test of Engle & Manganelli (2004) (Appendix Table A4) |
| `make_frl_appendix_tables_2026_11_26.py` | Renders Appendix Tables A2-A8 as LaTeX |
| `run_frl_dm_mcs_2026_12_08.py` | Diebold-Mariano tests against the lowest-loss model and Model Confidence Sets (Hansen, Lunde & Nason, 2011), raw and recalibrated (Appendix Tables A11-A12) |
| `run_frl_horizon_window_grid_2026_12_08.py` | Backtests at every horizon from 1 to 7 days, and under common 180- and 365-day rolling estimation windows (Appendix Tables A13-A14) |
| `make_frl_extra_tables_2026_12_08.py` | Renders Appendix Tables A11-A14 as LaTeX |
| `make_frl_horizon_figure_2026_12_08.py` | Appendix figure: exception rate against horizon, raw and recalibrated |
| `run_frl_response_numbers_2026_12_08.py` | Headline counts across horizons and estimation windows; Diebold-Mariano with Newey-West variance and the Harvey, Leybourne & Newbold (1997) small-sample correction; model confidence sets including an equal-weight combination; the zero-funding-spell regression |
| `run_frl_two_part_2026_12_08.py` | Two-part (hurdle) benchmark backtest, using `models/two_part.py` |

`models/two_part.py` is a hurdle benchmark for the zero-inflated target: a
logit for the probability that gross funding over the horizon is exactly zero,
and HAR-QR for the positive part, evaluated at the level implied by the two
parts. It is a benchmark for the "natural next step" named in the paper's
conclusion, not one of the eleven models in the main comparison.

The Model Confidence Set in `run_frl_dm_mcs_2026_12_08.py` is implemented directly
from Hansen, Lunde & Nason (2011) and cross-checked against `arch.bootstrap.MCS`;
run `validate_against_arch()` in that module to repeat the check.

The horizon and window grid is one process per cell, for example

```bash
python -m analysis.run_frl_horizon_window_grid_2026_12_08 --horizon 24
python -m analysis.run_frl_horizon_window_grid_2026_12_08 --horizon 72 --window-days 180
```

## Reproducing a run

```bash
pip install -r analysis/requirements.txt
python -m analysis.run_pipeline --start 2022-04-01 --end 2025-06-30 --horizon 72 \
    --models historical_simulation direct_quantile caviar arx_garch_t sv_t svj_t \
             rough_vol har_quantile gas_t ms_garch_t stationary_bootstrap \
    --out analysis/output/your_run/H72
python -m pytest analysis/tests
```

## Citation

If you use this code, please cite the paper above (details to follow on acceptance).
