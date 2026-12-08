"""Referee round 1 (Reviewer 1, 7 December 2026), items 1 and 2.

Item 1 (forecast horizon): the referee asks us either to justify the 3-day
and 7-day choice or to report every horizon from 1 to 7 days.  This script
runs the eleven models at H = 24, 48, 72, 96, 120, 144 and 168 hours.

Item 2 (estimation window): the referee asks why ten of the eleven models
use an expanding window while ARX--GARCH-t uses a 180-day rolling window.
This script re-runs all eleven models under a common rolling window of
180 and 365 days, at both headline horizons, as a robustness check
alongside the expanding-window baseline.

Both tasks reuse the published headline panel
(full_run_2026_11_25_svjtfix_2022_2025/H72/panel.parquet) rather than
re-reading Kaiko: the panel is horizon-independent apart from the
forward-summed C_*_H{h} target columns, which are rebuilt here with
funding_cost.forward_sum.  Everything downstream -- the model registry,
the non-overlapping origin schedule, the 180-day burn-in and the
alpha = 0.95 target -- is unchanged from run_pipeline.py, so the H = 72
and H = 168 expanding-window cells reproduce the submitted letter.

Run one cell per process, e.g.

    python -m analysis.run_frl_horizon_window_grid_2026_12_08 --horizon 24
    python -m analysis.run_frl_horizon_window_grid_2026_12_08 --horizon 72 --window-days 180
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from . import backtesting, config, funding_cost
from .models import base
from .run_pipeline import MODEL_REGISTRY

MODELS = [
    "historical_simulation", "direct_quantile", "caviar", "har_quantile",
    "arx_garch_t", "gas_t", "ms_garch_t", "sv_t", "svj_t", "rough_vol",
    "stationary_bootstrap",
]

# Referee item 1: 1 to 7 days, in hours.  72 and 168 are the submitted
# headline horizons and are re-run here so the grid is internally consistent.
HORIZON_GRID = (24, 48, 72, 96, 120, 144, 168)

# Referee item 2: common rolling windows, in days.  730 days is included even
# though the sample starts 2022-04-01, so for origins before April 2024 it
# coincides with the expanding window; it is the upper end of the comparison.
WINDOW_GRID_DAYS = (180, 365, 730)

PANEL = (config.OUTPUT_DIR / "full_run_2026_11_25_svjtfix_2022_2025"
         / "H72" / "panel.parquet")
OUT_ROOT = config.OUTPUT_DIR / "frl_horizon_window_grid_2026_12_08"


def load_panel(horizon: int) -> pd.DataFrame:
    """Headline panel with the C_long_H{horizon} target ensured present.

    forward_sum(c_long, h)[t] = sum of c_long over hours t+1..t+h, and
    returns NaN if any hour in that forward window is missing -- the
    "never interpolate" convention of Section 2 of the letter.  For
    h in {72, 168} the column already exists and is left untouched.
    """
    p = pd.read_parquet(PANEL)
    col = f"C_long_H{horizon}"
    if col not in p.columns:
        p[col] = funding_cost.forward_sum(p["c_long"], horizon)
    return p


def run_cell(horizon: int, window_days: int | None) -> Path:
    window_hours = None if window_days is None else 24 * window_days
    tag = "expanding" if window_days is None else f"roll{window_days}d"
    out_dir = OUT_ROOT / tag / f"H{horizon}"
    out_dir.mkdir(parents=True, exist_ok=True)

    panel = load_panel(horizon)
    target_col = f"C_long_H{horizon}"
    print(f"=== H={horizon}h, window={tag} ===", flush=True)

    results: dict[str, pd.DataFrame] = {}
    for name in MODELS:
        model_fn, kwargs, registry_window = MODEL_REGISTRY[name]
        # window_days=None reproduces the submitted specification exactly,
        # including ARX--GARCH-t's own 180-day rolling window; a non-None
        # window_days overrides every model with the same rolling window,
        # which is the comparison the referee asks for.
        win = registry_window if window_days is None else window_hours
        t0 = time.time()
        res = base.run_rolling_backtest(
            panel, model_fn, target_col, horizon,
            alpha=config.VAR_ALPHA, min_train_hours=config.MIN_TRAIN_HOURS,
            window_hours=win, **kwargs
        )
        res.to_csv(out_dir / f"backtest_{name}_H{horizon}.csv")
        results[name] = res
        n_ok = int(res["var_forecast"].notna().sum())
        print(f"  [{name}] {len(res)} origins, {n_ok} forecasts, "
              f"{time.time() - t0:.1f}s", flush=True)

    # Per-model report on each model's own usable sample, plus the common
    # sample used for every cross-model comparison.
    backtesting.availability_summary(results).to_csv(out_dir / "availability.csv")
    common = backtesting.common_sample(results)
    n_common = len(next(iter(common.values())))

    rows = []
    for name in MODELS:
        own = backtesting.backtest_report(
            results[name].dropna(subset=["var_forecast", "realized"]), config.VAR_ALPHA)
        com = backtesting.backtest_report(common[name], config.VAR_ALPHA)
        rows.append({
            "horizon": horizon, "window": tag, "model": name,
            "n_own": own["n_forecasts"],
            "exceptions_own": own["realized_exceptions"],
            "rate_own": own["realized_exceptions"] / own["n_forecasts"],
            "kupiec_p_own": own["kupiec_uc"]["pvalue"],
            "cc_p_own": own["christoffersen_conditional_coverage"]["pvalue"],
            "qloss_own": own["quantile_loss"],
            "n_common": com["n_forecasts"],
            "exceptions_common": com["realized_exceptions"],
            "rate_common": com["realized_exceptions"] / com["n_forecasts"],
            "kupiec_p_common": com["kupiec_uc"]["pvalue"],
            "cc_p_common": com["christoffersen_conditional_coverage"]["pvalue"],
            "qloss_common": com["quantile_loss"],
        })
    tab = pd.DataFrame(rows)
    tab.to_csv(out_dir / "model_table.csv", index=False)

    (out_dir / "meta.json").write_text(json.dumps({
        "horizon_hours": horizon, "window": tag, "window_hours": window_hours,
        "panel": str(PANEL), "models": MODELS, "alpha": config.VAR_ALPHA,
        "min_train_hours": config.MIN_TRAIN_HOURS, "n_common_origins": n_common,
    }, indent=2))

    n_rej = int((tab["kupiec_p_own"] < 0.05).sum())
    print(f"--- H={horizon} {tag}: Kupiec rejects {n_rej}/11; "
          f"{n_common} common origins ---", flush=True)
    return out_dir


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--horizon", type=int, required=True, choices=HORIZON_GRID)
    ap.add_argument("--window-days", type=int, default=None,
                    choices=WINDOW_GRID_DAYS,
                    help="omit for the submitted (expanding) specification")
    args = ap.parse_args()
    run_cell(args.horizon, args.window_days)


if __name__ == "__main__":
    main()
