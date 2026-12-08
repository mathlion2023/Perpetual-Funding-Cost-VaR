"""Backtest the two-part (hurdle) benchmark at both headline horizons.

Optional addition for the revision: the article's conclusion names a
two-part specification as the natural next step, and this tests that claim
with the simplest version of it (analysis/models/two_part.py). Reported in
the appendix as a benchmark, not as a contribution.

Run:  python -m analysis.run_frl_two_part_2026_12_08
"""

from __future__ import annotations

import json
import time

import pandas as pd

from . import backtesting, config, recalibration
from .models import base, two_part
from .run_frl_dm_mcs_2026_12_08 import RECAL_GAMMA
from .run_frl_horizon_window_grid_2026_12_08 import OUT_ROOT, load_panel

OUT = config.OUTPUT_DIR / "frl_two_part_2026_12_08"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for H in (72, 168):
        panel = load_panel(H)
        t0 = time.time()
        res = base.run_rolling_backtest(
            panel, two_part.two_part_var, f"C_long_H{H}", H,
            alpha=config.VAR_ALPHA, min_train_hours=config.MIN_TRAIN_HOURS,
            window_hours=None,
        )
        res.to_csv(OUT / f"backtest_two_part_H{H}.csv")
        d = res.dropna(subset=["var_forecast", "realized"])
        rep = backtesting.backtest_report(d, config.VAR_ALPHA)
        rec = recalibration.aci_recalibrate(res, config.VAR_ALPHA, gamma=RECAL_GAMMA)
        repr_ = backtesting.backtest_report(rec, config.VAR_ALPHA)

        # HAR-QR on the same horizon, for the side-by-side the appendix needs.
        har = pd.read_csv(OUT_ROOT / "expanding" / f"H{H}" / f"backtest_har_quantile_H{H}.csv",
                          index_col="origin", parse_dates=["origin"])
        hrep = backtesting.backtest_report(
            har.dropna(subset=["var_forecast", "realized"]), config.VAR_ALPHA)

        rows.append({
            "horizon": H,
            "origins_scheduled": len(res),
            "n": rep["n_forecasts"],
            "exceptions": rep["realized_exceptions"],
            "rate": rep["realized_exceptions"] / rep["n_forecasts"],
            "kupiec_p": rep["kupiec_uc"]["pvalue"],
            "cc_p": rep["christoffersen_conditional_coverage"]["pvalue"],
            "qloss": rep["quantile_loss"],
            "zero_forecasts": int((d["var_forecast"] == 0).sum()),
            "rate_recal": repr_["realized_exceptions"] / repr_["n_forecasts"],
            "kupiec_p_recal": repr_["kupiec_uc"]["pvalue"],
            "qloss_recal": repr_["quantile_loss"],
            "har_rate": hrep["realized_exceptions"] / hrep["n_forecasts"],
            "har_kupiec_p": hrep["kupiec_uc"]["pvalue"],
            "har_qloss": hrep["quantile_loss"],
            "seconds": time.time() - t0,
        })
        r = rows[-1]
        print(f"H={H}: two-part {100*r['rate']:.1f}% exceptions "
              f"(Kupiec p={r['kupiec_p']:.4f}, QL={1e4*r['qloss']:.2f}, "
              f"{r['zero_forecasts']} zero forecasts, {r['n']}/{r['origins_scheduled']} usable) "
              f"vs HAR-QR {100*r['har_rate']:.1f}% (QL={1e4*r['har_qloss']:.2f})", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "two_part_summary.csv", index=False)
    (OUT / "two_part_summary.json").write_text(json.dumps(rows, indent=2, default=str))
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
