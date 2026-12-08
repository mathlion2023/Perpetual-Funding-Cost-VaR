"""Appendix figure: exception rate against horizon, before and after
adaptive conformal recalibration.

Each of the eleven models is drawn as a line over the seven horizons, with
the nominal 5% level marked. The point of the figure is that every raw line
sits above nominal at every horizon and drifts further above as the horizon
lengthens, while the recalibrated lines sit on the nominal level throughout.

Run:  python -m analysis.make_frl_horizon_figure_2026_12_08
"""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from . import backtesting, config, recalibration
from .run_frl_dm_mcs_2026_12_08 import MODELS, RECAL_GAMMA
from .run_frl_horizon_window_grid_2026_12_08 import HORIZON_GRID, OUT_ROOT
from .make_frl_extra_tables_2026_12_08 import NAME, FAMILIES

OUT = config.PROJECT_ROOT / "figures_frl"
FAMILY_STYLE = {
    "Direct-quantile": {"color": "#1b6ca8", "ls": "-"},
    "Parametric-density": {"color": "#c1121f", "ls": "--"},
    "Resampling": {"color": "#2a9d8f", "ls": "-."},
}
FAMILY_OF = {m: fam for fam, ms in FAMILIES for m in ms}


def rates() -> pd.DataFrame:
    rows = []
    for H in HORIZON_GRID:
        d = OUT_ROOT / "expanding" / f"H{H}"
        res = {m: pd.read_csv(d / f"backtest_{m}_H{H}.csv", index_col="origin",
                              parse_dates=["origin"]) for m in MODELS}
        common = backtesting.common_sample(res)
        idx = next(iter(common.values())).index
        for m in MODELS:
            raw = backtesting.backtest_report(common[m], config.VAR_ALPHA)
            rec = recalibration.aci_recalibrate(res[m], config.VAR_ALPHA, gamma=RECAL_GAMMA)
            rec = rec.reindex(idx).dropna(subset=["var_forecast"])
            rr = backtesting.backtest_report(rec, config.VAR_ALPHA)
            rows.append({
                "horizon": H, "days": H // 24, "model": m,
                "raw": 100 * raw["realized_exceptions"] / raw["n_forecasts"],
                "recal": 100 * rr["realized_exceptions"] / rr["n_forecasts"],
            })
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    df = rates()
    df.to_csv(config.OUTPUT_DIR / "frl_response_numbers_2026_12_08"
              / "exception_rate_by_horizon.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9), sharey=True)
    for ax, stage, title in zip(axes, ["raw", "recal"],
                                ["Raw forecasts",
                                 "After adaptive conformal recalibration"]):
        for m in MODELS:
            g = df[df.model == m].sort_values("days")
            st = FAMILY_STYLE[FAMILY_OF[m]]
            ax.plot(g["days"], g[stage], marker="o", ms=3, lw=1.1,
                    color=st["color"], ls=st["ls"], alpha=0.75)
        ax.axhline(5, color="black", lw=1.2, ls=":", zorder=5)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("Horizon (days)")
        ax.set_xticks(range(1, 8))
        ax.grid(alpha=0.25, lw=0.5)
    axes[0].set_ylabel("Exception rate (\\%)" if plt.rcParams["text.usetex"]
                       else "Exception rate (%)")
    # Label the nominal line in the recalibrated panel, where the area just
    # below 5% is empty; in the raw panel it would sit on top of HAR-QR.
    axes[1].annotate("nominal 5%", xy=(6.1, 5), xytext=(6.1, 3.0),
                     fontsize=8, color="black", ha="center")

    handles = [plt.Line2D([], [], color=s["color"], ls=s["ls"], lw=1.4, label=f)
               for f, s in FAMILY_STYLE.items()]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"figA1_exception_rate_by_horizon.{ext}",
                    bbox_inches="tight", dpi=200)
    print(f"Wrote {OUT / 'figA1_exception_rate_by_horizon.pdf'}")

    piv = df.pivot(index="model", columns="days", values="raw").round(1)
    print("\nraw exception rate (%) by horizon:")
    print(piv.to_string())
    print("\nrecalibrated range by horizon:")
    for d in sorted(df["days"].unique()):
        g = df[df.days == d]
        print(f"  {d}d: {g['recal'].min():.1f}-{g['recal'].max():.1f}%")


if __name__ == "__main__":
    main()
