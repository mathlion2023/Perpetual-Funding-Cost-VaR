"""Every number needed to fill the response-to-reviewer draft.

Computes, in one pass and to the conventions specified in the response plan
(`Response to Reviewer 1 - For Discussion.docx`):

  C1  horizons 1-7 days, raw and recalibrated Kupiec counts; share of
      windows whose gross target is exactly zero, by horizon.
  C2  rolling windows 180/365/730 days at both headline horizons, raw and
      recalibrated Kupiec counts; whether HAR-QR keeps the lowest loss.
  C3.1 Diebold-Mariano against HAR-QR with a Newey-West variance and the
      Harvey, Leybourne & Newbold (1997) small-sample correction, plus the
      model confidence set on raw losses.
  C3.2 recalibrated quantile loss, the model confidence set on recalibrated
      losses (range statistic, stationary bootstrap, 10,000 replications,
      90% and 75%), an equal-weight combination of the eleven recalibrated
      forecasts as a twelfth candidate, paired recalibrated-vs-raw loss
      tests, and the zero-funding-spell regression for exception timing.

Note on the DM convention: this script uses Newey-West (Bartlett) weights
with the automatic lag rule, and the HLN correction, because the response
plan specifies them. `run_frl_dm_mcs_2026_12_08.py` uses the project's
earlier convention (unweighted truncation at two lags, no HLN), which is
what Appendix Table A11 reports. Both are produced here so the difference
is visible rather than silent.

Run:  python -m analysis.run_frl_response_numbers_2026_12_08
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from . import backtesting, config, recalibration
from .run_frl_dm_mcs_2026_12_08 import MODELS, BENCHMARK, RECAL_GAMMA, mcs, loss_matrix
from .run_frl_horizon_window_grid_2026_12_08 import (HORIZON_GRID, OUT_ROOT,
                                                     WINDOW_GRID_DAYS, load_panel)

OUT = config.OUTPUT_DIR / "frl_response_numbers_2026_12_08"
ALPHA = config.VAR_ALPHA
MCS_REPS = 10_000
MCS_BLOCK = 3
COMBO = "equal_weight_combination"


# --------------------------------------------------------------------------
def load_cell(window: str, H: int) -> dict[str, pd.DataFrame]:
    d = OUT_ROOT / window / f"H{H}"
    return {m: pd.read_csv(d / f"backtest_{m}_H{H}.csv", index_col="origin",
                           parse_dates=["origin"]) for m in MODELS}


def recal_all(res: dict[str, pd.DataFrame], idx) -> dict[str, pd.DataFrame]:
    return {m: recalibration.aci_recalibrate(res[m], ALPHA, gamma=RECAL_GAMMA)
            .reindex(idx).dropna(subset=["var_forecast"]) for m in MODELS}


def kupiec_counts(series: dict[str, pd.DataFrame]) -> int:
    """Number of models for which Kupiec rejects at 5%."""
    n = 0
    for m, d in series.items():
        r = backtesting.backtest_report(d.dropna(subset=["var_forecast", "realized"]), ALPHA)
        n += int(r["kupiec_uc"]["pvalue"] < 0.05)
    return n


def qloss(d: pd.DataFrame) -> float:
    return backtesting.quantile_loss(d.dropna(subset=["var_forecast", "realized"]), ALPHA)


# --------------------------------------------------------------------------
# Diebold-Mariano: Newey-West variance + Harvey-Leybourne-Newbold correction
# --------------------------------------------------------------------------
def nw_var(d: np.ndarray, lag: int | None = None) -> tuple[float, int]:
    """Newey-West (1987) long-run variance of the mean of d, Bartlett weights.
    Default lag is the usual automatic rule floor(4 (n/100)^(2/9))."""
    n = len(d)
    if lag is None:
        lag = int(np.floor(4 * (n / 100) ** (2 / 9)))
    dc = d - d.mean()
    g0 = (dc @ dc) / n
    s = g0
    for k in range(1, lag + 1):
        gk = (dc[k:] @ dc[:-k]) / n
        s += 2 * (1 - k / (lag + 1)) * gk
    return max(s, 1e-300) / n, lag


def dm_nw_hln(a: pd.DataFrame, b: pd.DataFrame, h: int = 1) -> dict:
    """DM of A against B on check loss. Positive => A worse than B.

    h is the forecast horizon in *origin steps*. Origins do not overlap, so
    consecutive forecast windows share no hours and h = 1; the Newey-West
    variance is kept anyway, as the response plan specifies, to allow for
    any residual dependence between consecutive origins.
    """
    idx = a.index.intersection(b.index)
    a = a.loc[idx].dropna(subset=["var_forecast", "realized"])
    b = b.loc[idx].dropna(subset=["var_forecast", "realized"])
    i2 = a.index.intersection(b.index)
    a, b = a.loc[i2], b.loc[i2]
    la = backtesting.check_loss(a["realized"].to_numpy() - a["var_forecast"].to_numpy(), ALPHA)
    lb = backtesting.check_loss(b["realized"].to_numpy() - b["var_forecast"].to_numpy(), ALPHA)
    d = la - lb
    n = len(d)
    v, lag = nw_var(d)
    dm = d.mean() / np.sqrt(v)
    # Harvey, Leybourne & Newbold (1997) small-sample correction.
    corr = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    dm_hln = dm * corr
    p = float(2 * stats.t.sf(abs(dm_hln), df=n - 1))
    return {"n": n, "nw_lag": lag, "DM": float(dm), "DM_hln": float(dm_hln),
            "p_hln": p, "mean_loss_diff": float(d.mean())}


# --------------------------------------------------------------------------
def zero_spell_at_origin(panel: pd.DataFrame) -> pd.Series:
    """Hours of consecutive exactly-zero funding ending at (and including) t.

    Uses f_eff, which is observed at the end of hour t, so the value at a
    forecast origin is in the origin's information set.
    """
    f = panel["f_eff"]
    z = (f == 0).astype(float)
    z[f.isna()] = np.nan
    grp = (z != 1).cumsum()
    return z.groupby(grp).cumsum().fillna(0.0)


def zero_spell_regression(rec: dict[str, pd.DataFrame], spell: pd.Series, H: int) -> dict:
    """Pool the eleven recalibrated forecasts and regress the exception
    indicator on the zero-spell length at the origin.

    Pooled because the response plan asks for one coefficient per horizon.
    Standard errors are clustered by origin, which is the robust choice here:
    the eleven models share origins, so their exceptions are dependent within
    an origin, and ordinary heteroskedasticity-robust errors would overstate
    precision by treating them as eleven independent observations.
    """
    rows = []
    for m, d in rec.items():
        d = d.dropna(subset=["var_forecast", "realized"])
        s = spell.reindex(d.index)
        rows.append(pd.DataFrame({"origin": d.index, "model": m,
                                  "exc": d["exception"].to_numpy(),
                                  "spell": s.to_numpy()}))
    df = pd.concat(rows, ignore_index=True).dropna()

    X = np.column_stack([np.ones(len(df)), df["spell"].to_numpy()])
    y = df["exc"].to_numpy()
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    XtX_inv = np.linalg.inv(X.T @ X)
    # Cluster-robust (by origin) sandwich.
    meat = np.zeros((2, 2))
    for _, g in df.groupby("origin").indices.items():
        Xg, rg = X[g], resid[g]
        u = Xg.T @ rg
        meat += np.outer(u, u)
    V = XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.diag(V))
    nclust = df["origin"].nunique()
    t = beta[1] / se[1]
    p = float(2 * stats.t.sf(abs(t), df=nclust - 1))

    long = df[df["spell"] > 24]
    short = df[df["spell"] <= 24]
    return {
        "horizon": H, "n_obs": int(len(df)), "n_origins": int(nclust),
        "beta_spell": float(beta[1]), "se_spell": float(se[1]),
        "t": float(t), "p": p,
        "rate_spell_gt24": float(long["exc"].mean()) if len(long) else float("nan"),
        "n_spell_gt24": int(len(long)),
        "n_origins_gt24": int(long["origin"].nunique()) if len(long) else 0,
        "rate_spell_le24": float(short["exc"].mean()),
        "n_spell_le24": int(len(short)),
        # A median split is reported alongside because the >24h cell can be
        # thin: exactly-zero spells longer than a day are rare in this sample.
        "median_spell": float(df["spell"].median()),
        "rate_spell_gt0": float(df[df["spell"] > 0]["exc"].mean()),
        "n_spell_gt0": int((df["spell"] > 0).sum()),
        "rate_spell_eq0": float(df[df["spell"] == 0]["exc"].mean()),
        "n_spell_eq0": int((df["spell"] == 0).sum()),
    }


# --------------------------------------------------------------------------
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    out: dict = {}

    # ---- C1: horizons -----------------------------------------------------
    panel = load_panel(24)
    zero_share = {}
    for H in HORIZON_GRID:
        c = panel[f"C_long_H{H}"] if f"C_long_H{H}" in panel else load_panel(H)[f"C_long_H{H}"]
        zero_share[H] = float((c.dropna() == 0).mean())

    hz = []
    for H in HORIZON_GRID:
        res = load_cell("expanding", H)
        common = backtesting.common_sample(res)
        idx = next(iter(common.values())).index
        rec = recal_all(res, idx)
        hz.append({"horizon": H, "days": H // 24, "n_common": len(idx),
                   "raw_reject": kupiec_counts(common),
                   "recal_reject": kupiec_counts(rec),
                   "recal_not_reject": 11 - kupiec_counts(rec),
                   "zero_share": zero_share[H]})
        print(f"H={H:3d}: raw rejects {hz[-1]['raw_reject']}/11, "
              f"recal rejects {hz[-1]['recal_reject']}/11, "
              f"target zero in {100*zero_share[H]:.1f}%", flush=True)
    out["C1_horizons"] = hz

    # ---- C2: rolling windows ---------------------------------------------
    wins = []
    for wd in WINDOW_GRID_DAYS:
        for H in (72, 168):
            d = OUT_ROOT / f"roll{wd}d" / f"H{H}"
            if not (d / "model_table.csv").exists():
                print(f"  roll{wd}d/H{H} not finished -- skipped")
                continue
            res = load_cell(f"roll{wd}d", H)
            common = backtesting.common_sample(res)
            idx = next(iter(common.values())).index
            rec = recal_all(res, idx)
            ql_raw = {m: qloss(common[m]) for m in MODELS}
            wins.append({"window_days": wd, "horizon": H,
                         "raw_reject": kupiec_counts(common),
                         "recal_reject": kupiec_counts(rec),
                         "recal_not_reject": 11 - kupiec_counts(rec),
                         "lowest_ql_model": min(ql_raw, key=ql_raw.get),
                         "har_qr_is_lowest": min(ql_raw, key=ql_raw.get) == BENCHMARK})
            print(f"  roll{wd}d H={H}: raw rejects {wins[-1]['raw_reject']}/11, "
                  f"recal rejects {wins[-1]['recal_reject']}/11, "
                  f"lowest QL = {wins[-1]['lowest_ql_model']}", flush=True)
    out["C2_windows"] = wins

    # ---- C3: model comparison at the two headline horizons ---------------
    c31, c32, dm_rows, zero_rows = [], [], [], []
    spell = zero_spell_at_origin(panel)

    for H in (72, 168):
        res = load_cell("expanding", H)
        common = backtesting.common_sample(res)
        idx = next(iter(common.values())).index
        rec = recal_all(res, idx)

        # --- 3.1 DM against HAR-QR on raw losses, NW + HLN ---
        sig = []
        for m in MODELS:
            if m == BENCHMARK:
                continue
            r = dm_nw_hln(common[m], common[BENCHMARK])
            r.update({"horizon": H, "stage": "raw", "model": m})
            dm_rows.append(r)
            if r["p_hln"] < 0.05 and r["DM_hln"] > 0:
                sig.append(m)
        raw_mcs = mcs(loss_matrix(common, idx), alpha=0.10, b=MCS_BLOCK, reps=MCS_REPS)
        c31.append({"horizon": H,
                    "n_significant_vs_har": len(sig), "significant_vs": sig,
                    "not_significant_vs": [m for m in MODELS
                                           if m not in sig and m != BENCHMARK],
                    "mcs90_raw": sorted(raw_mcs.loc[raw_mcs.in_mcs_TR, "model"].tolist())})
        print(f"\nH={H} raw: HAR-QR significantly better than {len(sig)}/10 "
              f"(NW+HLN); MCS90 = {c31[-1]['mcs90_raw']}", flush=True)

        # --- 3.2 recalibrated: loss, MCS incl. combination, paired tests ---
        L = loss_matrix(rec, idx)
        # Equal-weight combination of the eleven recalibrated forecasts.
        fc = pd.DataFrame({m: rec[m].reindex(idx)["var_forecast"] for m in MODELS})
        realized = rec[MODELS[0]].reindex(idx)["realized"]
        combo = pd.DataFrame({"var_forecast": fc.mean(axis=1), "realized": realized})
        combo["exception"] = (combo["realized"] > combo["var_forecast"]).astype(float)
        L[COMBO] = backtesting.check_loss(
            combo["realized"].to_numpy() - combo["var_forecast"].to_numpy(), ALPHA)

        m90 = mcs(L, alpha=0.10, b=MCS_BLOCK, reps=MCS_REPS)
        m75 = mcs(L, alpha=0.25, b=MCS_BLOCK, reps=MCS_REPS)

        lower, sig_lower = [], []
        for m in MODELS:
            qr, qc = qloss(common[m]), qloss(rec[m])
            if qc < qr:
                lower.append(m)
            r = dm_nw_hln(common[m], rec[m])   # raw vs recalibrated, paired
            r.update({"horizon": H, "stage": "raw_vs_recal", "model": m})
            dm_rows.append(r)
            if r["p_hln"] < 0.05 and r["DM_hln"] > 0:
                sig_lower.append(m)

        combo_rep = backtesting.backtest_report(combo, ALPHA)
        c32.append({
            "horizon": H,
            "mcs90": sorted(m90.loc[m90.in_mcs_TR, "model"].tolist()),
            "mcs75": sorted(m75.loc[m75.in_mcs_TR, "model"].tolist()),
            "combo_in_mcs90": bool(m90.set_index("model").loc[COMBO, "in_mcs_TR"]),
            "combo_in_mcs75": bool(m75.set_index("model").loc[COMBO, "in_mcs_TR"]),
            "combo_qloss": float(L[COMBO].mean()),
            "combo_exception_rate": combo_rep["realized_exceptions"] / combo_rep["n_forecasts"],
            "combo_kupiec_p": combo_rep["kupiec_uc"]["pvalue"],
            "n_lower_after_recal": len(lower),
            "n_significantly_lower": len(sig_lower),
            "significantly_lower": sig_lower,
            "ql_spread_raw": float(max(qloss(common[m]) for m in MODELS)
                                   - min(qloss(common[m]) for m in MODELS)),
            "ql_spread_recal": float(max(qloss(rec[m]) for m in MODELS)
                                     - min(qloss(rec[m]) for m in MODELS)),
        })
        print(f"H={H} recal: MCS90 = {c32[-1]['mcs90']}", flush=True)
        print(f"  combination in MCS90: {c32[-1]['combo_in_mcs90']}, "
              f"QL falls for {len(lower)}/11, significant for {len(sig_lower)}", flush=True)

        zero_rows.append(zero_spell_regression(rec, spell, H))

    out["C31_dm_vs_har"] = c31
    out["C32_recalibrated"] = c32
    out["zero_spell"] = zero_rows

    pd.DataFrame(dm_rows).to_csv(OUT / "dm_nw_hln.csv", index=False)
    (OUT / "response_numbers.json").write_text(json.dumps(out, indent=2, default=str))

    print("\n=== zero-spell regression ===")
    for z in zero_rows:
        print(f"  H={z['horizon']}: beta={z['beta_spell']:.5f} (p={z['p']:.3f}), "
              f"rate>24h={100*z['rate_spell_gt24']:.1f}% (n={z['n_spell_gt24']}, "
              f"{z['n_origins_gt24']} origins) vs {100*z['rate_spell_le24']:.1f}% "
              f"(n={z['n_spell_le24']})")
        print(f"       any zero spell: {100*z['rate_spell_gt0']:.1f}% "
              f"(n={z['n_spell_gt0']}) vs none {100*z['rate_spell_eq0']:.1f}% "
              f"(n={z['n_spell_eq0']})")
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
