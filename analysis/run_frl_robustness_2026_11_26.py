"""FRL robustness tests requested by Tina (Comments for FRL.docx, 2026-11-26).

Parts (run separately; each writes to --out):

  fast     Test 8  static split-conformal baseline for all eleven models
           Test 5  sub-period exception rates (2022-04..2022-12 vs 2023-01..2025-06)
           Test 1  short side: Table 2 (bound vs realised drain, PACR>0),
                   Table 4 (price-only VaR breach cross-tab), Table 5 (reserve
                   policies + McNemar), plus a sign check of every funding
                   reserve component (nesting claim behind McNemar wording).
  ablation Test 7  contract-aware ablation with an hourly IID bootstrap of the
                   premium (reproduces the letter) and a stationary block
                   bootstrap (mean block 24h), dampener/cap on/off.
  models   Tests 2/3  all eleven models at a given alpha / first-origin offset.

Inputs are the svjtfix 2022-2025 run that produced the letter's tables, so no
existing output is overwritten.

Usage:
  py -m analysis.run_frl_robustness_2026_11_26 fast --out analysis/output/frl_robustness_2026_11_26
  py -m analysis.run_frl_robustness_2026_11_26 ablation --out ...
  py -m analysis.run_frl_robustness_2026_11_26 models --horizon 72 --alpha 0.90 --offset 0 --out ...
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from . import backtesting, collateral_erosion as ce, config, stage1_omission
from .models import base, caviar, historical_simulation, mean_funding, stochastic_vol
from .models.block_bootstrap import stationary_bootstrap_paths
from .models.contract_aware import _apply_rule
from .recalibration import aci_recalibrate, rolling_quantile_recalibrate

RUN_DIR = Path("analysis/output/full_run_2026_11_25_svjtfix_2022_2025")
MODELS = ["historical_simulation", "direct_quantile", "caviar", "har_quantile", "arx_garch_t", "gas_t",
          "ms_garch_t", "sv_t", "svj_t", "rough_vol", "stationary_bootstrap"]
HORIZONS = (72, 168)
LEVERAGES = (2, 5, 10)


def load_panel() -> pd.DataFrame:
    return pd.read_parquet(RUN_DIR / "H72" / "panel.parquet")


def load_bt(name: str, h: int) -> pd.DataFrame:
    return pd.read_csv(RUN_DIR / f"H{h}" / f"backtest_{name}_H{h}.csv", parse_dates=["origin"]).set_index("origin")


def summarise(df: pd.DataFrame, alpha: float) -> dict:
    d = df.dropna(subset=["var_forecast", "realized"])
    exc = (d["realized"] > d["var_forecast"]).astype(float).to_numpy()
    uc = backtesting.kupiec_uc_test(exc, alpha)
    cc = backtesting.christoffersen_conditional_coverage_test(exc, alpha)
    return {"n": len(d), "exceptions": int(exc.sum()), "rate": float(exc.mean()) if len(d) else np.nan,
            "uc_p": uc["pvalue"], "cc_p": cc["pvalue"],
            "ql": backtesting.quantile_loss(d.assign(exception=exc), alpha)}


# ---------------------------------------------------------------- fast part
def test8_static_conformal(out: Path) -> pd.DataFrame:
    rows = []
    for h in HORIZONS:
        for m in MODELS:
            bt = load_bt(m, h)
            for label, df in (("raw", bt), ("static", rolling_quantile_recalibrate(bt)),
                              ("adaptive", aci_recalibrate(bt, gamma=0.02))):
                rows.append({"horizon": h, "model": m, "version": label, **summarise(df, 0.95)})
    res = pd.DataFrame(rows)
    res.to_csv(out / "test8_static_vs_adaptive_conformal.csv", index=False)
    return res


def test5_subperiods(out: Path) -> pd.DataFrame:
    cut = pd.Timestamp("2023-01-01", tz="UTC")
    rows = []
    for h in HORIZONS:
        for m in MODELS:
            bt = load_bt(m, h)
            for label, df in (("raw", bt), ("adaptive", aci_recalibrate(bt, gamma=0.02))):
                for per, sub in (("2022", df[df.index < cut]), ("2023_2025", df[df.index >= cut])):
                    rows.append({"horizon": h, "model": m, "version": label, "period": per, **summarise(sub, 0.95)})
    res = pd.DataFrame(rows)
    res.to_csv(out / "test5_subperiods.csv", index=False)
    return res


def mcnemar(a: pd.Series, b: pd.Series) -> dict:
    df = pd.concat([a.rename("a"), b.rename("b")], axis=1).dropna().astype(bool)
    n01 = int((~df.a & df.b).sum())  # policy fails, P0 does not
    n10 = int((df.a & ~df.b).sum())
    nd = n01 + n10
    p = 1.0 if nd == 0 else binomtest(n01, nd, 0.5).pvalue
    return {"n_paired": len(df), "discordant": nd, "policy_only": n01, "p0_only": n10, "mcnemar_p": p}


def test1_short_side(panel: pd.DataFrame, out: Path, min_train: int) -> dict:
    res: dict = {}
    # Table 2, both directions: realised p99 gross drain and share of windows with PACR>0.
    t2 = []
    for h in HORIZONS:
        ds = ce.build_pacr_dataset(panel, h)
        for d in ("long", "short"):
            gross = panel[f"C_{d}_H{h}"].dropna()
            for k in LEVERAGES:
                pr = ce.pacr_ratio(ds[f"net_max_{d}"].to_numpy(), ds["mark_price_origin"].to_numpy(), k)
                pr = pr[np.isfinite(pr)]
                bound = k * h * 0.005 / 8
                p99 = k * gross.quantile(0.99)
                t2.append({"horizon": h, "direction": d, "leverage": k, "bound_pct_coll": 100 * bound,
                           "p99_drain_pct_coll": 100 * p99, "p99_share_of_bound_pct": 100 * p99 / bound,
                           "pacr_pos_pct": 100 * float((pr > 0).mean()), "n_pacr": len(pr), "n_drain": len(gross)})
    t2 = pd.DataFrame(t2)
    t2.to_csv(out / "test1_table2_both_sides.csv", index=False)

    # Mirror panel for model-based short forecasts: the models simulate f_eff
    # and sum its positive part, ignoring target_col, so a short-side funding
    # VaR needs f_eff negated (C_short = sum of (-f)^+).
    mirror = panel.copy()
    mirror["f_eff"] = -panel["f_eff"]

    t4, t5, signs = [], [], []
    for h in HORIZONS:
        # price-only VaR, short: loss = +R
        pv_short = base.run_rolling_backtest(panel, caviar.direct_quantile_var, f"R_H{h}", h,
                                             feature_cols=stage1_omission.BASELINE_PRICE_FEATURES,
                                             clip_nonnegative=False, min_train_hours=min_train)["var_forecast"]
        pv_long = stage1_omission.price_only_var_backtest(panel, h, min_train_hours=min_train)["var_forecast"]
        svj_long = load_bt("svj_t", h)["var_forecast"]
        svj_short = base.run_rolling_backtest(mirror, stochastic_vol.svj_t_var, f"C_short_H{h}", h,
                                              min_train_hours=min_train, n_sims=500)["var_forecast"]
        # Table 4 cross-tab, on origins where price VaR and SVJ-t proxy are usable (as in the letter)
        for d, pv, svj in (("long", pv_long, svj_long), ("short", pv_short, svj_short)):
            lp = panel[f"L_price_H{h}"] if d == "long" else panel[f"R_H{h}"]
            ln = panel[f"L_net_H{h}"] if d == "long" else panel[f"R_H{h}"] - panel[f"C_signed_H{h}"]
            idx = pv.dropna().index.intersection(svj.dropna().index)
            df = pd.DataFrame({"lp": lp.reindex(idx), "ln": ln.reindex(idx), "v": pv.reindex(idx)})
            df = df.join(panel.loc[idx, stage1_omission.DEFAULT_CONTROLS]).dropna()
            pb, nb = df.lp > df.v, df.ln > df.v
            t4.append({"horizon": h, "direction": d, "usable": len(df), "both": int((pb & nb).sum()),
                       "creates": int((~pb & nb).sum()), "reverses": int((pb & ~nb).sum()),
                       "net_exceedances": int(nb.sum()), "price_exceedances": int(pb.sum())})

        # Table 5, both sides, 10x
        ds = ce.build_pacr_dataset(panel, h)
        for d, pv in (("long", pv_long), ("short", pv_short)):
            pacr = pd.Series(ce.pacr_frac_notional(ds[f"net_max_{d}"].to_numpy(), ds["mark_price_origin"].to_numpy(), 10),
                             index=ds.index)
            tgt = f"C_{d}_H{h}"
            comps = {
                "P1_mean_funding": base.run_rolling_backtest(panel, mean_funding.mean_funding_reserve, tgt, h,
                                                             min_train_hours=min_train)["var_forecast"],
                "P2_historical_tail": (load_bt("historical_simulation", h)["var_forecast"] if d == "long" else
                                       base.run_rolling_backtest(panel, historical_simulation.historical_simulation_var,
                                                                 tgt, h, min_train_hours=min_train)["var_forecast"]),
                "P3_direct_quantile": (load_bt("direct_quantile", h)["var_forecast"] if d == "long" else
                                       base.run_rolling_backtest(panel, caviar.direct_quantile_var, tgt, h,
                                                                 min_train_hours=min_train)["var_forecast"]),
                "P4_svj_t": svj_long if d == "long" else svj_short,
            }
            def shortfall(reserve):
                df = pd.concat([reserve.rename("r"), pacr.rename("p")], axis=1).dropna()
                return (df.p > df.r).astype(float)
            sf0 = shortfall(pv)
            t5.append({"horizon": h, "direction": d, "policy": "P0_price_only", "n": len(sf0),
                       "shortfalls": int(sf0.sum())})
            for name, c in comps.items():
                c = c.reindex(pv.index)
                signs.append({"horizon": h, "direction": d, "policy": name, "min": float(c.min()),
                              "n_negative": int((c < 0).sum())})
                sf = shortfall(pv + c)
                t5.append({"horizon": h, "direction": d, "policy": name, "n": len(sf), "shortfalls": int(sf.sum()),
                           **mcnemar(sf0, sf)})
    pd.DataFrame(t4).to_csv(out / "test1_table4_both_sides.csv", index=False)
    pd.DataFrame(t5).to_csv(out / "test1_table5_both_sides.csv", index=False)
    pd.DataFrame(signs).to_csv(out / "mcnemar_component_signs.csv", index=False)
    return {"t2": t2, "t4": pd.DataFrame(t4), "t5": pd.DataFrame(t5), "signs": pd.DataFrame(signs)}


# ------------------------------------------------------------ ablation part
def ablation_var(train_full, train_labeled, origin_row, *, target_col, alpha=0.95, horizon_hours,
                 scheme="iid", use_dampener=True, use_cap=True, n_sims=2000, seed=0, mean_block=24.0,
                 min_obs=24 * 180):
    x = train_full["basis"].to_numpy(dtype=float)
    if np.isfinite(x).sum() < min_obs:
        return np.nan
    rng = np.random.default_rng(seed)
    if scheme == "iid":
        hist = x[np.isfinite(x)]
        p = rng.choice(hist, size=(n_sims, horizon_hours), replace=True)
    else:
        p = stationary_bootstrap_paths(x, n_sims, horizon_hours, mean_block, rng)
    f = _apply_rule(p, use_dampener, use_cap) / 8.0
    return float(np.quantile(np.clip(f, 0.0, None).sum(axis=1), alpha))


def run_ablation(panel: pd.DataFrame, out: Path, min_train: int) -> pd.DataFrame:
    rows = []
    for h in HORIZONS:
        for scheme in ("iid", "block24"):
            for damp, cap in ((True, True), (False, True), (True, False), (False, False)):
                t0 = time.time()
                bt = base.run_rolling_backtest(panel, ablation_var, f"C_long_H{h}", h, min_train_hours=min_train,
                                               scheme=scheme, use_dampener=damp, use_cap=cap)
                s = summarise(bt, 0.95)
                rows.append({"horizon": h, "scheme": scheme, "dampener": damp, "cap": cap, **s})
                print(f"  H{h} {scheme} damp={damp} cap={cap}: {s['exceptions']}/{s['n']} "
                      f"({100 * s['rate']:.1f}%), UC p={s['uc_p']:.3g} [{time.time() - t0:.0f}s]", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(out / "test7_ablation_iid_vs_block.csv", index=False)
    return res


# -------------------------------------------------------------- models part
def run_models(panel: pd.DataFrame, h: int, alpha: float, offset: int, out: Path, min_train: int) -> None:
    from .run_pipeline import MODEL_REGISTRY
    tag = f"H{h}_a{int(round(alpha * 100))}_off{offset}"
    rows = []
    for m in MODELS:
        fn, kwargs, window = MODEL_REGISTRY[m]
        t0 = time.time()
        done = out / f"backtest_{m}_{tag}.csv"
        if done.exists():  # resume: a stopped run keeps every model it finished
            bt = pd.read_csv(done, parse_dates=["origin"]).set_index("origin")
        else:
            bt = base.run_rolling_backtest(panel, fn, f"C_long_H{h}", h, alpha=alpha,
                                           min_train_hours=min_train + offset, window_hours=window, **kwargs)
            bt.to_csv(done)
        raw = summarise(bt, alpha)
        rec = summarise(aci_recalibrate(bt, alpha=alpha, gamma=0.02), alpha)
        rows.append({"horizon": h, "alpha": alpha, "offset": offset, "model": m,
                     **{f"raw_{k}": v for k, v in raw.items()}, **{f"rec_{k}": v for k, v in rec.items()}})
        print(f"  [{tag}] {m}: raw {raw['exceptions']}/{raw['n']} UC p={raw['uc_p']:.3g}; "
              f"rec {rec['exceptions']}/{rec['n']} UC p={rec['uc_p']:.3g} [{time.time() - t0:.0f}s]", flush=True)
        pd.DataFrame(rows).to_csv(out / f"summary_{tag}.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("part", choices=["fast", "ablation", "models"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--horizon", type=int, default=72)
    ap.add_argument("--alpha", type=float, default=0.95)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--min-train-hours", type=int, default=config.MIN_TRAIN_HOURS)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    panel = load_panel()
    pd.set_option("display.width", 250)
    if a.part == "fast":
        r8 = test8_static_conformal(a.out)
        print(r8.pivot_table(index="model", columns=["horizon", "version"], values=["exceptions", "uc_p"]).round(4))
        r5 = test5_subperiods(a.out)
        print(r5[r5.version == "raw"].pivot_table(index="model", columns=["horizon", "period"], values="rate").round(3))
        r1 = test1_short_side(panel, a.out, a.min_train_hours)
        for k, v in r1.items():
            print(f"\n== {k}\n{v.to_string(index=False)}")
    elif a.part == "ablation":
        print(run_ablation(panel, a.out, a.min_train_hours).to_string(index=False))
    else:
        run_models(panel, a.horizon, a.alpha, a.offset, a.out, a.min_train_hours)


if __name__ == "__main__":
    main()
