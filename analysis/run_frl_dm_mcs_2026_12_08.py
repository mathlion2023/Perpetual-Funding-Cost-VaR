"""Referee round 1 (Reviewer 1, 7 December 2026), item 3: formal model
comparison on quantile loss, before and after recalibration.

The referee asks for two things that the submitted letter did not report:

  3a. Is HAR-QR's lowest *raw* quantile loss (Table 3) statistically
      distinguishable from the other ten models?  -> pairwise
      Diebold-Mariano tests against HAR-QR.

  3b. After adaptive conformal recalibration (Table 5 / Table 4 of the
      submitted letter), which of the models that now pass Kupiec also
      achieve low quantile loss?  -> recalibrated quantile loss,
      pairwise DM, and a Model Confidence Set (Hansen, Lunde & Nason,
      2011) over the eleven models.

Nothing here re-estimates a model.  Both the raw forecasts and the
recalibration layer are deterministic given the published backtest CSVs,
so this script reads the headline run's per-origin output and produces the
new tables.  Conventions are inherited from the existing code so the new
numbers are comparable with the published ones:

  * common sample across all eleven models (backtesting.common_sample),
  * check (tick) loss at alpha = 0.95 (backtesting.check_loss),
  * DM with HAC_LAGS = 2 unweighted autocovariance terms
    (new_models_inference.dm_hac), Benjamini-Hochberg FDR within horizon,
  * adaptive conformal recalibration at gamma = 0.02, applied to each
    model's own full series and then reindexed to the common origins
    (summarise_lagfix_run.model_table).

Run:  python -m analysis.run_frl_dm_mcs_2026_12_08
"""

from __future__ import annotations

import itertools
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from . import backtesting, config, recalibration
from .new_models_inference import HAC_LAGS, bh_fdr, dm_hac

MODELS = [
    "historical_simulation", "direct_quantile", "caviar", "har_quantile",
    "arx_garch_t", "gas_t", "ms_garch_t", "sv_t", "svj_t", "rough_vol",
    "stationary_bootstrap",
]
BENCHMARK = "har_quantile"
RECAL_GAMMA = 0.02

# MCS settings.  Block length 3 for the stationary bootstrap matches the
# HAC_LAGS = 2 truncation already used for DM (lags + 1 terms), so the two
# procedures make the same assumption about how far dependence between
# consecutive origins reaches.  Origins are non-overlapping and spaced H
# hours apart, so this is deliberately conservative.
MCS_BLOCK = 3
MCS_B = 5000
MCS_ALPHA = 0.10  # Hansen-Lunde-Nason's conventional MCS confidence level

BASE_RUN = Path(os.environ.get(
    "FCVAR_BASE_RUN", config.OUTPUT_DIR / "full_run_2026_11_25_svjtfix_2022_2025"))
OUT_DIR = Path(os.environ.get(
    "FCVAR_DM_MCS_OUT", config.OUTPUT_DIR / "frl_dm_mcs_2026_12_08"))


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def load_backtests(H: int) -> dict[str, pd.DataFrame]:
    return {
        m: pd.read_csv(BASE_RUN / f"H{H}" / f"backtest_{m}_H{H}.csv",
                       index_col="origin", parse_dates=["origin"])
        for m in MODELS
    }


def recalibrated(res: dict[str, pd.DataFrame], idx: pd.Index) -> dict[str, pd.DataFrame]:
    """ACI-recalibrate each model on its own full series, then restrict to the
    common origins -- the order used in summarise_lagfix_run.model_table, so
    the recalibrated quantile losses here reproduce model_table_common_H*.csv."""
    out = {}
    for m in MODELS:
        rec = recalibration.aci_recalibrate(res[m], config.VAR_ALPHA, gamma=RECAL_GAMMA)
        out[m] = rec.reindex(idx).dropna(subset=["var_forecast"])
    return out


def loss_matrix(res: dict[str, pd.DataFrame], idx: pd.Index) -> pd.DataFrame:
    """Per-origin check loss, origins x models, on the common index."""
    cols = {}
    for m in MODELS:
        d = res[m].reindex(idx)
        u = d["realized"].to_numpy() - d["var_forecast"].to_numpy()
        cols[m] = backtesting.check_loss(u, config.VAR_ALPHA)
    L = pd.DataFrame(cols, index=idx)
    if L.isna().any().any():
        raise ValueError("loss matrix has NaNs on the common sample")
    return L


# --------------------------------------------------------------------------
# Diebold-Mariano
# --------------------------------------------------------------------------
def dm_against_benchmark(res: dict[str, pd.DataFrame], horizon: int, stage: str) -> pd.DataFrame:
    """DM of each model against HAR-QR.  Sign convention follows
    backtesting.diebold_mariano_test: DM > 0 means the first argument has the
    higher (worse) loss.  We put the competitor first, so DM > 0 means the
    competitor is worse than HAR-QR."""
    rows = []
    for m in MODELS:
        if m == BENCHMARK:
            continue
        d = dm_hac(res[m], res[BENCHMARK], config.VAR_ALPHA, HAC_LAGS)
        rows.append({"horizon": horizon, "stage": stage, "model": m,
                     "n": d["n"], "DM": d["DM"], "p": d["p"],
                     "mean_loss_diff": d["mean_loss_diff"]})
    df = pd.DataFrame(rows)
    df["p_fdr"] = bh_fdr(df["p"].to_numpy())
    return df


def dm_all_pairs(res: dict[str, pd.DataFrame], horizon: int, stage: str) -> pd.DataFrame:
    rows = []
    for a, b in itertools.combinations(MODELS, 2):
        d = dm_hac(res[a], res[b], config.VAR_ALPHA, HAC_LAGS)
        rows.append({"horizon": horizon, "stage": stage, "a": a, "b": b,
                     "n": d["n"], "DM": d["DM"], "p": d["p"]})
    df = pd.DataFrame(rows)
    df["p_fdr"] = bh_fdr(df["p"].to_numpy())
    return df


# --------------------------------------------------------------------------
# Model Confidence Set (Hansen, Lunde & Nason, 2011)
# --------------------------------------------------------------------------
def _stationary_bootstrap_indices(n: int, b: int, reps: int, rng: np.random.Generator) -> np.ndarray:
    """Politis & Romano (1994) stationary bootstrap index matrix, reps x n."""
    p = 1.0 / b
    idx = np.empty((reps, n), dtype=np.int64)
    starts = rng.integers(0, n, size=(reps, n))
    continue_draw = rng.random((reps, n)) >= p
    idx[:, 0] = starts[:, 0]
    for t in range(1, n):
        prev_plus = (idx[:, t - 1] + 1) % n
        idx[:, t] = np.where(continue_draw[:, t], prev_plus, starts[:, t])
    return idx


def _mcs_one(L: pd.DataFrame, boot_means: np.ndarray, obs_means: np.ndarray,
             statistic: str) -> tuple[dict[str, float], dict[str, int]]:
    """One pass of the Hansen, Lunde & Nason (2011) elimination algorithm.

    `statistic` is "TR" (studentised range, eliminated by e_R = argmax_i
    max_j t_ij) or "Tmax" (studentised model-average differential,
    eliminated by e_max = argmax_i t_i.).  The two statistics have
    different elimination rules and therefore different elimination
    sequences, so each needs its own pass.

    MCS p-values are the running maximum over rounds, hence non-decreasing
    in elimination order; the MCS at level alpha is {p >= alpha}.
    """
    col_of = {c: j for j, c in enumerate(L.columns)}
    alive = list(L.columns)
    pvals: dict[str, float] = {}
    rounds: dict[str, int] = {}
    running = 0.0
    rnd = 0

    while len(alive) > 1:
        rnd += 1
        j = [col_of[c] for c in alive]
        k = len(j)
        obs = obs_means[j]                           # k
        bc = boot_means[:, j] - obs                  # reps x k, centred

        d_obs = obs[:, None] - obs[None, :]          # k x k
        d_boot = bc[:, :, None] - bc[:, None, :]     # reps x k x k
        var_d = (d_boot ** 2).mean(axis=0)           # k x k, bootstrap var
        np.fill_diagonal(var_d, np.inf)              # force t_ii = 0
        sd = np.sqrt(np.maximum(var_d, 1e-300))
        t_obs = d_obs / sd                           # k x k

        if statistic == "TR":
            T_obs = float(np.abs(t_obs).max())
            T_boot = np.abs(d_boot / sd[None, :, :]).max(axis=(1, 2))
            elim = int(np.argmax(t_obs.max(axis=1)))     # e_R
        elif statistic == "Tmax":
            di_obs = d_obs.sum(axis=1) / (k - 1)         # k   (d_i.)
            di_boot = d_boot.sum(axis=2) / (k - 1)       # reps x k
            sdi = np.sqrt(np.maximum((di_boot ** 2).mean(axis=0), 1e-300))
            ti_obs = di_obs / sdi
            T_obs = float(ti_obs.max())
            T_boot = (di_boot / sdi[None, :]).max(axis=1)
            elim = int(np.argmax(ti_obs))                # e_max
        else:
            raise ValueError(statistic)

        running = max(running, float((T_boot >= T_obs).mean()))
        worst = alive[elim]
        pvals[worst] = running
        rounds[worst] = rnd
        alive.remove(worst)

    pvals[alive[0]] = 1.0
    rounds[alive[0]] = rnd + 1
    return pvals, rounds


def mcs(L: pd.DataFrame, alpha: float = MCS_ALPHA, b: int = MCS_BLOCK,
        reps: int = MCS_B, seed: int = config.RANDOM_SEED) -> pd.DataFrame:
    """Model Confidence Set on a loss matrix (origins x models), reported for
    both the T_R and T_max statistics of Hansen, Lunde & Nason (2011), with a
    stationary bootstrap for the null distribution.

    Validated against arch 8.0.0's arch.bootstrap.MCS (method="R",
    bootstrap="stationary", block_size=3, reps=5000) on 2026-12-08: the 90%
    confidence sets agree exactly at both horizons and both stages, under
    independent random seeds.  Run `validate_against_arch()` to repeat the
    check.
    """
    rng = np.random.default_rng(seed)
    n = L.shape[0]
    Lv = L.to_numpy()
    boot_idx = _stationary_bootstrap_indices(n, b, reps, rng)
    boot_means = Lv[boot_idx].mean(axis=1)          # reps x m
    obs_means = Lv.mean(axis=0)                     # m

    p_R, rnd_R = _mcs_one(L, boot_means, obs_means, "TR")
    p_max, rnd_max = _mcs_one(L, boot_means, obs_means, "Tmax")

    rows = []
    for mname in L.columns:
        rows.append({
            "model": mname,
            "mean_loss": float(L[mname].mean()),
            "mcs_p_TR": p_R[mname],
            "mcs_p_Tmax": p_max[mname],
            "elim_round_TR": rnd_R[mname],
            "elim_round_Tmax": rnd_max[mname],
            "in_mcs_TR": p_R[mname] >= alpha,
            "in_mcs_Tmax": p_max[mname] >= alpha,
        })
    return pd.DataFrame(rows).sort_values("mean_loss").reset_index(drop=True)


def validate_against_arch(reps: int = MCS_B) -> bool:
    """Independent check of `mcs` against arch.bootstrap.MCS.

    The two implementations share no code and draw their own bootstrap
    samples, so agreement on the 90% confidence set at both horizons and
    both stages is evidence that the elimination algorithm here is right.
    """
    from arch.bootstrap import MCS as ArchMCS  # optional dependency

    ok = True
    for H in config.HORIZONS_HOURS:
        res = load_backtests(H)
        common = backtesting.common_sample(res)
        idx = next(iter(common.values())).index
        for stage, series in (("raw", common), ("recalibrated", recalibrated(res, idx))):
            L = loss_matrix(series, idx)
            mine = mcs(L).set_index("model")
            ref = ArchMCS(L, size=MCS_ALPHA, reps=reps, block_size=MCS_BLOCK,
                          bootstrap="stationary", method="R", seed=42)
            ref.compute()
            p = ref.pvalues["Pvalue"]
            a = set(mine.index[mine["in_mcs_TR"]])
            b = set(p.index[p >= MCS_ALPHA])
            same = a == b
            ok &= same
            print(f"H{H} {stage:13s} identical={same}  mine={sorted(a)}")
            if not same:
                print(f"{'':18s} arch={sorted(b)}")
    return ok


# --------------------------------------------------------------------------
def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dm_bench, dm_pairs, mcs_tabs, coverage = [], [], [], []

    for H in config.HORIZONS_HOURS:
        res = load_backtests(H)
        common = backtesting.common_sample(res)
        idx = next(iter(common.values())).index
        rec = recalibrated(res, idx)

        print(f"\n=== H={H}: {len(idx)} common origins ===")

        for stage, series in (("raw", common), ("recalibrated", rec)):
            dm_bench.append(dm_against_benchmark(series, H, stage))
            dm_pairs.append(dm_all_pairs(series, H, stage))

            L = loss_matrix(series, idx)
            t = mcs(L)
            t.insert(0, "stage", stage)
            t.insert(0, "horizon", H)
            mcs_tabs.append(t)

            # Coverage alongside loss, so the referee's "which of the models
            # that pass Kupiec also have low QL" can be read off one table.
            for mname in MODELS:
                r = backtesting.backtest_report(series[mname], config.VAR_ALPHA)
                coverage.append({
                    "horizon": H, "stage": stage, "model": mname,
                    "n": r["n_forecasts"], "exceptions": r["realized_exceptions"],
                    "exception_rate": r["realized_exceptions"] / r["n_forecasts"],
                    "kupiec_p": r["kupiec_uc"]["pvalue"],
                    "cc_p": r["christoffersen_conditional_coverage"]["pvalue"],
                    "qloss": r["quantile_loss"],
                })

            print(f"-- {stage}: MCS_90 (T_R) = "
                  f"{sorted(t.loc[t.in_mcs_TR, 'model'].tolist())}")
            print(f"   MCS_90 (T_max) = "
                  f"{sorted(t.loc[t.in_mcs_Tmax, 'model'].tolist())}")

    dm_bench_df = pd.concat(dm_bench, ignore_index=True)
    dm_pairs_df = pd.concat(dm_pairs, ignore_index=True)
    mcs_df = pd.concat(mcs_tabs, ignore_index=True)
    cov_df = pd.DataFrame(coverage)

    dm_bench_df.to_csv(OUT_DIR / "dm_vs_har_qr.csv", index=False)
    dm_pairs_df.to_csv(OUT_DIR / "dm_all_pairs.csv", index=False)
    mcs_df.to_csv(OUT_DIR / "mcs.csv", index=False)
    cov_df.to_csv(OUT_DIR / "coverage_and_qloss.csv", index=False)

    meta = {
        "base_run": str(BASE_RUN),
        "models": MODELS,
        "benchmark": BENCHMARK,
        "alpha": config.VAR_ALPHA,
        "hac_lags": HAC_LAGS,
        "recal_gamma": RECAL_GAMMA,
        "mcs": {"block": MCS_BLOCK, "reps": MCS_B, "alpha": MCS_ALPHA,
                "seed": config.RANDOM_SEED},
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2))

    print(f"\nWrote {OUT_DIR}")
    print("\n--- DM against HAR-QR ---")
    print(dm_bench_df.to_string(index=False))
    print("\n--- MCS ---")
    print(mcs_df.to_string(index=False))


if __name__ == "__main__":
    main()
