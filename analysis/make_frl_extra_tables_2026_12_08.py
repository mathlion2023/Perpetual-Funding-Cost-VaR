"""LaTeX tables for the round-1 revision (December 2026).

Reads the outputs of

  * analysis/run_frl_dm_mcs_2026_12_08.py    (DM and MCS comparisons)
  * analysis/run_frl_horizon_window_grid_2026_12_08.py
        (item 1: horizons 1--7 days; item 2: common rolling windows)

and writes one .tex fragment per new appendix table, plus a plain-text
digest used in the response letter.  Table numbers continue the submitted
online appendix, which ends at Table A10.

Run:  python -m analysis.make_frl_extra_tables_2026_12_08
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config
from .run_frl_dm_mcs_2026_12_08 import OUT_DIR as DM_DIR
from .run_frl_horizon_window_grid_2026_12_08 import (HORIZON_GRID, OUT_ROOT as GRID_ROOT,
                                              WINDOW_GRID_DAYS)

OUT = config.OUTPUT_DIR / "frl_extra_tables_2026_12_08"

# Display names and the family ordering used in Table 3 of the article.
NAME = {
    "direct_quantile": "Quantile regression",
    "caviar": "CAViaR",
    "har_quantile": "HAR-QR",
    "arx_garch_t": "ARX--GARCH-$t$",
    "gas_t": "GAS-$t$",
    "ms_garch_t": "MS-GARCH-$t$",
    "sv_t": "SV-$t$",
    "svj_t": "SVJ-$t$",
    "rough_vol": "Fractional kernel",
    "historical_simulation": "Historical simulation",
    "stationary_bootstrap": "Stationary bootstrap",
}
FAMILIES = [
    ("Direct-quantile", ["direct_quantile", "caviar", "har_quantile"]),
    ("Parametric-density", ["arx_garch_t", "gas_t", "ms_garch_t", "sv_t",
                            "svj_t", "rough_vol"]),
    ("Resampling", ["historical_simulation", "stationary_bootstrap"]),
]
ORDER = [m for _, ms in FAMILIES for m in ms]


def fp(p: float) -> str:
    """p-value in the article's style: <0.001 below that, else 3 decimals."""
    if pd.isna(p):
        return "--"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def ql(x: float) -> str:
    """Quantile loss in units of 1e-4, as in Table 3 of the article."""
    return "--" if pd.isna(x) else f"{x * 1e4:.2f}"


def num(x: float, dp: int = 2) -> str:
    """Signed number with a typographic minus, matching the article's tables
    (e.g. Table 1 writes $-$6.139, not -6.139). An ASCII hyphen renders as a
    hyphen, which is visibly shorter than the minus used elsewhere."""
    if pd.isna(x):
        return "--"
    s = f"{abs(x):.{dp}f}"
    return ("$-$" + s) if x < 0 else s


def table(caption: str, label: str, colspec: str, header: str,
          body: list[str]) -> str:
    return ("\\begin{table}[H]\n\\centering\\small\n"
            f"\\caption{{{caption}}}\\label{{{label}}}\n"
            "\\begin{adjustbox}{max width=\\textwidth}\n"
            f"\\begin{{tabular}}{{{colspec}}}\n\\toprule\n{header}\n\\midrule\n"
            + "\n".join(body)
            + "\n\\bottomrule\n\\end{tabular}\n\\end{adjustbox}\n\\end{table}\n")


def family_rows(ncol: int, row_of) -> list[str]:
    """Emit the family subheadings used in Table 3, then one row per model."""
    out = []
    for fam, members in FAMILIES:
        out.append(f"\\multicolumn{{{ncol}}}{{l}}{{\\emph{{{fam}}}}}\\\\")
        out.extend(row_of(m) for m in members)
    return out


# --------------------------------------------------------------------------
# A11: Diebold-Mariano against HAR-QR
# --------------------------------------------------------------------------
def table_dm(dm: pd.DataFrame) -> str:
    d = dm.set_index(["horizon", "stage", "model"])

    def row(m: str) -> str:
        if m == "har_quantile":
            return ("HAR-QR (benchmark) & \\multicolumn{8}{c}{\\emph{--}}\\\\")
        cells = []
        for H in (72, 168):
            for stage in ("raw", "recalibrated"):
                r = d.loc[(H, stage, m)]
                cells += [num(r["DM"]), fp(r["p"]), fp(r["p_fdr"])]
        return f"{NAME[m]} & " + " & ".join(cells) + "\\\\"

    header = (
        "& \\multicolumn{6}{c}{3-day ($H=72$)} & \\multicolumn{6}{c}{7-day ($H=168$)}\\\\\n"
        "\\cmidrule(lr){2-7}\\cmidrule(lr){8-13}\n"
        "& \\multicolumn{3}{c}{Raw} & \\multicolumn{3}{c}{Recalibrated}"
        " & \\multicolumn{3}{c}{Raw} & \\multicolumn{3}{c}{Recalibrated}\\\\\n"
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\\cmidrule(lr){11-13}\n"
        "Model & DM & $p$ & $p_{\\text{FDR}}$ & DM & $p$ & $p_{\\text{FDR}}$"
        " & DM & $p$ & $p_{\\text{FDR}}$ & DM & $p$ & $p_{\\text{FDR}}$\\\\")

    rows = []
    for fam, members in FAMILIES:
        rows.append(f"\\multicolumn{{13}}{{l}}{{\\emph{{{fam}}}}}\\\\")
        for m in members:
            if m == "har_quantile":
                rows.append("HAR-QR & \\multicolumn{12}{c}{\\emph{benchmark}}\\\\")
            else:
                rows.append(row(m))

    caption = (
        "Diebold--Mariano tests of mean quantile loss against HAR-QR, the model "
        "with the lowest raw quantile loss in Table~3 of the article. Each test "
        "uses the common sample (325 origins at 3 days, 139 at 7 days) and a "
        "heteroskedasticity- and autocorrelation-consistent variance with two "
        "autocovariance terms; $p_{\\text{FDR}}$ applies the Benjamini--Hochberg "
        "correction across the ten comparisons within each horizon and stage. "
        "A positive DM statistic means the model in that row has \\emph{higher} "
        "(worse) quantile loss than HAR-QR. `Raw' is the forecast before "
        "recalibration; `Recalibrated' is after adaptive conformal recalibration "
        "($\\gamma=0.02$).")
    return table(caption, "tab:A11", "l cccccc cccccc", header, rows)


# --------------------------------------------------------------------------
# A12: Model Confidence Set
# --------------------------------------------------------------------------
def table_mcs(mcs: pd.DataFrame, cov: pd.DataFrame) -> str:
    m = mcs.set_index(["horizon", "stage", "model"])
    c = cov.set_index(["horizon", "stage", "model"])

    def panel(stage: str) -> list[str]:
        def row(name: str) -> str:
            cells = []
            for H in (72, 168):
                r, k = m.loc[(H, stage, name)], c.loc[(H, stage, name)]
                star = "$^{*}$" if r["in_mcs_TR"] else ""
                cells += [ql(r["mean_loss"]) + star, fp(k["kupiec_p"]),
                          f"{r['mcs_p_TR']:.3f}", f"{r['mcs_p_Tmax']:.3f}"]
            return f"{NAME[name]} & " + " & ".join(cells) + "\\\\"
        return family_rows(9, row)

    header = ("& \\multicolumn{4}{c}{3-day ($H=72$)} & \\multicolumn{4}{c}{7-day ($H=168$)}\\\\\n"
              "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n"
              "Model & QL & UC & $p^{\\text{MCS}}_{T_R}$ & $p^{\\text{MCS}}_{T_{\\max}}$"
              " & QL & UC & $p^{\\text{MCS}}_{T_R}$ & $p^{\\text{MCS}}_{T_{\\max}}$\\\\")

    body = (["\\multicolumn{9}{l}{\\emph{Panel A. Raw forecasts}}\\\\"] + panel("raw")
            + ["\\addlinespace",
               "\\multicolumn{9}{l}{\\emph{Panel B. After adaptive conformal recalibration}}\\\\"]
            + panel("recalibrated"))

    caption = (
        "Model Confidence Set \\citep{hansen2011model} over the eleven models, on "
        "the common sample. QL is mean quantile loss ($\\times10^{4}$); UC is the "
        "Kupiec unconditional-coverage $p$-value, shown alongside so that "
        "coverage and loss can be read together. UC is "
        "computed here on the common sample, whereas Table~3 of the article "
        "reports it on each model's own usable origins, so the two differ "
        "slightly; neither changes which models are rejected. "
        "$p^{\\text{MCS}}$ are MCS $p$-values under the range statistic "
        "$T_R$ and the maximum statistic $T_{\\max}$, from 5{,}000 stationary-"
        "bootstrap resamples with mean block length 3 origins. An asterisk marks "
        "membership of the 90\\% MCS under $T_R$. A model is in the MCS when its "
        "MCS $p$-value is at least 0.10; the $T_{\\max}$ set is the wider of the "
        "two and is reported alongside rather than instead of $T_R$.")
    return table(caption, "tab:A12", "l cccc cccc", header, body)


# --------------------------------------------------------------------------
# A13: horizons 1-7 days
# --------------------------------------------------------------------------
def load_grid(window: str) -> pd.DataFrame:
    """Every horizon must be present: a table built from a half-finished grid
    would silently look like a complete one."""
    frames, missing = [], []
    for H in HORIZON_GRID:
        f = GRID_ROOT / window / f"H{H}" / "model_table.csv"
        if f.exists():
            frames.append(pd.read_csv(f))
        else:
            missing.append(H)
    if missing:
        raise FileNotFoundError(
            f"{window}: horizons {missing} not finished -- refusing to write a partial grid")
    return pd.concat(frames, ignore_index=True)


def table_horizons(g: pd.DataFrame) -> str:
    d = g.set_index(["horizon", "model"])
    hs = sorted(h for h in HORIZON_GRID if h in set(g["horizon"]))

    def row(name: str) -> str:
        cells = []
        for H in hs:
            r = d.loc[(H, name)]
            cells.append(f"{100 * r['rate_own']:.1f} [{fp(r['kupiec_p_own'])}]")
        return f"{NAME[name]} & " + " & ".join(cells) + "\\\\"

    ncol = len(hs) + 1
    header = ("Model & " + " & ".join(f"{H // 24} day{'s' if H > 24 else ''}"
                                      for H in hs) + "\\\\")
    body = family_rows(ncol, row)
    origins = " & ".join(str(int(d.loc[(H, "historical_simulation")]["n_own"]))
                         for H in hs)
    body += ["\\addlinespace", f"Origins (historical simulation) & {origins}\\\\"]

    caption = (
        "Raw 95\\% funding-cost VaR exception rate (\\%) at every "
        "horizon from 1 to 7 days, with the Kupiec unconditional-coverage "
        "$p$-value in brackets, on each model's own usable origins. The "
        "specification is otherwise that of Table~3 of the article: "
        "non-overlapping origins spaced $H$ hours apart, a 180-day burn-in, and "
        "the estimation windows of Table~A1. The 3-day and 7-day columns "
        "reproduce Table~3. The number of origins falls as $H$ rises because "
        "origins do not overlap.")
    return table(caption, "tab:A13", "l" + "c" * len(hs), header, body)


# --------------------------------------------------------------------------
# A14: common rolling windows
# --------------------------------------------------------------------------
def table_windows() -> str:
    frames, missing = [], []
    for w in ("expanding",) + tuple(f"roll{d}d" for d in WINDOW_GRID_DAYS):
        for H in (72, 168):
            f = GRID_ROOT / w / f"H{H}" / "model_table.csv"
            if f.exists():
                frames.append(pd.read_csv(f))
            else:
                missing.append(f"{w}/H{H}")
    if missing:
        raise FileNotFoundError(
            f"cells {missing} not finished -- refusing to write a partial table")
    g = pd.concat(frames, ignore_index=True)
    d = g.set_index(["window", "horizon", "model"])
    wins = [("expanding", "Expanding")] + [(f"roll{x}d", f"Rolling {x}d")
                                           for x in WINDOW_GRID_DAYS]

    def row(name: str) -> str:
        cells = []
        for H in (72, 168):
            for key, _ in wins:
                r = d.loc[(key, H, name)]
                cells.append(f"{100 * r['rate_own']:.1f} [{fp(r['kupiec_p_own'])}]")
        return f"{NAME[name]} & " + " & ".join(cells) + "\\\\"

    nw = len(wins)
    header = (f"& \\multicolumn{{{nw}}}{{c}}{{3-day ($H=72$)}}"
              f" & \\multicolumn{{{nw}}}{{c}}{{7-day ($H=168$)}}\\\\\n"
              f"\\cmidrule(lr){{2-{1 + nw}}}\\cmidrule(lr){{{2 + nw}-{1 + 2 * nw}}}\n"
              "Model & " + " & ".join(lab for _, lab in wins) + " & "
              + " & ".join(lab for _, lab in wins) + "\\\\")
    body = family_rows(1 + 2 * nw, row)

    caption = (
        "Raw 95\\% funding-cost VaR exception rate (\\%) with the "
        "Kupiec unconditional-coverage $p$-value in brackets, under the article's "
        "estimation windows (`Expanding', the specification of Table~A1, in which "
        "ARX--GARCH-$t$ alone uses a 180-day rolling window) and under a common "
        "rolling window of 180 and 365 days applied to all eleven models. The "
        "`Expanding' columns reproduce Table~3 of the article. ARX--GARCH-$t$ is "
        "identical in the first two columns of each horizon by construction, "
        "because its own window is already a 180-day rolling one.")
    return table(caption, "tab:A14", "l" + "c" * (2 * nw), header, body)


# --------------------------------------------------------------------------
def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    dm = pd.read_csv(DM_DIR / "dm_vs_har_qr.csv")
    mcs = pd.read_csv(DM_DIR / "mcs.csv")
    cov = pd.read_csv(DM_DIR / "coverage_and_qloss.csv")

    (OUT / "tableA11_dm_vs_harqr.tex").write_text(table_dm(dm), encoding="utf-8")
    (OUT / "tableA12_mcs.tex").write_text(table_mcs(mcs, cov), encoding="utf-8")
    print("wrote A11, A12")

    try:
        (OUT / "tableA13_horizons.tex").write_text(
            table_horizons(load_grid("expanding")), encoding="utf-8")
        print("wrote A13")
    except FileNotFoundError as e:
        print(f"A13 skipped -- grid still running ({e})")

    try:
        (OUT / "tableA14_windows.tex").write_text(table_windows(), encoding="utf-8")
        print("wrote A14")
    except (FileNotFoundError, ValueError, KeyError) as e:
        print(f"A14 skipped -- grid still running ({e})")

    print(f"\nOutput in {OUT}")


if __name__ == "__main__":
    main()
