"""Build the FRL online-appendix tables (A2-A5, A7) and the robustness
summary counts quoted in the letter, straight from the CSVs written by
run_frl_robustness_2026_11_26.py and run_frl_dq_test_2026_11_26.py, so no
number is transcribed by hand.

  py -m analysis.make_frl_appendix_tables_2026_11_26
writes analysis/output/frl_robustness_2026_11_26/appendix_tables.tex and
prints the summary counts.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path("analysis/output/frl_robustness_2026_11_26")
ORDER = [  # family order used in Table 3
    ("direct_quantile", "Quantile regression"), ("caviar", "CAViaR"), ("har_quantile", "HAR-QR"),
    ("arx_garch_t", "ARX--GARCH-$t$"), ("gas_t", "GAS-$t$"), ("ms_garch_t", "MS-GARCH-$t$"),
    ("sv_t", "SV-$t$"), ("svj_t", "SVJ-$t$"), ("rough_vol", "Fractional kernel"),
    ("historical_simulation", "Historical simulation"), ("stationary_bootstrap", "Stationary bootstrap"),
]
NAME = dict(ORDER)
HZ = {72: "3-day ($H=72$)", 168: "7-day ($H=168$)"}


def fp(p: float) -> str:
    if not np.isfinite(p):
        return "--"
    if p < 0.001:
        return "$<$0.001"
    return f"{p:.3f}"


def table(caption, label, header, colspec, body) -> str:
    return ("\\begin{table}[H]\n\\centering\\small\n"
            f"\\caption{{{caption}}}\\label{{{label}}}\n\\begin{{adjustbox}}{{max width=\\textwidth}}\n"
            f"\\begin{{tabular}}{{{colspec}}}\n\\toprule\n{header}\\\\\n\\midrule\n{body}\\bottomrule\n"
            "\\end{tabular}\n\\end{adjustbox}\n\\end{table}\n\n")


def tests23(summary_lines: list[str]) -> str:
    cfgs = [(0.90, 0, "90\\%"), (0.99, 0, "99\\%"), (0.95, 24, "95\\%, +24h"), (0.95, 48, "95\\%, +48h")]
    body = ""
    for h in (72, 168):
        body += f"\\multicolumn{{9}}{{l}}{{\\emph{{{HZ[h]}}}}}\\\\\n"
        frames = {}
        for a, off, _ in cfgs:
            f = OUT / f"summary_H{h}_a{int(round(a * 100))}_off{off}.csv"
            frames[(a, off)] = pd.read_csv(f).set_index("model") if f.exists() else pd.DataFrame()
        for m, nm in ORDER:
            cells = []
            for a, off, _ in cfgs:
                d = frames[(a, off)]
                if m in d.index:
                    r = d.loc[m]
                    cells += [f"{int(r.raw_exceptions)}/{int(r.raw_n)} [{fp(r.raw_uc_p)}]", fp(r.rec_uc_p)]
                else:
                    cells += ["\\textcolor{red}{pending}", ""]
            body += nm + " & " + " & ".join(cells) + "\\\\\n"
        for a, off, lab in cfgs:
            d = frames[(a, off)]
            if len(d):
                summary_lines.append(
                    f"H{h} {lab}: models done {len(d)}/11; raw reject UC {(d.raw_uc_p < 0.05).sum()}; "
                    f"recalibrated reject UC {(d.rec_uc_p < 0.05).sum()}; raw rate range "
                    f"{100 * d.raw_rate.min():.1f}-{100 * d.raw_rate.max():.1f}%")
    header = (" & \\multicolumn{2}{c}{90\\%} & \\multicolumn{2}{c}{99\\%} & \\multicolumn{2}{c}{95\\%, first origin +24h}"
              " & \\multicolumn{2}{c}{95\\%, first origin +48h}\\\\\nModel & Exc. [UC] & UCr & Exc. [UC] & UCr & Exc. [UC] & UCr & Exc. [UC] & UCr")
    return table("Backtests at other quantile levels and with shifted first origins. Exc.\\ = exceptions/origins of the raw forecast, "
                 "with the Kupiec unconditional-coverage $p$-value in brackets; UCr = Kupiec $p$ after adaptive conformal "
                 "recalibration ($\\gamma=0.02$). Expected exceptions at 99\\% are about 3.3 (3-day) and 1.4 (7-day), so that "
                 "level has little power. Results at the 95\\% level with no shift are in Table~3 of the letter.",
                 "tab:A2", header, "l" + "cc" * 4, body)


def test8(summary_lines: list[str]) -> str:
    d = pd.read_csv(OUT / "test8_static_vs_adaptive_conformal.csv")
    body = ""
    for h in (72, 168):
        body += f"\\multicolumn{{7}}{{l}}{{\\emph{{{HZ[h]}}}}}\\\\\n"
        x = d[d.horizon == h].set_index(["model", "version"])
        for m, nm in ORDER:
            cells = []
            for v in ("raw", "static", "adaptive"):
                r = x.loc[(m, v)]
                cells += [f"{int(r.exceptions)}/{int(r.n)}", fp(r.uc_p)]
            body += nm + " & " + " & ".join(cells) + "\\\\\n"
        for v in ("raw", "static", "adaptive"):
            summary_lines.append(f"test8 H{h} {v}: UC pass {(x.xs(v, level='version').uc_p > 0.05).sum()}/11")
    header = (" & \\multicolumn{2}{c}{Raw} & \\multicolumn{2}{c}{Fixed-level expanding-window} & \\multicolumn{2}{c}{Adaptive conformal}\\\\\n"
              "Model & Exc. & UC & Exc. & UC & Exc. & UC")
    return table("Fixed-level expanding-window recalibration, which updates the calibration sample as forecast "
                 "errors become available but holds the quantile level fixed at the nominal level (Section~A.2), "
                 "compared with adaptive conformal recalibration ($\\gamma=0.02$), 95\\% level. UC = Kupiec $p$-value.",
                 "tab:A3", header, "l" + "cc" * 3, body)


POLICY_LABELS = {"P0_price_only": "P0 price only", "P1_mean_funding": "P1 mean funding",
                 "P2_historical_tail": "P2 historical tail", "P3_direct_quantile": "P3 direct quantile",
                 "P4_svj_t": "P4 SVJ-$t$ forecast"}


def test9(summary_lines: list[str]) -> str:
    d = pd.read_csv(OUT / "test9_dq.csv").set_index(["horizon", "model", "version"])
    body = ""
    for m, nm in ORDER:
        body += nm + " & " + " & ".join(fp(d.loc[(h, m, v), "dq_p"]) for h in (72, 168) for v in ("raw", "adaptive")) + "\\\\\n"
    for h in (72, 168):
        for v in ("raw", "adaptive"):
            summary_lines.append(f"test9 DQ H{h} {v}: reject {(d.xs((h, v), level=('horizon', 'version')).dq_p < 0.05).sum()}/11")
    header = " & \\multicolumn{2}{c}{3-day ($H=72$)} & \\multicolumn{2}{c}{7-day ($H=168$)}\\\\\nModel & Raw & Recalibrated & Raw & Recalibrated"
    return table("Dynamic quantile test of \\citet{engle2004caviar}, $p$-values. The hit sequence is regressed on a "
                 "constant, four lagged hits and the VaR forecast; the statistic is $\\chi^2(6)$ under nominal conditional coverage.",
                 "tab:A4", header, "lcccc", body)


def test5(summary_lines: list[str]) -> str:
    d = pd.read_csv(OUT / "test5_subperiods.csv").set_index(["horizon", "model", "version", "period"])
    body = ""
    for m, nm in ORDER:
        cells = []
        for h in (72, 168):
            for per in ("2022", "2023_2025"):
                r = d.loc[(h, m, "raw", per)]
                rr = d.loc[(h, m, "adaptive", per)]
                cells += [f"{int(r.exceptions)}/{int(r.n)} [{fp(r.uc_p)}]", f"{int(rr.exceptions)}/{int(rr.n)}"]
        body += nm + " & " + " & ".join(cells) + "\\\\\n"
    for h in (72, 168):
        for per in ("2022", "2023_2025"):
            x = d.xs((h, "raw", per), level=("horizon", "version", "period"))
            summary_lines.append(f"test5 H{h} {per}: raw reject UC {(x.uc_p < 0.05).sum()}/11; pooled rate "
                                 f"{100 * x.exceptions.sum() / x.n.sum():.1f}%")
    header = (" & \\multicolumn{4}{c}{3-day ($H=72$)} & \\multicolumn{4}{c}{7-day ($H=168$)}\\\\\n"
              " & \\multicolumn{2}{c}{2022} & \\multicolumn{2}{c}{2023--2025} & \\multicolumn{2}{c}{2022} & \\multicolumn{2}{c}{2023--2025}\\\\\n"
              "Model & Raw [UC] & Recal. & Raw [UC] & Recal. & Raw [UC] & Recal. & Raw [UC] & Recal.")
    return table("Sub-periods. Exceptions/origins of the raw forecast (Kupiec $p$ in brackets) and after adaptive "
                 "conformal recalibration. After the 180-day burn-in, the 2022 sub-period contains origins from 28 September "
                 "to 31 December 2022, which include the FTX collapse and the largest negative funding hour (9 November 2022).",
                 "tab:A5", header, "l" + "cc" * 4, body)


def short_side(summary_lines: list[str]) -> str:
    t2 = pd.read_csv(OUT / "test1_table2_both_sides.csv")
    f4, f5, fs = (OUT / "test1_table4_both_sides.csv", OUT / "test1_table5_both_sides.csv", OUT / "mcnemar_component_signs.csv")
    body = "\\multicolumn{7}{l}{\\emph{Realised drain and additional collateral (long rows as in Table~2 of the letter)}}\\\\\n"
    for d in ("long", "short"):
        x = t2[t2.direction == d].set_index(["horizon", "leverage"])
        body += f"p99 drain, \\% of bound ({d}) & " + " & ".join(f"{x.loc[(h, k), 'p99_share_of_bound_pct']:.1f}" for h in (72, 168) for k in (2, 5, 10)) + "\\\\\n"
        body += f"Windows needing collateral, \\% ({d}) & " + " & ".join(f"{x.loc[(h, k), 'pacr_pos_pct']:.2f}" for h in (72, 168) for k in (2, 5, 10)) + "\\\\\n"
    out = table("Contract bound and realised collateral needs, long and short positions, with leverage $k$ in columns. Every hour is an origin. The drain rows use all "
                "windows with an observed funding path (28,270 at 3 days, 27,982 at 7 days); the PACR rows also need an observed "
                "mark-price path (28,268 and 27,980 windows). The long-position rows use the same sample and denominator as "
                "Table~2 of the letter.",
                "tab:A6", " & \\multicolumn{3}{c}{3-day ($H=72$)} & \\multicolumn{3}{c}{7-day ($H=168$)}\\\\\n & $k=2$ & $k=5$ & $k=10$ & $k=2$ & $k=5$ & $k=10$",
                "lcccccc", body)
    if f4.exists() and f5.exists():
        t4, t5 = pd.read_csv(f4), pd.read_csv(f5)
        b = ""
        for _, r in t4.iterrows():
            b += (f"{HZ[r.horizon]}, {r.direction} & {r.usable} & {r.price_exceedances} & {r.net_exceedances} & "
                  f"{r.creates} & {r.reverses}\\\\\n")
            summary_lines.append(f"test1 T4 H{r.horizon} {r.direction}: creates {r.creates} reverses {r.reverses} of {r.net_exceedances} net exceedances (usable {r.usable})")
        out += table("Price-loss and net-loss exceedances of the price-only VaR threshold, long and short positions. "
                     "For shorts, price loss is the price return and net loss subtracts signed funding received.",
                     "tab:A7", "Horizon, side & Usable & Price exc. & Net exc. & Funding creates & Funding reverses",
                     "lccccc", b)
        b = ""
        for _, r in t5.iterrows():
            disc = "--" if pd.isna(r.get("discordant")) else f"{int(r.discordant)}"
            p = "--" if pd.isna(r.get("mcnemar_p")) else f"{r.mcnemar_p:.2f}"
            b += f"{HZ[r.horizon]}, {r.direction} & {POLICY_LABELS.get(r.policy, r.policy.replace('_', ' '))} & {int(r.shortfalls)}/{int(r.n)} & {disc} & {p}\\\\\n"
            summary_lines.append(f"test1 T5 H{r.horizon} {r.direction} {r.policy}: {r.shortfalls}/{r.n} disc {disc} p {p}")
        out += table("Reserve-policy shortfalls at $10\\times$ leverage, long and short positions. McNemar's exact "
                     "test pairs each funding-aware policy with the price-only reserve on the same windows.",
                     "tab:A8", "Horizon, side & Policy & Shortfalls & Discordant & McNemar $p$", "llccc", b)
    if fs.exists():
        s = pd.read_csv(fs)
        for _, r in s.iterrows():
            summary_lines.append(f"sign H{r.horizon} {r.direction} {r.policy}: min {r['min']:.3g}, negative {r.n_negative}")
    return out


def main():
    lines: list[str] = []
    tex = tests23(lines) + test8(lines) + test9(lines) + test5(lines) + short_side(lines)
    (OUT / "appendix_tables.tex").write_text(tex, encoding="utf8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
