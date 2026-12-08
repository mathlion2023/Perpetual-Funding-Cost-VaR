"""Test 9 (Comments for FRL.docx, 2026-11-26): Engle-Manganelli (2004)
dynamic quantile (DQ) test for every model's raw and adaptively recalibrated
95% funding-cost VaR, on the svjtfix 2022-2025 backtests behind Table 3.

Hit_t = 1{realised > VaR_t} - (1 - alpha). Regress Hit_t on a constant, four
lagged hits and the VaR forecast; DQ = b'X'Xb / (alpha(1-alpha)) ~ chi2(6)
under correct conditional coverage. Lags are taken on the sequence of usable
origins (same convention as the Christoffersen test in the letter).

  py -m analysis.run_frl_dq_test_2026_11_26
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2

from .recalibration import aci_recalibrate
from .run_frl_robustness_2026_11_26 import HORIZONS, MODELS, load_bt

OUT = Path("analysis/output/frl_robustness_2026_11_26")
ALPHA = 0.95
LAGS = 4


def dq_test(df: pd.DataFrame, alpha: float = ALPHA, lags: int = LAGS) -> dict:
    d = df.dropna(subset=["var_forecast", "realized"])
    hit = (d["realized"] > d["var_forecast"]).astype(float).to_numpy() - (1 - alpha)
    v = d["var_forecast"].to_numpy()
    n = len(hit)
    y = hit[lags:]
    X = np.column_stack([np.ones(n - lags)] + [hit[lags - j:n - j] for j in range(1, lags + 1)] + [v[lags:]])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    stat = float(b @ X.T @ X @ b / (alpha * (1 - alpha)))
    return {"n": n, "dq": stat, "dq_p": float(chi2.sf(stat, X.shape[1]))}


def main():
    rows = []
    for h in HORIZONS:
        for m in MODELS:
            bt = load_bt(m, h)
            for label, df in (("raw", bt), ("adaptive", aci_recalibrate(bt, gamma=0.02))):
                rows.append({"horizon": h, "model": m, "version": label, **dq_test(df)})
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "test9_dq.csv", index=False)
    print(res.pivot_table(index="model", columns=["horizon", "version"], values="dq_p").round(4))
    print((res.assign(rej=res.dq_p < 0.05)).groupby(["horizon", "version"]).rej.sum())


if __name__ == "__main__":
    main()
