"""Two-part (hurdle) benchmark for the zero-inflated funding-cost target.

The article's conclusion names a two-part specification as the natural next
step for a target with a point mass at zero (Cragg, 1971; Mullahy, 1986).
This is the simplest version of that idea, included as a benchmark rather
than as a contribution:

  Part 1  a logit for the probability that gross funding over the horizon is
          exactly zero, p0_t = P(C^g_{t,H} = 0 | Z_t);
  Part 2  HAR-QR fitted on the strictly positive outcomes only, which gives
          the conditional quantiles of the positive part.

The two parts imply the unconditional quantile. For q > 0,

    P(C^g <= q) = p0 + (1 - p0) F_+(q),

so the alpha-quantile of C^g solves F_+(q) = (alpha - p0)/(1 - p0). The
model therefore calls the positive-part quantile regression at the
*adjusted* level tau = (alpha - p0)/(1 - p0), which is above alpha and
rises with p0. When p0 >= alpha the alpha-quantile is exactly zero and the
model returns 0 without fitting part 2.

Everything the model sees is train_labeled (outcomes fully realised at the
origin) and the origin row, so it respects the same no-look-ahead discipline
as every other model in this package; see models/base.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .caviar import DEFAULT_FEATURES
from .har_quantile import har_quantile_var

MIN_OBS = 60
# Below this many positive training outcomes the positive-part quantile
# regression is not identified at a high tau; return NaN rather than a
# forecast the data cannot support (surfaced by availability_summary).
MIN_POSITIVE = 60


def _logit_p0(X: np.ndarray, y: np.ndarray, x0: np.ndarray,
              max_iter: int = 50, tol: float = 1e-8) -> float:
    """Newton-Raphson logit with a small ridge, returning P(y=1 | x0).

    The ridge (1e-6) only keeps the Hessian invertible when a predictor is
    near-collinear or the outcome is nearly separated; it is far too small to
    shrink the fit materially.
    """
    n, k = X.shape
    beta = np.zeros(k)
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -30, 30)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = np.clip(p * (1 - p), 1e-8, None)
        g = X.T @ (y - p) - 1e-6 * beta
        H = (X * w[:, None]).T @ X + 1e-6 * np.eye(k)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            return float("nan")
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            break
    eta0 = float(np.clip(x0 @ beta, -30, 30))
    return float(1.0 / (1.0 + np.exp(-eta0)))


def two_part_var(
    train_full: pd.DataFrame,
    train_labeled: pd.DataFrame,
    origin_row: pd.Series,
    *,
    target_col: str,
    alpha: float = 0.95,
    horizon_hours: int,
    feature_cols: list[str] | None = None,
    min_obs: int = MIN_OBS,
) -> float:
    feats = list(feature_cols or DEFAULT_FEATURES)

    lab = train_labeled.dropna(subset=feats + [target_col])
    if len(lab) < min_obs:
        return float("nan")
    if not np.isfinite(origin_row[feats].to_numpy(dtype=float)).all():
        return float("nan")

    # --- Part 1: probability of an exactly-zero horizon total --------------
    y0 = (lab[target_col].to_numpy() == 0.0).astype(float)
    X = np.column_stack([np.ones(len(lab)), lab[feats].to_numpy(dtype=float)])
    x0 = np.concatenate([[1.0], origin_row[feats].to_numpy(dtype=float)])

    if y0.sum() == 0:
        p0 = 0.0                      # no zero outcomes seen yet
    elif y0.mean() == 1.0:
        return 0.0                    # every outcome so far is zero
    else:
        # Standardise for conditioning; the intercept absorbs the shift.
        mu, sd = X[:, 1:].mean(axis=0), X[:, 1:].std(axis=0)
        sd = np.where(sd > 0, sd, 1.0)
        Xs = np.column_stack([np.ones(len(lab)), (X[:, 1:] - mu) / sd])
        x0s = np.concatenate([[1.0], (x0[1:] - mu) / sd])
        p0 = _logit_p0(Xs, y0, x0s)
        if not np.isfinite(p0):
            p0 = float(y0.mean())     # fall back to the unconditional rate

    # --- The point mass already covers the alpha-quantile ------------------
    if p0 >= alpha:
        return 0.0

    # --- Part 2: positive-part quantile at the adjusted level --------------
    tau = (alpha - p0) / (1.0 - p0)
    tau = float(np.clip(tau, 0.0, 1 - 1e-6))

    pos_idx = train_labeled.index[train_labeled[target_col] > 0]
    if len(pos_idx) < MIN_POSITIVE:
        return float("nan")

    return har_quantile_var(
        train_full,
        train_labeled.loc[pos_idx],
        origin_row,
        target_col=target_col,
        alpha=tau,
        horizon_hours=horizon_hours,
        min_obs=min_obs,
    )
