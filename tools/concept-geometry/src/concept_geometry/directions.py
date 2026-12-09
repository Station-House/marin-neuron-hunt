"""Directions in activation space and nuisance removal."""
from __future__ import annotations

import numpy as np


def unit(v: np.ndarray) -> np.ndarray:
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def mass_mean_direction(X: np.ndarray, y: np.ndarray, mask: np.ndarray, strata: np.ndarray | None = None) -> np.ndarray:
    """mean(X[y]) - mean(X[~y]) over `mask`. With strata, the difference is taken within each stratum and averaged
    (weighted by min(n_pos, n_neg)), so a nuisance the strata encode cannot drive the direction."""
    if strata is None:
        return X[mask & y].mean(0) - X[mask & ~y].mean(0)
    d, W = np.zeros(X.shape[1]), 0.0
    for s in np.unique(strata[mask]):
        p, n = mask & (strata == s) & y, mask & (strata == s) & ~y
        w = min(int(p.sum()), int(n.sum()))
        if w >= 3:
            d += w * (X[p].mean(0) - X[n].mean(0))
            W += w
    return d / W if W else X[mask & y].mean(0) - X[mask & ~y].mean(0)


def residualize(X: np.ndarray, covariates: np.ndarray, fit_mask: np.ndarray, lam: float = 1e-3) -> np.ndarray:
    """Remove the part of X linearly predictable from nuisance covariates (ridge fit on `fit_mask` rows only, applied
    to all rows). Use the fitting half only, so held-out evaluation stays held out."""
    C = np.asarray(covariates, float)
    if C.ndim == 1:
        C = C[:, None]
    Cc = np.column_stack([C, np.ones(len(C))])
    A = Cc[fit_mask]
    beta = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ X[fit_mask])
    return X - Cc @ beta


def uncentered_pc1_share(directions: np.ndarray) -> float:
    """Share of squared singular mass on the first component of a stack of unit directions (uncentered). Reported only
    as a diagnostic: it is inflated whenever the directions share a reference set (see METHOD.md, 'shared control')."""
    s = np.linalg.svd(unit(directions), compute_uv=False)
    return float(s[0] ** 2 / (s ** 2).sum())
