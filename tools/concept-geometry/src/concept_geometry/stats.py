"""Small, dependency-free statistics used throughout (numpy only)."""
from __future__ import annotations

import hashlib

import numpy as np


def rank(x) -> np.ndarray:
    """0-based ranks (ties broken by order; fine for continuous scores)."""
    return np.argsort(np.argsort(np.asarray(x))).astype(float)


def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 5 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def partial_spearman(a, b, covariates) -> float:
    """Spearman correlation of a and b after regressing the ranks of each covariate column out of both ranks."""
    ra, rb = rank(a), rank(b)
    C = np.asarray(covariates, float)
    if C.ndim == 1:
        C = C[:, None]
    X = np.column_stack([rank(c) for c in C.T] + [np.ones(len(ra))])
    ea = ra - X @ np.linalg.lstsq(X, ra, rcond=None)[0]
    eb = rb - X @ np.linalg.lstsq(X, rb, rcond=None)[0]
    if ea.std() == 0 or eb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ea, eb)[0, 1])


def auroc(pos, neg) -> float:
    """Probability a random positive scores above a random negative (Mann-Whitney U / n1 n2)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) < 3 or len(neg) < 3:
        return float("nan")
    x = np.concatenate([pos, neg])
    r = np.argsort(np.argsort(x)) + 1
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def stratified_auroc(score, y, strata, mask) -> float:
    """AUROC computed within each stratum and averaged, weighted by min(n_pos, n_neg)."""
    num = den = 0.0
    for s in np.unique(strata[mask]):
        m = mask & (strata == s)
        p, n = score[m & y], score[m & ~y]
        w = min(len(p), len(n))
        if w >= 3:
            num += auroc(p, n) * w
            den += w
    return num / den if den else float("nan")


def doc_half(doc_id: str) -> int:
    """Deterministic document-level split: every unit from one source document lands in the same half."""
    return int(hashlib.md5(doc_id.encode()).hexdigest(), 16) % 2


def upper(m: np.ndarray) -> np.ndarray:
    return m[np.triu_indices(len(m), 1)]
