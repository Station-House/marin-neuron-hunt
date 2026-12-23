"""Prediction P4 (architecture): are member-selective units concept units or word detectors?

Inputs are per-document, per-token activations of one unit (a neuron, or a 0/1 routed-expert indicator) plus token
ids. Three checks:
  * held-out token-identity R^2: per-token-id means fit on the fitting documents, R^2 on the evaluation documents
    (1.0 = the unit is a pure function of the current token);
  * de-lexicalized AUROC: member-vs-other-members AUROC after subtracting each token's fitted mean (concept units
    keep it, word units fall toward 0.5);
  * the best single-word baseline, chosen on the fitting half and scored on the evaluation half.
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict

import numpy as np

from .stats import auroc


def token_means(acts: list[np.ndarray], ids: list[np.ndarray], docs) -> tuple[dict[int, float], float]:
    s, c = defaultdict(float), defaultdict(int)
    for i in docs:
        for t, a in zip(ids[i], acts[i]):
            s[int(t)] += float(a)
            c[int(t)] += 1
    total = sum(c.values())
    return {t: s[t] / c[t] for t in s}, (sum(s.values()) / total if total else 0.0)


def token_identity_r2(acts, ids, fit_docs, eval_docs) -> float:
    tm, g = token_means(acts, ids, fit_docs)
    y = np.concatenate([acts[i] for i in eval_docs]).astype(float)
    p = np.array([tm.get(int(t), g) for i in eval_docs for t in ids[i]])
    return float(1 - ((y - p) ** 2).sum() / (((y - y.mean()) ** 2).sum() + 1e-12))


def unit_auroc(acts, ids, pos_docs, neg_docs, fit_docs, agg: str = "max") -> tuple[float, float]:
    """(raw AUROC, de-lexicalized AUROC) of documents' aggregated activation, positives vs negatives."""
    f = (lambda a: float(a.max())) if agg == "max" else (lambda a: float(a.mean()))
    tm, g = token_means(acts, ids, fit_docs)
    raw = {i: f(acts[i]) for i in list(pos_docs) + list(neg_docs)}
    dl = {i: f(acts[i] - np.array([tm.get(int(t), g) for t in ids[i]])) for i in list(pos_docs) + list(neg_docs)}
    return (auroc([raw[i] for i in pos_docs], [raw[i] for i in neg_docs]),
            auroc([dl[i] for i in pos_docs], [dl[i] for i in neg_docs]))


def best_single_word(texts: list[str], pos_fit, neg_fit, pos_eval, neg_eval, min_count: int = 5) -> tuple[str, float]:
    """The single word whose count best separates positives from negatives on the fitting docs, scored on eval docs."""
    counts = [Counter(re.findall(r"[a-z']+", t.lower())) for t in texts]
    vocab = [w for w, c in Counter(w for c in counts for w in c).items() if c >= min_count]
    best = max(vocab, key=lambda w: auroc([counts[i][w] for i in pos_fit], [counts[i][w] for i in neg_fit]))
    return best, auroc([counts[i][best] for i in pos_eval], [counts[i][best] for i in neg_eval])
