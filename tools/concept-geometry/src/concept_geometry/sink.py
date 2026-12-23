"""Attention-sink check for mean pooling (protocol M2-music, Instrument).

A *sink* is a content position whose residual norm is far above the unit's median content-position norm. The check
runs on a random sample of units before extraction: per layer, the share of units with any content position whose
norm exceeds `ratio` x the median. If that share exceeds `max_share` at any layer, the pre-declared remedy excludes the
offending *position class* from pooling. Classes are "pos0" (the first content position) or "tok:<id>" (a token id);
classes are excluded greedily by flagged-occurrence count until every layer passes (at most `max_classes`).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np


def position_classes(ids: list[int]) -> list[str]:
    return ["pos0" if j == 0 else f"tok:{t}" for j, t in enumerate(ids)]


def keep_mask(ids: list[int], excluded: set[str]) -> np.ndarray:
    """Content positions kept for pooling; position 0 is also matched by its token class."""
    m = np.ones(len(ids), dtype=bool)
    for j, t in enumerate(ids):
        if (j == 0 and "pos0" in excluded) or f"tok:{t}" in excluded:
            m[j] = False
    if not m.any():           # never pool nothing
        m[:] = True
    return m


@dataclass
class SinkReport:
    rate_before: list[float]               # per layer: share of units with a flagged position (no exclusions)
    rate_after: list[float]                # per layer, after the remedy
    excluded: list[str] = field(default_factory=list)
    class_counts: dict = field(default_factory=dict)
    passed: bool = True                    # after the remedy
    remedy_applied: bool = False


def _rates(norms, ids, excluded, ratio):
    """norms: list over units of (n_layers, n_pos) arrays of content-position norms."""
    nL = norms[0].shape[0]
    hit = np.zeros((len(norms), nL), dtype=bool)
    occ = Counter()
    for i, (N, t) in enumerate(zip(norms, ids)):
        m = keep_mask(t, excluded)
        if m.sum() < 2:
            continue
        sub = N[:, m]
        med = np.median(sub, axis=1, keepdims=True)
        flag = sub > ratio * med
        hit[i] = flag.any(1)
        cls = [c for c, k in zip(position_classes(t), m) if k]
        for j in np.nonzero(flag.any(0))[0]:
            occ[cls[j]] += 1
    return hit.mean(0), occ


def sink_check(norms, ids, ratio: float = 10.0, max_share: float = 0.10, max_classes: int = 5) -> SinkReport:
    excluded: set[str] = set()
    before, occ = _rates(norms, ids, excluded, ratio)
    rate, counts = before, dict(occ)
    while rate.max() > max_share and len(excluded) < max_classes and occ:
        cls = next(c for c, _ in occ.most_common() if c not in excluded)
        excluded.add(cls)
        rate, occ = _rates(norms, ids, excluded, ratio)
    return SinkReport(rate_before=[float(x) for x in before], rate_after=[float(x) for x in rate],
                      excluded=sorted(excluded), class_counts=counts, passed=bool(rate.max() <= max_share),
                      remedy_applied=bool(excluded))
