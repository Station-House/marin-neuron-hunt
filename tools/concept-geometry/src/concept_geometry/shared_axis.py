"""Prediction P2: is there a family axis shared across members?

Leave-one-member-out (LOMO): fit `family members (minus k) - broad background` on the fitting half, score held-out
member k against each background class on the evaluation half. Background classes are scored SEPARATELY so a
direction that merely means "unlike one particular control set" is caught (it scores off-domain text high).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .stats import auroc


@dataclass
class LomoResult:
    per_member: dict[str, dict[str, float]]   # member -> {background_class: AUROC}
    mean: dict[str, float]                    # background_class -> mean AUROC over members
    offdomain_shift: dict[str, float]         # background_class -> mean z of that class vs the first background class


def lomo(X, label, members, background, half, fit_half: int = 0) -> LomoResult:
    """X (N, d); label (N,) str; members: family member labels; background: list of background labels (first one is
    the in-domain control used as the z reference); half (N,) 0/1."""
    label = np.asarray(label)
    A, B = half == fit_half, half != fit_half
    is_bg = np.isin(label, background)
    is_fam = np.isin(label, members)
    per, shift = {}, {b: [] for b in background}
    for k in members:
        other = is_fam & (label != k)
        d = X[A & other].mean(0) - X[A & is_bg].mean(0)
        s = X @ d
        held = B & (label == k)
        per[k] = {b: auroc(s[held], s[B & (label == b)]) for b in background}
        ref = s[B & (label == background[0])]
        for b in background:
            shift[b].append((s[B & (label == b)].mean() - ref.mean()) / (ref.std() + 1e-12))
    mean = {b: float(np.nanmean([per[k][b] for k in members])) for b in background}
    return LomoResult(per, mean, {b: float(np.mean(v)) for b, v in shift.items()})


def lomo_ceiling(X, label, members, background, half, rng: np.random.Generator, n: int = 5) -> dict[str, float]:
    """Same pipeline with member labels shuffled within the family: the held-out 'member' is then a random slice of
    the family, so this is the in-distribution ceiling for LOMO, not a null."""
    label = np.asarray(label).copy()
    fam = np.where(np.isin(label, members))[0]
    out = []
    for _ in range(n):
        lab = label.copy()
        lab[fam] = rng.permutation(label[fam])
        out.append(lomo(X, lab, members, background, half).mean)
    return {b: float(np.mean([o[b] for o in out])) for b in background}
