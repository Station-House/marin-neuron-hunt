"""Prediction P3: do members sit on a meaningful map?

Member directions are taken against the FAMILY MEAN (mean(member) - mean(all members)), never against a control set,
so no shared reference can manufacture similarity. Edges get document-level bootstrap confidence intervals;
communities get bootstrap co-assignment; maps are compared (to each other or to an external reference graph) by RSA.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .directions import unit
from .stats import spearman, upper


def member_directions(X, label, members, mask=None) -> np.ndarray:
    label = np.asarray(label)
    mask = np.ones(len(label), bool) if mask is None else mask
    fam = np.isin(label, members) & mask
    g = X[fam].mean(0)
    return unit(np.stack([X[mask & (label == k)].mean(0) - g for k in members]))


def member_cosines(X, label, members, mask=None) -> np.ndarray:
    D = member_directions(X, label, members, mask)
    return D @ D.T


def average_linkage(sim: np.ndarray, k: int) -> list[set[int]]:
    """Agglomerative clustering on a similarity matrix (average linkage) down to k clusters."""
    clusters = [{i} for i in range(len(sim))]
    while len(clusters) > k:
        best, bi, bj = -np.inf, 0, 1
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                s = np.mean([sim[a, b] for a in clusters[i] for b in clusters[j]])
                if s > best:
                    best, bi, bj = s, i, j
        clusters[bi] |= clusters[bj]
        del clusters[bj]
    return clusters


def rsa(sim_a: np.ndarray, sim_b: np.ndarray) -> float:
    """Spearman correlation of the upper triangles of two member-by-member similarity matrices."""
    return spearman(upper(sim_a), upper(sim_b))


@dataclass
class MapResult:
    cos: np.ndarray                 # (m, m) member cosines, all data
    split_half: float               # RSA between half-0 and half-1 maps
    ci_low: np.ndarray              # (m, m) 2.5th percentile of bootstrap cosines
    ci_high: np.ndarray             # (m, m) 97.5th percentile
    coassign: np.ndarray            # (m, m) fraction of bootstraps two members share a cluster
    communities: list[set[int]]     # average-linkage clusters on the full-data map
    n_boot: int
    boots: np.ndarray | None = None  # (n_boot, m, m) bootstrap cosine matrices

    def rsa_ref(self, members, ref_sim, ref_members) -> dict:
        """RSA with a reference similarity matrix on the members both share, with a document-bootstrap 95% CI."""
        shared = [x for x in members if x in ref_members]
        i = [members.index(x) for x in shared]
        j = [list(ref_members).index(x) for x in shared]
        R = np.asarray(ref_sim, float)[np.ix_(j, j)]
        point = rsa(self.cos[np.ix_(i, i)], R)
        bs = [rsa(b[np.ix_(i, i)], R) for b in self.boots] if self.boots is not None else []
        return {"rsa": point, "ci_low": float(np.percentile(bs, 2.5)) if bs else None,
                "ci_high": float(np.percentile(bs, 97.5)) if bs else None, "n_members": len(shared)}

    def significant_edges(self, members) -> list[tuple[str, str, float]]:
        m = len(members)
        return sorted([(members[i], members[j], float(self.cos[i, j])) for i in range(m) for j in range(i + 1, m)
                       if self.ci_low[i, j] > 0], key=lambda t: -t[2])


def bootstrap_map(X, label, members, doc, half, rng: np.random.Generator, n_boot: int = 300, k: int = 4) -> MapResult:
    label, doc = np.asarray(label), np.asarray(doc)
    m = len(members)
    cos = member_cosines(X, label, members)
    split = rsa(member_cosines(X, label, members, half == 0), member_cosines(X, label, members, half == 1))
    fam = np.isin(label, members)
    docs = np.unique(doc[fam])
    rows_by_doc = {d: np.where(fam & (doc == d))[0] for d in docs}
    boots, co = [], np.zeros((m, m))
    for _ in range(n_boot):
        idx = np.concatenate([rows_by_doc[d] for d in rng.choice(docs, len(docs), replace=True)])
        lb = label[idx]
        if min((lb == c).sum() for c in members) < 3:
            continue
        cb = member_cosines(X[idx], lb, members)
        boots.append(cb)
        for c in average_linkage(cb, k):
            for a in c:
                for b in c:
                    co[a, b] += 1
    boots = np.stack(boots)
    return MapResult(cos, split, np.percentile(boots, 2.5, axis=0), np.percentile(boots, 97.5, axis=0),
                     co / len(boots), average_linkage(cos, k), len(boots), boots)
