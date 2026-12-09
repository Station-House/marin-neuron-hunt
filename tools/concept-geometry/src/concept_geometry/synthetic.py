"""Synthetic concept families with KNOWN geometry, used to test that the analysis recovers what is there, finds
nothing when nothing is there, and to demonstrate the shared-control failure mode."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .directions import unit


@dataclass
class SyntheticFamily:
    X: np.ndarray            # (N, d) activations
    label: np.ndarray        # (N,) member / "control" / "offdomain"
    doc: np.ndarray          # (N,) document ids (3 units per document)
    half: np.ndarray         # (N,) document-level split
    intensity: np.ndarray    # (N,) latent intensity in [1, 5] (NaN for off-domain)
    rating: np.ndarray       # (N,) noisy rating of intensity
    nuisance: np.ndarray     # (N,) a covariate (think: lexical density) that also moves activations
    members: list[str]
    communities: list[list[int]]   # ground-truth member communities
    axis: np.ndarray         # ground-truth family axis u
    member_vectors: np.ndarray  # (m, d) ground-truth member offsets


def make_family(n_members: int = 12, n_communities: int = 4, per_member: int = 90, n_control: int = 240,
                n_offdomain: int = 100, d: int = 256, axis_gain: float = 1.0, member_scale: float = 1.2,
                community_share: float = 0.6, nuisance_gain: float = 1.5, control_nuisance_shift: float = 0.0,
                rater_noise: float = 0.6, family_offset: float = 2.0, seed: int = 0) -> SyntheticFamily:
    """x = noise + axis_gain * intensity * u + member vector + nuisance * v.
    Members in the same community share part of their vector (community_share), giving a known map.
    control_nuisance_shift > 0 makes the control set differ from the family on the nuisance only: the setup that
    fooled the pilot's first analysis."""
    rng = np.random.default_rng(seed)
    u = unit(rng.standard_normal(d))
    v = unit(rng.standard_normal(d))
    comm_vecs = rng.standard_normal((n_communities, d))
    comm_of = [i % n_communities for i in range(n_members)]
    mem_vecs = np.stack([community_share * comm_vecs[comm_of[i]] + (1 - community_share) * rng.standard_normal(d)
                         for i in range(n_members)])
    mem_vecs = member_scale * unit(mem_vecs)
    off_vec = 1.5 * unit(rng.standard_normal(d))
    members = [f"m{i:02d}" for i in range(n_members)]
    rows = []
    for i, m in enumerate(members):
        rows += [(m, mem_vecs[i], True, 0.0)] * per_member
    rows += [("control", np.zeros(d), True, control_nuisance_shift)] * n_control
    rows += [("offdomain", off_vec, False, 0.0)] * n_offdomain
    N = len(rows)
    X = rng.standard_normal((N, d))
    label, inten, nuis = [], np.full(N, np.nan), np.zeros(N)
    for j, (lab, vec, in_domain, shift) in enumerate(rows):
        label.append(lab)
        nuis[j] = rng.standard_normal() + shift
        X[j] += vec + nuisance_gain * nuis[j] * v
        if in_domain:
            inten[j] = rng.uniform(1, 5)
            X[j] += axis_gain * (inten[j] - 3) * u
    label = np.array(label)
    if axis_gain > 0:   # the family as a whole sits higher on the axis than the in-domain control
        X[np.isin(label, members)] += axis_gain * family_offset * u
    doc = np.array([f"{lab}-{j // 3}" for j, lab in enumerate(label)])
    from .stats import doc_half
    half = np.array([doc_half(x) for x in doc])
    rating = np.round(np.clip(inten + rng.normal(0, rater_noise, N), 1, 5))
    comms = [[i for i in range(n_members) if comm_of[i] == c] for c in range(n_communities)]
    return SyntheticFamily(X, label, doc, half, inten, rating, nuis, members, comms, u, mem_vecs)
