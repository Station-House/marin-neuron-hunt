"""Prediction P1: does position on the family axis behave like a magnitude (intensity) WITHIN each member?

The family axis for member k is fit without member k and without any intensity labels (so this is a zero-shot test).
Also reported: a supervised intensity direction (ridge on within-member-centered activations of the other members,
tested on member k), its cosine with the family axis, and a random-direction reference.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .stats import partial_spearman, spearman


@dataclass
class MagnitudeResult:
    axis_rho: dict[str, float]               # member -> Spearman(projection on LOMO family axis, intensity)
    axis_rho_partial: dict[str, float]       # same, partialling out covariates
    intensity_dir_rho: dict[str, float]      # member -> Spearman(projection on LOMO supervised intensity dir, intensity)
    cos_axis_vs_intensity_dir: float
    random_abs_rho_p95: float
    background_rho: dict[str, float] = field(default_factory=dict)   # within each background class, full family axis

    @property
    def mean_axis_rho(self) -> float:
        return float(np.nanmean(list(self.axis_rho.values())))

    @property
    def mean_intensity_dir_rho(self) -> float:
        return float(np.nanmean(list(self.intensity_dir_rho.values())))


def _ridge_within(X, y, groups, lam_scale: float = 10.0) -> np.ndarray:
    Xc, yc = X.copy(), y.copy()
    for g in np.unique(groups):
        m = groups == g
        Xc[m] -= Xc[m].mean(0)
        yc[m] -= yc[m].mean()
    lam = lam_scale * np.trace(Xc.T @ Xc) / Xc.shape[1]
    return np.linalg.solve(Xc.T @ Xc + lam * np.eye(Xc.shape[1]), Xc.T @ yc)


def magnitude_test(X, label, members, background, half, intensity, covariates=None,
                   rng: np.random.Generator | None = None, n_random: int = 50, fit_half: int = 0) -> MagnitudeResult:
    """intensity: (N,) ratings (NaN = unrated). covariates: (N, c) nuisance to partial out (e.g. length, explicitness)."""
    rng = rng or np.random.default_rng(0)
    label = np.asarray(label)
    y = np.asarray(intensity, float)
    A = half == fit_half
    is_bg, is_fam = np.isin(label, background), np.isin(label, members)
    rated = ~np.isnan(y)
    axis_rho, axis_part, int_rho, ws = {}, {}, {}, []
    for k in members:
        other = is_fam & (label != k)
        d = X[A & other].mean(0) - X[A & is_bg].mean(0)
        m = (label == k) & rated
        p = X[m] @ d
        axis_rho[k] = spearman(p, y[m])
        axis_part[k] = partial_spearman(p, y[m], covariates[m]) if covariates is not None else axis_rho[k]
        tr = other & rated
        w = _ridge_within(X[tr], y[tr], label[tr])
        ws.append(w)
        int_rho[k] = spearman(X[m] @ w, y[m])
    d_all = X[A & is_fam].mean(0) - X[A & is_bg].mean(0)
    w_all = np.mean(ws, 0)
    cos = float(d_all @ w_all / (np.linalg.norm(d_all) * np.linalg.norm(w_all) + 1e-12))
    null = []
    for _ in range(n_random):
        r = rng.standard_normal(X.shape[1])
        null.append(abs(np.nanmean([spearman(X[(label == k) & rated] @ r, y[(label == k) & rated]) for k in members])))
    bg_rho = {b: spearman(X[(label == b) & rated] @ d_all, y[(label == b) & rated]) for b in background
              if ((label == b) & rated).sum() >= 5}
    return MagnitudeResult(axis_rho, axis_part, int_rho, cos, float(np.percentile(null, 95)), bg_rho)


def rater_agreement(r1, r2, label, members) -> dict[str, float]:
    """Overall and mean within-member Spearman between two raters: the ceiling for any representation."""
    r1, r2, label = np.asarray(r1, float), np.asarray(r2, float), np.asarray(label)
    both = ~np.isnan(r1) & ~np.isnan(r2) & np.isin(label, members)
    return {"overall": spearman(r1[both], r2[both]),
            "within_member": float(np.nanmean([spearman(r1[both & (label == k)], r2[both & (label == k)]) for k in members]))}


@dataclass
class MemberMagnitudeResult:
    """P1b: does a member's OWN direction (member mean - in-domain control, no intensity labels) rank that member's
    intensity better than the shared LOMO family axis? Prediction: yes on mixed-emotion (natural) text, where the shared
    axis also picks up the intensity of other members present; no difference on single-member text."""
    member_rho: dict[str, float]      # member -> Spearman(projection on own direction d_k, intensity)
    axis_rho: dict[str, float]        # member -> Spearman(projection on LOMO family axis, intensity), same units
    delta: float                      # mean(member_rho) - mean(axis_rho)
    delta_ci: tuple[float, float]     # document-bootstrap 95% CI of delta
    random_abs_rho_p95: float
    boot_deltas: np.ndarray = field(repr=False, default_factory=lambda: np.zeros(0))

    @property
    def mean_member_rho(self) -> float:
        return float(np.nanmean(list(self.member_rho.values())))

    @property
    def mean_axis_rho(self) -> float:
        return float(np.nanmean(list(self.axis_rho.values())))

    @property
    def n_member_beats_axis(self) -> int:
        return int(sum(self.member_rho[k] > self.axis_rho[k] for k in self.member_rho))


def member_magnitude_test(X, label, members, control, half, intensity, doc, rng: np.random.Generator | None = None,
                          n_boot: int = 1000, n_random: int = 30, fit_half: int = 0,
                          eval_half: int | None = None) -> MemberMagnitudeResult:
    """Directions are fit on `fit_half` without intensity labels; Spearman is computed on `eval_half`'s rated units
    (default: the other half; eval_half == fit_half is for layer selection only). control: the in-domain control class
    (e.g. "neutral"). The CI resamples documents of the evaluation half (n_boot=0 skips it; n_random=0 skips the null)."""
    rng = rng or np.random.default_rng(0)
    label, doc = np.asarray(label), np.asarray(doc)
    y = np.asarray(intensity, float)
    A = half == fit_half
    is_fam = np.isin(label, members)
    ctl = X[A & (label == control)].mean(0)
    ev = ((half != fit_half) if eval_half is None else (half == eval_half)) & ~np.isnan(y)
    pk, pu, idx = {}, {}, {}
    for k in members:
        d_u = X[A & is_fam & (label != k)].mean(0) - ctl
        d_k = X[A & (label == k)].mean(0) - ctl
        m = np.where(ev & (label == k))[0]
        idx[k], pk[k], pu[k] = m, X[m] @ d_k, X[m] @ d_u
    member_rho = {k: spearman(pk[k], y[idx[k]]) for k in members}
    axis_rho = {k: spearman(pu[k], y[idx[k]]) for k in members}
    delta = float(np.nanmean(list(member_rho.values())) - np.nanmean(list(axis_rho.values())))
    # document bootstrap over the evaluation half
    pos = {k: {i: j for j, i in enumerate(idx[k])} for k in members}
    docs = np.unique(doc[ev & is_fam])
    rows = {d: np.where(ev & is_fam & (doc == d))[0] for d in docs}
    boots = []
    for _ in range(n_boot):
        take = np.concatenate([rows[d] for d in rng.choice(docs, len(docs), replace=True)])
        rk, ru = [], []
        for k in members:
            j = [pos[k][i] for i in take if label[i] == k]
            if len(j) < 5:
                continue
            j = np.array(j)
            rk.append(spearman(pk[k][j], y[idx[k]][j]))
            ru.append(spearman(pu[k][j], y[idx[k]][j]))
        boots.append(np.nanmean(rk) - np.nanmean(ru))
    boots = np.array(boots) if boots else np.array([np.nan])
    null = []
    for _ in range(n_random):
        r = rng.standard_normal(X.shape[1])
        null.append(abs(np.nanmean([spearman(X[idx[k]] @ r, y[idx[k]]) for k in members])))
    return MemberMagnitudeResult(member_rho, axis_rho, delta,
                                 (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))),
                                 float(np.percentile(null, 95)) if null else float("nan"), boots)


def mixing_check(proj, intensity, label, other_member, rng: np.random.Generator | None = None,
                 n_perm: int = 10000) -> dict:
    """P1b-4: is the shared-axis projection higher for units that also carry a DIFFERENT member, after partialling out
    the target's rated intensity? Within each member, projection is regressed on intensity; residuals are z-scored
    within member. Statistic: mean residual (other_member) - mean residual (rest). One-sided permutation p-value,
    permuting other_member within member."""
    rng = rng or np.random.default_rng(0)
    proj, y, label, other = np.asarray(proj, float), np.asarray(intensity, float), np.asarray(label), np.asarray(other_member, bool)
    ok = ~np.isnan(proj) & ~np.isnan(y)
    res = np.full(len(proj), np.nan)
    for k in np.unique(label[ok]):
        m = ok & (label == k)
        if m.sum() < 10 or other[m].all() or not other[m].any():
            continue
        A = np.column_stack([np.ones(m.sum()), y[m]])
        r = proj[m] - A @ np.linalg.lstsq(A, proj[m], rcond=None)[0]
        res[m] = (r - r.mean()) / (r.std() + 1e-12)
    use = ~np.isnan(res)
    r, o, lab = res[use], other[use], label[use]
    stat = r[o].mean() - r[~o].mean()
    groups = [np.where(lab == k)[0] for k in np.unique(lab)]
    count = 0
    for _ in range(n_perm):
        op = o.copy()
        for g in groups:
            op[g] = rng.permutation(o[g])
        count += (r[op].mean() - r[~op].mean()) >= stat
    return {"stat": float(stat), "p_one_sided": (count + 1) / (n_perm + 1), "n_other": int(o.sum()), "n_rest": int((~o).sum())}


def _member_proj(X, label, members, control, A, ev):
    """Projection of each member's evaluation units on its own direction d_k (fit on A, no intensity labels)."""
    ctl = X[A & (label == control)].mean(0)
    out = {}
    for k in members:
        m = np.where(ev & (label == k))[0]
        out[k] = X[m] @ (X[A & (label == k)].mean(0) - ctl)
    return out


def paired_member_margin(X, X_base, label, members, control, half, intensity, doc,
                         rng: np.random.Generator | None = None, n_boot: int = 1000, fit_half: int = 0) -> dict:
    """P1b-1 margin (protocol M2-music): mean member-direction rho on features X minus the same on baseline features
    X_base (layer 0 or bag-of-words), same units. Paired document bootstrap: each draw resamples evaluation-half
    documents (artists) once and recomputes both rhos on the same resample. Returns point, 95% CI and the draws."""
    rng = rng or np.random.default_rng(0)
    label, doc = np.asarray(label), np.asarray(doc)
    y = np.asarray(intensity, float)
    A = half == fit_half
    ev = (half != fit_half) & ~np.isnan(y)
    idx = {k: np.where(ev & (label == k))[0] for k in members}
    pm = _member_proj(X, label, members, control, A, ev)
    pb = _member_proj(X_base, label, members, control, A, ev)

    def mean_rho(sel):
        rm, rb = [], []
        for k in members:
            j = sel[k]
            if len(j) < 5:
                continue
            rm.append(spearman(pm[k][j], y[idx[k]][j]))
            rb.append(spearman(pb[k][j], y[idx[k]][j]))
        return float(np.nanmean(rm)), float(np.nanmean(rb))

    full = {k: np.arange(len(idx[k])) for k in members}
    m0, b0 = mean_rho(full)
    pos = {k: {i: j for j, i in enumerate(idx[k])} for k in members}
    is_fam = np.isin(label, members)
    docs = np.unique(doc[ev & is_fam])
    rows = {d: np.where(ev & is_fam & (doc == d))[0] for d in docs}
    boots = []
    for _ in range(n_boot):
        take = np.concatenate([rows[d] for d in rng.choice(docs, len(docs), replace=True)])
        sel = {k: np.array([pos[k][i] for i in take if label[i] == k], dtype=int) for k in members}
        m, b = mean_rho(sel)
        boots.append(m - b)
    boots = np.array(boots) if boots else np.array([np.nan])
    return {"member_rho": m0, "base_rho": b0, "margin": m0 - b0,
            "ci": (float(np.nanpercentile(boots, 2.5)), float(np.nanpercentile(boots, 97.5))), "boots": boots}


def margin_passes(point: float, ci_low: float, threshold: float) -> bool:
    """Protocol M2 pass rule, exact comparisons: point estimate >= threshold and CI lower bound > 0."""
    return bool(point >= threshold and ci_low > 0)
