"""The analysis must (1) recover geometry that is there, (2) not invent geometry that is not, and (3) catch the
shared-control failure mode that inflated the pilot's first analysis."""
import numpy as np

from concept_geometry.directions import mass_mean_direction, residualize, uncentered_pc1_share, unit
from concept_geometry.family_map import bootstrap_map, rsa
from concept_geometry.magnitude import magnitude_test, rater_agreement
from concept_geometry.shared_axis import lomo
from concept_geometry.stats import auroc

BG = ["control", "offdomain"]


def _truth_sim(fam):
    V = unit(fam.member_vectors - fam.member_vectors.mean(0))
    return V @ V.T


def _same_partition(found, truth):
    return sorted(sorted(c) for c in found) == sorted(sorted(c) for c in truth)


def test_recovers_axis_magnitude_and_map():
    from concept_geometry.synthetic import make_family
    f = make_family(seed=1)
    rng = np.random.default_rng(0)
    r = lomo(f.X, f.label, f.members, BG, f.half)
    assert r.mean["control"] > 0.75 and r.mean["offdomain"] > 0.75
    mag = magnitude_test(f.X, f.label, f.members, BG, f.half, f.rating, covariates=f.nuisance[:, None], rng=rng)
    assert mag.mean_axis_rho > 0.5
    assert all(v > 0 for v in mag.axis_rho.values())
    assert mag.mean_axis_rho > 2 * mag.random_abs_rho_p95
    mp = bootstrap_map(f.X, f.label, f.members, f.doc, f.half, rng, n_boot=60, k=4)
    assert rsa(mp.cos, _truth_sim(f)) > 0.6
    assert _same_partition(mp.communities, f.communities)
    assert mp.split_half > 0.3   # each half-map uses ~45 units per member in 256-d noise


def test_map_without_magnitude():
    """No family axis built in: the map must still be found and the magnitude test must stay near zero."""
    from concept_geometry.synthetic import make_family
    f = make_family(seed=2, axis_gain=0.0)
    rng = np.random.default_rng(0)
    mag = magnitude_test(f.X, f.label, f.members, BG, f.half, f.rating, rng=rng)
    assert abs(mag.mean_axis_rho) < 0.15
    mp = bootstrap_map(f.X, f.label, f.members, f.doc, f.half, rng, n_boot=60, k=4)
    assert rsa(mp.cos, _truth_sim(f)) > 0.6
    assert _same_partition(mp.communities, f.communities)


def test_shared_control_failure_mode_is_caught():
    """No shared axis and unrelated members, but the control differs from the family on a nuisance only.
    The naive method (every member vs ONE control) reports a strong 'shared axis'; the robust method does not."""
    from concept_geometry.synthetic import make_family
    f = make_family(seed=3, axis_gain=0.0, community_share=0.0, control_nuisance_shift=2.0)
    # naive: per-member direction against the single control set, uncentered PC1, and off-domain on the 'scalar'
    naive = np.stack([mass_mean_direction(f.X, f.label == m, (f.label == m) | (f.label == "control")) for m in f.members])
    pc1 = uncentered_pc1_share(naive)
    assert pc1 > 0.4                                     # looks like a strong shared axis...
    scalar = unit(naive).mean(0)
    s = f.X @ scalar
    off_vs_control = auroc(s[f.label == "offdomain"], s[f.label == "control"])
    assert off_vs_control > 0.8                          # ...that also 'detects' off-domain text: the tell
    # robust: nuisance regressed out (fit half only), broad background, scored per background class
    Xr = residualize(f.X, f.nuisance[:, None], f.half == 0)
    r = lomo(Xr, f.label, f.members, BG, f.half)
    assert r.mean["control"] < 0.65


def test_rater_agreement_is_reported():
    from concept_geometry.synthetic import make_family
    f = make_family(seed=4)
    rng = np.random.default_rng(1)
    second = np.round(np.clip(f.intensity + rng.normal(0, 0.6, len(f.intensity)), 1, 5))
    ag = rater_agreement(f.rating, second, f.label, f.members)
    assert 0.6 < ag["overall"] < 1.0


def _mixed_family(mix: bool, seed: int = 0, n_members: int = 8, per_member: int = 160, d: int = 64):
    """h = sum_j s_j (u + f_j) + noise. Each unit has a target member with intensity s_k; with mix=True it also carries
    a random OTHER member at random intensity (as natural comments do)."""
    rng = np.random.default_rng(seed)
    u = rng.standard_normal(d)
    F = rng.standard_normal((n_members, d))
    members = [f"m{i}" for i in range(n_members)]
    X, label, y, doc = [], [], [], []
    for k in range(n_members):
        for t in range(per_member):
            s = rng.uniform(0.5, 3.0)
            h = s * (u + F[k])
            if mix:
                o = rng.choice([j for j in range(n_members) if j != k])
                h = h + rng.uniform(0.0, 3.0) * (u + F[o])
            X.append(h + 1.5 * rng.standard_normal(d)); label.append(members[k]); y.append(s); doc.append(f"d{k}_{t}")
    for t in range(300):
        X.append(1.5 * rng.standard_normal(d)); label.append("control"); y.append(np.nan); doc.append(f"c{t}")
    doc = np.array(doc)
    half = np.array([int(x.rsplit("_", 1)[-1] if "_" in x else x[1:]) % 2 for x in doc])   # one unit per doc
    return np.array(X), np.array(label), members, half, np.array(y), doc


def test_member_magnitude_beats_shared_axis_only_when_members_mix():
    from concept_geometry.magnitude import member_magnitude_test
    rng = np.random.default_rng(0)
    X, lab, mem, half, y, doc = _mixed_family(mix=True)
    r = member_magnitude_test(X, lab, mem, "control", half, y, doc, rng=rng, n_boot=200)
    assert r.delta > 0.1 and r.delta_ci[0] > 0 and r.mean_member_rho > r.random_abs_rho_p95
    X, lab, mem, half, y, doc = _mixed_family(mix=False)
    r0 = member_magnitude_test(X, lab, mem, "control", half, y, doc, rng=rng, n_boot=200)
    assert abs(r0.delta) < 0.05 and r0.mean_axis_rho > 0.5


def test_mixing_check_detects_off_target_load():
    from concept_geometry.magnitude import mixing_check
    rng = np.random.default_rng(1)
    n = 600
    label = np.array([f"m{i % 6}" for i in range(n)])
    y = rng.uniform(0, 3, n)
    other = rng.random(n) < 0.4
    proj = y + 1.0 * other * rng.uniform(0.5, 2.0, n) + 0.5 * rng.standard_normal(n)
    assert mixing_check(proj, y, label, other, rng=rng, n_perm=2000)["p_one_sided"] < 0.01
    proj0 = y + 0.5 * rng.standard_normal(n)
    assert mixing_check(proj0, y, label, other, rng=rng, n_perm=2000)["p_one_sided"] > 0.05


def test_paired_member_margin_and_pass_rule():
    from concept_geometry.magnitude import margin_passes, paired_member_margin
    X, lab, mem, half, y, doc = _mixed_family(mix=False)
    rng = np.random.default_rng(1)
    # baseline features: member identity (a fixed offset per member) but no intensity information
    offs = {m: rng.standard_normal(X.shape[1]) * 2 for m in mem}
    Xb = np.array([offs.get(l, np.zeros(X.shape[1])) for l in lab]) + 1.5 * rng.standard_normal(X.shape)
    r = paired_member_margin(X, Xb, lab, mem, "control", half, y, doc, rng=rng, n_boot=200)
    assert r["margin"] > 0.3 and r["ci"][0] > 0 and margin_passes(r["margin"], r["ci"][0], 0.10)
    same = paired_member_margin(X, X, lab, mem, "control", half, y, doc, rng=rng, n_boot=50)
    assert same["margin"] == 0 and same["ci"] == (0.0, 0.0) and not margin_passes(same["margin"], same["ci"][0], 0.10)
    assert margin_passes(0.10, 0.001, 0.10) and not margin_passes(0.0999, 0.5, 0.10) and not margin_passes(0.5, 0.0, 0.10)


def test_sink_check_finds_and_removes_position_classes():
    from concept_geometry.sink import keep_mask, sink_check
    rng = np.random.default_rng(0)
    nL, units = 6, []
    ids = []
    for i in range(200):
        n = int(rng.integers(20, 60))
        t = list(rng.integers(100, 5000, n))
        N = rng.uniform(0.8, 1.2, (nL, n))
        N[2:, 0] *= 300                      # first content position is a sink from layer 2 on
        if i % 3 == 0:                       # a secondary sink token (id 7) in a third of the units
            t[n // 2] = 7
            N[3:, n // 2] *= 50
        units.append(N); ids.append(t)
    rep = sink_check(units, ids)
    assert rep.remedy_applied and rep.passed and rep.excluded == ["pos0", "tok:7"]
    assert max(rep.rate_before) > 0.9 and max(rep.rate_after) <= 0.10
    clean = [rng.uniform(0.8, 1.2, (nL, 30)) for _ in range(50)]
    rep0 = sink_check(clean, [list(range(30))] * 50)
    assert not rep0.remedy_applied and rep0.passed
    assert keep_mask([7, 1, 7, 2], {"pos0", "tok:7"}).tolist() == [False, True, False, True]
