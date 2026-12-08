"""M1 analysis (protocol docs/protocols/M1-emotions.md): P1 magnitude, P2 shared axis, P3 map, across all layers, with
layer-0 and bag-of-words baselines. The layer is chosen on half-A evaluation units and reported on half B.

    python scripts/analyze_m1.py --run runs/m1/extract/<model> --units runs/m1/units.jsonl \
        [--ratings runs/m1/ratings/*.jsonl] --out runs/m1/analysis/<model>

--ratings: rate_local.py outputs keyed by unit id (key = "<unit id>"); several raters are z-scored and averaged.
Without ratings, intensity = the intended ladder level.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from concept_geometry.baselines import bag_of_words  # noqa: E402
from concept_geometry.directions import residualize  # noqa: E402
from concept_geometry.family_map import bootstrap_map  # noqa: E402
from concept_geometry.magnitude import magnitude_test, member_magnitude_test, mixing_check  # noqa: E402
from concept_geometry.shared_axis import lomo  # noqa: E402

POSITIVE = {"joy", "contentment", "amusement", "pride", "affection", "gratitude", "awe"}
NEGATIVE = {"anger", "fear", "anxiety", "sadness", "disgust", "shame"}       # surprise: mixed valence, excluded
BG = ["neutral", "offdomain"]   # replaced at run time by the background classes present (D2 has no off-domain)


def load_intensity(units, rating_files):
    if not rating_files:
        return np.array([u["level"] if u["level"] is not None else np.nan for u in units], float), "intended level"
    ids = {u["id"]: i for i, u in enumerate(units)}
    cols = []
    for f in rating_files:
        v = np.full(len(units), np.nan)
        for r in map(json.loads, open(f)):
            if r["key"] in ids and r["intensity"] is not None:
                v[ids[r["key"]]] = r["intensity"]
        cols.append((v - np.nanmean(v)) / np.nanstd(v))
    return np.nanmean(np.stack(cols), 0), f"mean of {len(cols)} z-scored raters"


REFS: dict = {}   # name -> (members, similarity matrix); filled in main()
OTHER = None      # (N,) bool: every forced-choice rater names a member other than the target (P1b-4); from --choices


def analyze_space(X, units, members, half, inten, C, rng, light=False):
    label = np.array([u["label"] for u in units])
    gen = np.array([u["generator"] for u in units])
    level = np.array([u["level"] if u["level"] is not None else -1 for u in units])
    doc = np.array([u["doc"] for u in units])
    Xr = residualize(X, C, half == 0)
    out = {}
    # P2 on levels 3-5 (+ backgrounds)
    keep = np.isin(label, BG) | (level >= 3) | (level == -1)   # D2 units have no level: keep all
    r = lomo(Xr[keep], label[keep], members, BG, half[keep])
    out["P2"] = {"lomo_auroc": r.mean, "offdomain_shift_z": r.offdomain_shift.get("offdomain")}
    # P1: members levels 1-5; ρ on half A (selection) and half B (report)
    mem = np.isin(label, members)
    has_int = bool(np.any(~np.isnan(inten[mem])))
    for tag, hmask in ((("A", half == 0), ("B", half == 1)) if has_int else ()):
        y = np.where(mem & hmask, inten, np.nan)
        m = magnitude_test(Xr, label, members, BG, half, y, covariates=C, rng=rng, n_random=10 if light else 30)
        pos = [v for k, v in m.axis_rho.items() if k in POSITIVE]
        neg = [v for k, v in m.axis_rho.items() if k in NEGATIVE]
        out[f"P1_{tag}"] = {"mean_rho": m.mean_axis_rho, "mean_rho_partial": float(np.nanmean(list(m.axis_rho_partial.values()))),
                            "n_positive": int(sum(v > 0 for v in m.axis_rho.values())), "random_p95": m.random_abs_rho_p95,
                            "positive_valence_rho": float(np.nanmean(pos)), "negative_valence_rho": float(np.nanmean(neg)),
                            "intensity_dir_rho": m.mean_intensity_dir_rho, "cos_axis_intensity": m.cos_axis_vs_intensity_dir,
                            "neutral_rho": m.background_rho.get("neutral"), "per_member": m.axis_rho}
    if has_int and "neutral" in label:
        y = np.where(mem, inten, np.nan)
        if light:
            mA = member_magnitude_test(Xr, label, members, "neutral", half, y, doc, n_boot=0, n_random=0, eval_half=0)
            out["P1b_A"] = {"member_rho": mA.mean_member_rho}
        else:
            mb = member_magnitude_test(Xr, label, members, "neutral", half, y, doc, rng=rng, n_boot=1000)
            out["P1b_B"] = {"member_rho": mb.mean_member_rho, "axis_rho": mb.mean_axis_rho, "delta": mb.delta,
                            "delta_ci": list(mb.delta_ci), "random_p95": mb.random_abs_rho_p95,
                            "n_member_beats_axis": mb.n_member_beats_axis,
                            "n_member_positive": int(sum(v > 0 for v in mb.member_rho.values())),
                            "per_member": mb.member_rho, "per_member_axis": mb.axis_rho}
            if OTHER is not None:
                A, ctl = half == 0, Xr[(half == 0) & (label == "neutral")].mean(0)
                proj = np.full(len(units), np.nan)
                for k in members:
                    d_u = Xr[A & mem & (label != k)].mean(0) - ctl
                    m = (half == 1) & (label == k)
                    proj[m] = Xr[m] @ d_u
                out["P1b_B"]["mixing_check"] = mixing_check(proj, y, label, OTHER, rng=rng)
    if not light:
        out["P1_B_by_generator"] = {}
        for g in (sorted(set(gen)) if has_int else []):
            y = np.where(mem & (half == 1) & (gen == g), inten, np.nan)
            if np.sum(~np.isnan(y)) < 30:
                continue
            m = magnitude_test(Xr, label, members, BG, half, y, covariates=C, rng=rng, n_random=10)
            out["P1_B_by_generator"][g] = {"mean_rho": m.mean_axis_rho,
                                           "mean_rho_partial": float(np.nanmean(list(m.axis_rho_partial.values())))}
        keep = np.isin(label, members) & ((level >= 3) | (level == -1))
        mp = bootstrap_map(Xr[keep], label[keep], members, doc[keep], half[keep], rng, n_boot=200, k=4)
        out["P3"] = {"split_half": mp.split_half, "communities": [sorted(members[i] for i in c) for c in mp.communities],
                     "significant_edges": mp.significant_edges(members)[:25], "cos": mp.cos.tolist(),
                     "rsa_ref": {name: mp.rsa_ref(members, sim, rm) for name, (rm, sim) in REFS.items()}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--units", required=True)
    ap.add_argument("--ratings", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--choices", nargs="*", default=[],
                    help="forced-choice rating files (rate_local.py --task choice) for the P1b-4 mixing check")
    ap.add_argument("--p1-generators", nargs="*", default=None,
                    help="restrict P1 (incl. layer selection) to units from these generators; P2/P3 use all units")
    ap.add_argument("--layer", type=int, default=None,
                    help="fix the layer (e.g. the one chosen on D1) instead of choosing it by P1 on half A; required "
                         "when the units have no intensity (D2 before ratings)")
    ap.add_argument("--ref", nargs="*", default=["R2=runs/m1/d2/r2_cooccurrence.json"],
                    help="reference graphs name=path; json with 'members' and a similarity matrix ('phi' or 'sim')")
    a = ap.parse_args()
    for spec in a.ref:
        name, path = spec.split("=", 1)
        if Path(path).exists():
            r = json.load(open(path))
            REFS[name] = (r["members"], np.array(r.get("sim", r.get("phi"))))
    run = Path(a.run)
    units = [json.loads(l) for l in open(a.units)]
    meta = [json.loads(l) for l in open(run / "meta.jsonl")]
    assert [m["id"] for m in meta] == [u["id"] for u in units], "extraction meta does not match units file"
    R = np.load(run / "resid.npy", mmap_mode="r")
    global BG
    BG = [b for b in BG if any(u["label"] == b for u in units)]
    members = sorted({u["label"] for u in units} - set(BG))
    half = np.array([u["half"] for u in units])
    if a.choices:
        global OTHER
        ch = [{r["key"]: r.get("choice") for r in map(json.loads, open(f))} for f in a.choices]
        OTHER = np.array([bool(u["member"]) and all(c.get(u["id"]) not in (None, "none", u["member"]) for c in ch)
                          for u in units])
    inten, inten_src = load_intensity(units, a.ratings)
    if a.p1_generators:
        inten = np.where(np.isin([u["generator"] for u in units], a.p1_generators), inten, np.nan)
        inten_src += f"; P1 on generators {a.p1_generators} only"
    gens = sorted({u["generator"] for u in units})
    C = np.column_stack([np.log([u["n_words"] for u in units])] +
                        [[1.0 if u["generator"] == g else 0.0 for u in units] for g in gens[1:]])
    rng = np.random.default_rng(20261207)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sweep = {}
    for L in (range(R.shape[1]) if a.layer is None else []):
        sweep[L] = analyze_space(np.asarray(R[:, L], dtype=np.float64), units, members, half, inten, C, rng, light=True)
        p = sweep[L]
        print(f"L{L:2d} P1 A={p['P1_A']['mean_rho']:+.3f} B={p['P1_B']['mean_rho']:+.3f}  P2 vsN={p['P2']['lomo_auroc']['neutral']:.3f}", flush=True)
    best = a.layer if a.layer is not None else max(sweep, key=lambda L: sweep[L]["P1_A"]["mean_rho"])
    full = analyze_space(np.asarray(R[:, best], dtype=np.float64), units, members, half, inten, C, rng)
    best_b = max((L for L in sweep if "P1b_A" in sweep[L]), key=lambda L: sweep[L]["P1b_A"]["member_rho"], default=None)
    full_b = analyze_space(np.asarray(R[:, best_b], dtype=np.float64), units, members, half, inten, C, rng) if best_b is not None else None
    l0 = analyze_space(np.asarray(R[:, 0], dtype=np.float64), units, members, half, inten, C, rng)
    bow = analyze_space(bag_of_words([u["text"] for u in units]), units, members, half, inten, C, rng)
    summary = {"model_run": str(run), "intensity": inten_src, "chosen_layer": best, "n_units": len(units),
               "best": full, "layer0": l0, "bow": bow, "p1b_layer": best_b,
               "p1b_at_own_layer": full_b["P1b_B"] if full_b and "P1b_B" in full_b else None,
               "sweep": {L: {"P1_A": v["P1_A"]["mean_rho"], "P1_B": v["P1_B"]["mean_rho"],
                             "P2_neutral": v["P2"]["lomo_auroc"]["neutral"], "P2_offdomain": v["P2"]["lomo_auroc"].get("offdomain")}
                         for L, v in sweep.items()}}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    nanp1 = {"mean_rho": float("nan"), "mean_rho_partial": float("nan"), "n_positive": 0, "random_p95": float("nan"),
             "positive_valence_rho": float("nan"), "negative_valence_rho": float("nan")}
    b, z, w = full.get("P1_B", nanp1), l0.get("P1_B", nanp1), bow.get("P1_B", nanp1)
    md = [f"# M1 analysis: {run.name}", "", f"Intensity: {inten_src}. Layer {'fixed by --layer' if a.layer is not None else 'chosen on half A'}: **L{best}**; numbers below are half B.", "",
          "| | best layer | layer 0 | bag-of-words |", "|---|---|---|---|",
          f"| P1 mean within-member ρ | {b['mean_rho']:.3f} | {z['mean_rho']:.3f} | {w['mean_rho']:.3f} |",
          f"| P1 partial ρ | {b['mean_rho_partial']:.3f} | {z['mean_rho_partial']:.3f} | {w['mean_rho_partial']:.3f} |",
          f"| P1 members positive | {b['n_positive']}/{len(members)} | {z['n_positive']} | {w['n_positive']} |",
          f"| P1 random-direction p95 | {b['random_p95']:.3f} | | |",
          f"| P1 positive / negative valence ρ | {b['positive_valence_rho']:.3f} / {b['negative_valence_rho']:.3f} | | |",
          f"| P2 LOMO AUROC vs neutral / off-domain | {full['P2']['lomo_auroc']['neutral']:.3f} / {full['P2']['lomo_auroc'].get('offdomain', float('nan')):.3f} | {l0['P2']['lomo_auroc']['neutral']:.3f} | {bow['P2']['lomo_auroc']['neutral']:.3f} |",
          f"| P3 map split-half RSA | {full['P3']['split_half']:.3f} | {l0['P3']['split_half']:.3f} | {bow['P3']['split_half']:.3f} |",
          *[f"| P3 RSA with {n} [95% CI] | {full['P3']['rsa_ref'][n]['rsa']:.3f} [{full['P3']['rsa_ref'][n]['ci_low']:.2f}, {full['P3']['rsa_ref'][n]['ci_high']:.2f}] | {l0['P3']['rsa_ref'][n]['rsa']:.3f} | {bow['P3']['rsa_ref'][n]['rsa']:.3f} |" for n in REFS],
          *([f"| P1b member-direction ρ (at P1 layer) | {full['P1b_B']['member_rho']:.3f} | {l0['P1b_B']['member_rho']:.3f} | {bow['P1b_B']['member_rho']:.3f} |",
              f"| P1b Δ member − shared axis [95% CI] (at P1 layer) | {full['P1b_B']['delta']:+.3f} [{full['P1b_B']['delta_ci'][0]:+.2f}, {full['P1b_B']['delta_ci'][1]:+.2f}] | {l0['P1b_B']['delta']:+.3f} | {bow['P1b_B']['delta']:+.3f} |",
              f"| P1b member-direction ρ at its own layer (L{best_b}) | {full_b['P1b_B']['member_rho']:.3f} (p95 {full_b['P1b_B']['random_p95']:.3f}; {full_b['P1b_B']['n_member_positive']}/{len(members)} positive) | | |"]
            if "P1b_B" in full and full_b else []),
          *([f"| P1b-4 mixing check (shared axis, other-member units) | stat {full['P1b_B']['mixing_check']['stat']:+.3f}, p = {full['P1b_B']['mixing_check']['p_one_sided']:.4f} (n other {full['P1b_B']['mixing_check']['n_other']}) | | |"]
            if "P1b_B" in full and "mixing_check" in full["P1b_B"] else []),
          "", "P1 (half B, best layer) by generator: " + ", ".join(f"{g} ρ={v['mean_rho']:.3f} (partial {v['mean_rho_partial']:.3f})"
                                                              for g, v in full["P1_B_by_generator"].items()),
          "", f"P3 communities (best layer): {full['P3']['communities']}"]
    (out / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
