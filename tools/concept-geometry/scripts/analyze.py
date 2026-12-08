"""Analyse any concept family: shared axis, map and (when there are intensity ratings) magnitude, each next to its
layer-0 and bag-of-words baselines.

    python scripts/analyze.py --run runs/<name>/extract --units units.jsonl --background control [offdomain ...]
        [--members a b c] [--layer N] [--sweep] [--intensity-field level | --ratings r1.jsonl r2.jsonl]
        [--ref name=graph.json ...] [--covariates log:n_words cat:source] --out runs/<name>/analysis

--run: an extract.py output folder (resid.npy, meta.jsonl). --units: the JSONL that was extracted. Each unit needs
    "id", "text", a label (--label-field) and a source document (--doc-field; the unit of splitting and bootstrapping).
--background: labels that are not family members. The first is the in-domain control (same register, no member
    present); any others are scored separately (e.g. off-domain text). --members defaults to every other label.
--layer: fix the layer. Without it: the layer with the best magnitude on the fitting half when there are intensity
    ratings, else the middle layer. Reported numbers always come from the half the directions were not fit on.
--sweep: also write a per-layer table (descriptive; do not pick a layer from it).
Intensity: a numeric field of the units (--intensity-field), or rating files with one JSON object per line holding the
    unit id (--rating-key) and a value (--rating-field); several files are z-scored and averaged.
--ref: reference graphs to compare the map with; JSON with "members" and a similarity matrix ("sim" or "phi").
--covariates: nuisance fields regressed out of the activations (fit on the fitting half). "log:f" takes the log,
    "cat:f" makes indicator columns, "f" is used as is; "none" turns it off. n_words is counted from the text when
    the units do not carry it.
Writes summary.json and report.md.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from concept_geometry.baselines import bag_of_words  # noqa: E402
from concept_geometry.directions import residualize  # noqa: E402
from concept_geometry.family_map import bootstrap_map, member_cosines, rsa  # noqa: E402
from concept_geometry.magnitude import magnitude_test, member_magnitude_test  # noqa: E402
from concept_geometry.shared_axis import lomo, lomo_ceiling  # noqa: E402
from concept_geometry.stats import doc_half  # noqa: E402


def covariate_matrix(units, specs):
    if not specs or specs == ["none"]:
        return None
    cols = []
    for spec in specs:
        kind, _, field = spec.rpartition(":")
        vals = [u.get(field) if u.get(field) is not None else (len(u["text"].split()) if field == "n_words" else None)
                for u in units]
        if any(v is None for v in vals):
            raise SystemExit(f"covariate {field!r} is missing from some units")
        if kind == "cat":
            cols += [[1.0 if v == c else 0.0 for v in vals] for c in sorted(set(vals))[1:]]
        elif kind == "log":
            cols.append(np.log(np.maximum(np.array(vals, float), 1.0)))
        elif kind == "":
            cols.append(np.array(vals, float))
        else:
            raise SystemExit(f"unknown covariate kind in {spec!r} (use log:, cat: or no prefix)")
    return np.column_stack(cols) if cols else None


def load_intensity(units, field, rating_files, key, rating_field):
    if rating_files:
        ids = {u["id"]: i for i, u in enumerate(units)}
        cols = []
        for f in rating_files:
            v = np.full(len(units), np.nan)
            for r in map(json.loads, open(f)):
                if r.get(key) in ids and r.get(rating_field) is not None:
                    v[ids[r[key]]] = r[rating_field]
            cols.append((v - np.nanmean(v)) / np.nanstd(v))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # units no rater scored
            return np.nanmean(np.stack(cols), 0), f"mean of {len(cols)} z-scored rating file(s)"
    if field:
        return np.array([u[field] if u.get(field) is not None else np.nan for u in units], float), f"unit field {field!r}"
    return None, "none"


def analyze_space(X, label, doc, half, members, background, inten, C, refs, rng, n_boot, k, light=False):
    Xr = residualize(X, C, half == 0) if C is not None else X
    out = {}
    r = lomo(Xr, label, members, background, half)
    out["shared_axis"] = {"auroc": r.mean, "background_shift_z": r.offdomain_shift, "per_member": r.per_member}
    mem = np.isin(label, members)
    if inten is not None:
        for tag, hmask in (("fit_half", half == 0), ("held_out", half == 1)):
            y = np.where(mem & hmask, inten, np.nan)
            m = magnitude_test(Xr, label, members, background, half, y, covariates=C, rng=rng, n_random=10 if light else 30)
            out[f"magnitude_{tag}"] = {
                "mean_rho": m.mean_axis_rho, "mean_rho_partial": float(np.nanmean(list(m.axis_rho_partial.values()))),
                "n_positive": int(sum(v > 0 for v in m.axis_rho.values())), "random_p95": m.random_abs_rho_p95,
                "intensity_dir_rho": m.mean_intensity_dir_rho, "cos_axis_intensity_dir": m.cos_axis_vs_intensity_dir,
                "background_rho": m.background_rho, "per_member": m.axis_rho}
        if not light:
            mb = member_magnitude_test(Xr, label, members, background[0], half, np.where(mem, inten, np.nan), doc,
                                       rng=rng, n_boot=n_boot)
            out["member_magnitude"] = {"member_rho": mb.mean_member_rho, "axis_rho": mb.mean_axis_rho, "delta": mb.delta,
                                       "delta_ci": list(mb.delta_ci), "n_member_beats_axis": mb.n_member_beats_axis,
                                       "per_member": mb.member_rho}
    if light:
        out["map"] = {"split_half": rsa(member_cosines(Xr, label, members, half == 0),
                                        member_cosines(Xr, label, members, half == 1))}
        cos = member_cosines(Xr, label, members)
        out["map"]["rsa_ref"] = {}
        for name, (rm, sim) in refs.items():
            shared = [x for x in members if x in rm]
            i, j = [members.index(x) for x in shared], [rm.index(x) for x in shared]
            out["map"]["rsa_ref"][name] = {"rsa": rsa(cos[np.ix_(i, i)], sim[np.ix_(j, j)])}
    else:
        mp = bootstrap_map(Xr[mem], label[mem], members, doc[mem], half[mem], rng, n_boot=n_boot, k=k)
        out["map"] = {"split_half": mp.split_half, "communities": [sorted(members[i] for i in c) for c in mp.communities],
                      "significant_edges": mp.significant_edges(members), "cos": mp.cos.tolist(),
                      "rsa_ref": {name: mp.rsa_ref(members, sim, rm) for name, (rm, sim) in refs.items()}}
    return out


def fmt(x, nd=3):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--units", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--background", nargs="+", required=True, help="non-member labels; the first is the in-domain control")
    ap.add_argument("--members", nargs="*", default=None, help="family member labels (default: every label not in --background)")
    ap.add_argument("--label-field", default="label")
    ap.add_argument("--doc-field", default="doc")
    ap.add_argument("--layer", type=int, default=None)
    ap.add_argument("--sweep", action="store_true", help="also report every layer (descriptive)")
    ap.add_argument("--intensity-field", default=None)
    ap.add_argument("--ratings", nargs="*", default=[])
    ap.add_argument("--rating-key", default="key")
    ap.add_argument("--rating-field", default="intensity")
    ap.add_argument("--ref", nargs="*", default=[], help="reference graphs, name=path")
    ap.add_argument("--covariates", nargs="*", default=["log:n_words"])
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--communities", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261207)
    a = ap.parse_args()

    run = Path(a.run)
    units = [json.loads(l) for l in open(a.units)]
    meta = [json.loads(l) for l in open(run / "meta.jsonl")]
    if [m["id"] for m in meta] != [u["id"] for u in units]:
        raise SystemExit("the extraction's meta.jsonl does not match the units file (different units or order)")
    R = np.load(run / "resid.npy", mmap_mode="r")
    for f in (a.label_field,):
        if any(f not in u for u in units):
            raise SystemExit(f"every unit needs a {f!r} field")
    label = np.array([u[a.label_field] for u in units])
    no_doc = sum(a.doc_field not in u for u in units)
    if no_doc:
        print(f"warning: {no_doc} units have no {a.doc_field!r}; each is treated as its own document", file=sys.stderr)
    doc = np.array([str(u.get(a.doc_field, u["id"])) for u in units])
    half = np.array([doc_half(d) for d in doc])
    missing = [b for b in a.background if b not in set(label)]
    if missing:
        raise SystemExit(f"background label(s) not in the units: {missing}")
    members = sorted(a.members) if a.members else sorted(str(x) for x in set(label) - set(a.background))
    absent = [m for m in members if m not in set(label)]
    if absent:
        raise SystemExit(f"member label(s) not in the units: {absent}")
    if len(members) < 3:
        raise SystemExit("a family needs at least 3 members")
    k = min(a.communities, len(members))
    refs = {}
    for spec in a.ref:
        name, path = spec.split("=", 1)
        r = json.load(open(path))
        refs[name] = (list(r["members"]), np.array(r.get("sim", r.get("phi")), float))
    inten, inten_src = load_intensity(units, a.intensity_field, a.ratings, a.rating_key, a.rating_field)
    if inten is not None and not np.any(~np.isnan(inten[np.isin(label, members)])):
        raise SystemExit("no member unit has an intensity value")
    C = covariate_matrix(units, a.covariates)
    rng = np.random.default_rng(a.seed)
    counts = Counter(label)
    args = dict(label=label, doc=doc, half=half, members=members, background=a.background, inten=inten, C=C, refs=refs,
                n_boot=a.n_boot, k=k)
    nL = R.shape[1]

    sweep = {}
    if a.sweep or (a.layer is None and inten is not None):
        for L in range(nL):
            sweep[L] = analyze_space(np.asarray(R[:, L], dtype=np.float64), rng=rng, light=True, **args)
            s = sweep[L]
            print(f"L{L:2d} shared axis {s['shared_axis']['auroc'][a.background[0]]:.3f}  map split-half {s['map']['split_half']:.3f}"
                  + (f"  magnitude fit/held-out {s['magnitude_fit_half']['mean_rho']:+.3f}/{s['magnitude_held_out']['mean_rho']:+.3f}"
                     if inten is not None else ""), flush=True)
    if a.layer is not None:
        best, how = a.layer, "fixed by --layer"
    elif inten is not None:
        best, how = max(sweep, key=lambda L: sweep[L]["magnitude_fit_half"]["mean_rho"]), "best magnitude on the fitting half"
    else:
        best, how = nL // 2, "the middle layer (no --layer given)"

    full = analyze_space(np.asarray(R[:, best], dtype=np.float64), rng=rng, **args)
    l0 = analyze_space(np.asarray(R[:, 0], dtype=np.float64), rng=rng, **args)
    bow = analyze_space(bag_of_words([u["text"] for u in units]), rng=rng, **args)
    Xb = np.asarray(R[:, best], dtype=np.float64)
    ceiling = lomo_ceiling(residualize(Xb, C, half == 0) if C is not None else Xb, label, members, a.background, half,
                           np.random.default_rng(a.seed + 1))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {"run": str(run), "n_units": len(units), "members": members, "background": a.background,
               "units_per_label": dict(counts), "intensity": inten_src, "covariates": a.covariates, "layer": best,
               "layer_choice": how, "n_layers": nL, "layer_result": full, "layer0": l0, "bow": bow,
               "shared_axis_ceiling": ceiling, "sweep": sweep}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))

    ctl = a.background[0]
    md = [f"# Family analysis: {run.name}", "",
          f"{len(members)} members: {', '.join(members)}. Background: {', '.join(a.background)} (in-domain control: {ctl}). "
          f"{len(units)} units. Intensity: {inten_src}.", "",
          f"Layer **{best}** of {nL} ({how}). Directions are fit on one half of the documents; numbers are from the other half.",
          "", f"| | layer {best} | layer 0 | bag-of-words |", "|---|---|---|---|"]
    for b in a.background:
        md.append(f"| Shared axis: AUROC, held-out member vs {b} | {fmt(full['shared_axis']['auroc'][b])} | "
                  f"{fmt(l0['shared_axis']['auroc'][b])} | {fmt(bow['shared_axis']['auroc'][b])} |")
    md.append(f"| Shared axis: in-distribution ceiling vs {ctl} | {fmt(ceiling[ctl])} | | |")
    for b in a.background[1:]:
        md.append(f"| Shared axis: where {b} sits relative to {ctl} (z; should not be above 0) | "
                  f"{fmt(full['shared_axis']['background_shift_z'][b], 2)} | {fmt(l0['shared_axis']['background_shift_z'][b], 2)} | "
                  f"{fmt(bow['shared_axis']['background_shift_z'][b], 2)} |")
    md.append(f"| Map: split-half agreement | {fmt(full['map']['split_half'])} | {fmt(l0['map']['split_half'])} | {fmt(bow['map']['split_half'])} |")
    for n in refs:
        f_, z, w = (s["map"]["rsa_ref"][n] for s in (full, l0, bow))
        md.append(f"| Map: match with {n} [95% CI] | {fmt(f_['rsa'])} [{fmt(f_['ci_low'], 2)}, {fmt(f_['ci_high'], 2)}] | "
                  f"{fmt(z['rsa'])} | {fmt(w['rsa'])} |")
    if inten is not None:
        f_, z, w = (s["magnitude_held_out"] for s in (full, l0, bow))
        md += [f"| Magnitude: mean within-member ρ | {fmt(f_['mean_rho'])} | {fmt(z['mean_rho'])} | {fmt(w['mean_rho'])} |",
               f"| Magnitude: same, covariates partialled out | {fmt(f_['mean_rho_partial'])} | {fmt(z['mean_rho_partial'])} | {fmt(w['mean_rho_partial'])} |",
               f"| Magnitude: members with ρ > 0 | {f_['n_positive']}/{len(members)} | {z['n_positive']} | {w['n_positive']} |",
               f"| Magnitude: random-direction 95th percentile | {fmt(f_['random_p95'])} | | |",
               f"| Magnitude: supervised intensity direction ρ | {fmt(f_['intensity_dir_rho'])} | {fmt(z['intensity_dir_rho'])} | {fmt(w['intensity_dir_rho'])} |"]
        f_, z, w = (s["member_magnitude"] for s in (full, l0, bow))
        md += [f"| Member's own direction ρ | {fmt(f_['member_rho'])} | {fmt(z['member_rho'])} | {fmt(w['member_rho'])} |",
               f"| Member's own direction minus shared axis [95% CI] | {f_['delta']:+.3f} [{f_['delta_ci'][0]:+.2f}, {f_['delta_ci'][1]:+.2f}] | "
               f"{z['delta']:+.3f} | {w['delta']:+.3f} |"]
    md += ["", f"Map communities at layer {best}: " + "; ".join("{" + ", ".join(c) + "}" for c in full["map"]["communities"]), "",
           "Edges whose 95% interval is above 0 (strongest first): "
           + (", ".join(f"{x}–{y} {c:.2f}" for x, y, c in full["map"]["significant_edges"][:12]) or "none")]
    if sweep:
        head = ["layer", f"shared axis vs {ctl}", "map split-half"] + [f"map vs {n}" for n in refs] \
            + (["magnitude ρ (held-out)"] if inten is not None else [])
        md += ["", "## Every layer (descriptive)", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for L, s in sweep.items():
            row = [str(L), fmt(s["shared_axis"]["auroc"][ctl]), fmt(s["map"]["split_half"])] \
                + [fmt(s["map"]["rsa_ref"][n]["rsa"]) for n in refs] \
                + ([fmt(s["magnitude_held_out"]["mean_rho"])] if inten is not None else [])
            md.append("| " + " | ".join(row) + " |")
    (out / "report.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
