"""Does a neuron's logit lens point at the words that follow the token where the neuron fires?

Uses merged contrast results (results/<neuron>-001.yaml), whose prompts come in pairs: the same marked token
in a context where the neuron was predicted to fire (high) and one where it was predicted not to (low), with
the activations the daily runner measured on Marin 32B. For each prompt this script finds the one and two
tokens that follow the marked token in the prompt text and asks where they sit in the neuron's lens, ordered
the way the neuron's pole raises tokens (highest lens values for "+", lowest for "-").

Rules fixed before any number was computed (see README):
  aligned        = share of HIGH prompts whose t+1 token is in the raised lens top 10 exceeds the share of
                   random same-layer neurons that have it in their raised stored top 10 (the control), by at
                   least 10 points.
  discriminating = the share of prompts with (t+1 or t+2) in the raised lens top 10 is at least 25 points
                   higher for HIGH prompts than for LOW prompts.

Usage: python analyze.py <lens.npz> <atlas dir with summaries/> <repo root> <out.json>
lens.npz comes from ../lens-neuron-explanations/compute_lens.py.
"""

import json
import sys
from pathlib import Path

import numpy as np
import yaml

NEURONS = ["L38-N24400", "L42-N8668", "L43-N22771", "L49-N23999"]
SEED = 39
N_CONTROL = 200
ALIGN_MARGIN = 0.10
DISCRIM_MARGIN = 0.25


def raised_ranks(lens, side):
    """rank[t] = 1 for the token the pole raises most. "+" raises the highest values, "-" the lowest.
    Ties are broken by token id (stable sort)."""
    order = np.argsort(-lens if side == "+" else lens, kind="stable")
    rank = np.empty(len(lens), dtype=np.int64)
    rank[order] = np.arange(1, len(lens) + 1)
    return rank


def followers(ids, pos):
    """Token ids one and two places after the marked token; None when the prompt ends first."""
    t1 = ids[pos + 1] if pos + 1 < len(ids) else None
    t2 = ids[pos + 2] if pos + 2 < len(ids) else None
    return t1, t2


def in_top(rank, token, k):
    return token is not None and rank[token] <= k


def rate(flags):
    return sum(flags) / len(flags) if flags else None


def control_rate(tokens, tails):
    """Mean over random neurons of: is the token in that neuron's stored raised top 10. tails: (n, 10) ids."""
    tokens = [t for t in tokens if t is not None]
    if not tokens:
        return None
    return float(np.mean([[t in set(row) for row in tails] for t in tokens]))


def verdict(high_t1_rate, control, high_any, low_any):
    aligned = high_t1_rate is not None and control is not None and high_t1_rate - control >= ALIGN_MARGIN - 1e-12
    discrim = high_any is not None and low_any is not None and high_any - low_any >= DISCRIM_MARGIN - 1e-12
    return aligned, discrim


def midrank(x):
    """Average ranks, for Spearman."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    r[order] = np.arange(len(x), dtype=float)
    for v in np.unique(x):
        m = x == v
        r[m] = r[m].mean()
    return r


def spearman(a, b):
    a, b = midrank(a), midrank(b)
    if a.std() == 0 or b.std() == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def main(lens_path, atlas, repo, out):
    import pandas as pd
    sys.path.insert(0, str(Path(repo)))
    from runner.prompts import encode, load_tokenizer

    tok = load_tokenizer()
    z = np.load(lens_path, allow_pickle=True)
    lens_ids = [str(i) for i in z["ids"]]
    table = pd.read_parquet(Path(atlas) / "summaries" / "logit_lens.parquet")
    rng = np.random.default_rng(SEED)
    result = {"seed": SEED, "n_control": N_CONTROL, "neurons": {}}

    for nid in NEURONS:
        layer = int(nid[1:].split("-")[0])
        neuron = int(nid.split("-N")[1])
        req = yaml.safe_load(open(Path(repo) / "requests" / f"{nid}-001.yaml", encoding="utf-8"))
        res = yaml.safe_load(open(Path(repo) / "results" / f"{nid}-001.yaml", encoding="utf-8"))
        side = req["side"]
        rank = raised_ranks(z["lens_norm"][lens_ids.index(nid)], side)

        same = table[(table.layer == layer) & (table.neuron != neuron)]
        pick = same.iloc[rng.choice(len(same), N_CONTROL, replace=False)]
        col = "top_ids" if side == "+" else "bottom_ids"
        tails = [list(map(int, v))[:10] for v in pick[col]]

        rows = []
        for p in res["per_prompt"]:
            row = {}
            for kind in ("high", "low"):
                e = encode(tok, p[kind])
                t1, t2 = followers(e.ids, e.pos)
                row[kind] = {
                    "text": p[kind], "target": tok.decode([e.ids[e.pos]]), "act": p["act_" + kind],
                    "t1": None if t1 is None else tok.decode([t1]),
                    "t2": None if t2 is None else tok.decode([t2]),
                    "t1_id": t1, "t2_id": t2,
                    "t1_rank": None if t1 is None else int(rank[t1]),
                    "t2_rank": None if t2 is None else int(rank[t2]),
                }
            rows.append(row)

        def flags(kind, which, k):
            return [in_top(rank, r[kind][which + "_id"], k) for r in rows if r[kind][which + "_id"] is not None]

        any10 = {kind: [in_top(rank, r[kind]["t1_id"], 10) or in_top(rank, r[kind]["t2_id"], 10) for r in rows]
                 for kind in ("high", "low")}
        high_ids = [r["high"]["t1_id"] for r in rows]
        low_ids = [r["low"]["t1_id"] for r in rows]
        ctrl_high = control_rate(high_ids, tails)
        ctrl_low = control_rate(low_ids, tails)
        high_t1 = rate(flags("high", "t1", 10))
        aligned, discrim = verdict(high_t1, ctrl_high, rate(any10["high"]), rate(any10["low"]))

        same_t1 = sum(r["high"]["t1_id"] == r["low"]["t1_id"] for r in rows)
        # exploratory (no rule attached): the better of the two follower ranks per prompt
        for r in rows:
            for k in ("high", "low"):
                r[k]["best_rank"] = min(x for x in (r[k]["t1_rank"], r[k]["t2_rank"]) if x is not None)
        # pair level: is the high prompt's best follower ranked better (smaller) than the low prompt's? ties count half
        wins = 0.0
        for r in rows:
            a, b = r["high"]["best_rank"], r["low"]["best_rank"]
            wins += 1.0 if a < b else 0.5 if a == b else 0.0
        sign = 1.0 if side == "+" else -1.0
        acts = [sign * r[k]["act"] for r in rows for k in ("high", "low")]
        logr = [-np.log10(r[k]["best_rank"]) for r in rows for k in ("high", "low")]

        result["neurons"][nid] = {
            "side": side, "n_pairs": len(rows), "outcome": res["outcome"],
            "high_t1_top10": high_t1, "high_t1_top100": rate(flags("high", "t1", 100)),
            "low_t1_top10": rate(flags("low", "t1", 10)), "low_t1_top100": rate(flags("low", "t1", 100)),
            "high_t2_top10": rate(flags("high", "t2", 10)), "low_t2_top10": rate(flags("low", "t2", 10)),
            "high_any_top10": rate(any10["high"]), "low_any_top10": rate(any10["low"]),
            "control_high_t1_top10": ctrl_high, "control_low_t1_top10": ctrl_low,
            "pairs_same_t1": same_t1, "pair_best_rank_win_share": wins / len(rows),
            "median_best_rank_high": float(np.median([r["high"]["best_rank"] for r in rows])),
            "median_best_rank_low": float(np.median([r["low"]["best_rank"] for r in rows])),
            "spearman_act_vs_best_rank": spearman(acts, logr),
            "aligned": bool(aligned), "discriminating": bool(discrim),
            "rows": rows,
        }
    Path(out).write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:5])
