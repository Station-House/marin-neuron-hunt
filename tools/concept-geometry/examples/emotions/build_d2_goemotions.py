"""D2 (protocol M1): GoEmotions units with the fixed member mapping, plus the R2 reference graph (label co-occurrence).

    uv run --with pyarrow python scripts/build_d2_goemotions.py --src runs/d2/go_emotions --out runs/m1/d2

Units: single-label comments of a mapped label (cap per member), single-label "neutral" comments as the in-domain
control; documents = Reddit threads (link_id), so splits are by thread. R2: for every pair of mapped members, the
co-occurrence of their GoEmotions labels in MULTI-label comments (which are never analysis units), as a phi
correlation; written to r2_cooccurrence.json.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from concept_geometry.stats import doc_half  # noqa: E402

LABELS = ["admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion", "curiosity", "desire",
          "disappointment", "disapproval", "disgust", "embarrassment", "excitement", "fear", "gratitude", "grief", "joy",
          "love", "nervousness", "optimism", "pride", "realization", "relief", "remorse", "sadness", "surprise", "neutral"]
MAPPING = {"joy": ["joy"], "amusement": ["amusement"], "pride": ["pride"], "affection": ["love", "caring"],
           "gratitude": ["gratitude"], "awe": ["admiration"], "surprise": ["surprise"], "anger": ["anger"],
           "fear": ["fear"], "anxiety": ["nervousness"], "sadness": ["sadness"], "disgust": ["disgust"],
           "shame": ["embarrassment"]}


def main():
    import pyarrow.parquet as pq
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cap", type=int, default=400)
    ap.add_argument("--cap-neutral", type=int, default=800)
    a = ap.parse_args()
    src = Path(a.src)
    rows = []
    for split in ("train", "validation", "test"):
        t = pq.read_table(src / f"simplified/{split}-00000-of-00001.parquet").to_pylist()
        rows += t
    raw = pq.read_table(src / "raw/train-00000-of-00001.parquet", columns=["id", "link_id"]).to_pylist()
    thread = {r["id"]: r["link_id"] for r in raw}
    to_member = {lab: m for m, labs in MAPPING.items() for lab in labs}
    rng = random.Random(20261207)
    pools = {m: [] for m in MAPPING}
    pools["neutral"] = []
    for r in rows:
        labs = [LABELS[i] for i in r["labels"]]
        if len(labs) != 1:
            continue
        lab = labs[0]
        m = "neutral" if lab == "neutral" else to_member.get(lab)
        if m:
            pools[m].append(r)
    units = []
    for m, pool in pools.items():
        rng.shuffle(pool)
        for r in pool[: (a.cap_neutral if m == "neutral" else a.cap)]:
            doc = thread.get(r["id"], r["id"])
            units.append({"id": f"goemo:{r['id']}", "text": r["text"], "generator": "human", "label": m,
                          "member": None if m == "neutral" else m, "level": None, "doc": doc, "half": doc_half(doc),
                          "n_words": len(r["text"].split())})
    # R2: phi correlation between mapped members over multi-label comments
    members = list(MAPPING)
    multi = [set(LABELS[i] for i in r["labels"]) for r in rows if len(r["labels"]) > 1]
    M = np.array([[any(l in s for l in MAPPING[m]) for m in members] for s in multi], float)
    phi = np.corrcoef(M.T)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "units.jsonl").open("w") as f:
        for u in units:
            f.write(json.dumps(u) + "\n")
    (out / "r2_cooccurrence.json").write_text(json.dumps({"members": members, "phi": np.nan_to_num(phi).round(4).tolist(),
                                                           "n_multilabel_comments": len(multi)}, indent=1))
    from collections import Counter
    print(len(units), "units", dict(Counter(u["label"] for u in units)), "| multi-label comments for R2:", len(multi),
          "| median words:", int(np.median([u["n_words"] for u in units])))


if __name__ == "__main__":
    main()
