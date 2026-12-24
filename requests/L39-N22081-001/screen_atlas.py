"""Exploratory atlas screen; does not measure the evaluation prompts."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

REPO = "Station-house/marin-32b-neuron-atlas"
REVISION = "6402b9eb747e285b2809d0c51a1b1b8bc2da27a8"
PREFIX = "pilot/fineweb-10m-sparse/summaries/"
MODEL = "marin-community/marin-32b-base"
MODEL_REVISION = "f19b346615212ff9a6d92c10861a9cdb100cbf97"
REQUEST = "L39-N22081-001"
TARGET = 22081


def download(name):
    return hf_hub_download(REPO, PREFIX + name, repo_type="dataset", revision=REVISION)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    seed = int.from_bytes(hashlib.sha256(REQUEST.encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    baseline = rng.choice(np.setdiff1d(np.arange(27648), [TARGET]), size=100, replace=False).tolist()
    neurons = [TARGET, *baseline]
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
    as_id = tokenizer.encode(" as", add_special_tokens=False)
    far_id = tokenizer.encode(" far", add_special_tokens=False)
    if len(as_id) != 1 or len(far_id) != 1:
        raise ValueError("expected ' as' and ' far' to be single tokens")

    exemplar = pq.read_table(download("exemplars.parquet"), filters=[
        ("layer", "=", 39), ("pole", "=", 1), ("neuron", "in", neurons)
    ]).to_pylist()
    doc_ids = sorted({int(row["token_idx"]) // 2048 for row in exemplar})
    tokens = pq.read_table(download("tokens.parquet"), columns=["token_idx", "token_id"],
                           filters=[("doc_id", "in", doc_ids)]).to_pylist()
    token_ids = {int(row["token_idx"]): int(row["token_id"]) for row in tokens}
    stats = pq.read_table(download("pole_stats.parquet"), filters=[
        ("layer", "=", 39), ("neuron", "in", neurons)
    ]).to_pylist()
    stats_by_neuron = {row["neuron"]: row for row in stats}
    if len(stats_by_neuron) != len(neurons):
        raise ValueError("missing or duplicate neuron statistics")

    context = []
    for neuron in neurons:
        rows = sorted((r for r in exemplar if r["neuron"] == neuron), key=lambda r: r["rank"])
        if not rows or len(rows) > 32 or [r["rank"] for r in rows] != list(range(len(rows))):
            raise ValueError(f"missing or duplicate exemplar ranks for {neuron}")
        matches = []
        for row in rows:
            idx = int(row["token_idx"])
            if idx not in token_ids or (idx % 2048 and idx - 1 not in token_ids):
                raise ValueError(f"missing token data near {idx}")
            if idx % 2048 and token_ids[idx - 1] == as_id[0] and token_ids[idx] == far_id[0]:
                start = max(idx - 10, idx // 2048 * 2048)
                end = min(idx + 4, (idx // 2048 + 1) * 2048)
                ids = [token_ids[i] for i in range(start, end)]
                matches.append({"rank": row["rank"], "token_idx": idx,
                                "activation": row["act"], "context": tokenizer.decode(ids)})
        context.append({"neuron": neuron, "n_exemplars": len(rows),
                        "as_far_count": len(matches), "matches": matches})

    fields = ["mean", "std", "frac_pos", "max", "pos_q99", "pos_q999", "pos_q9999"]
    result = {
        "request": REQUEST, "atlas_revision": REVISION, "model_revision": MODEL_REVISION,
        "seed": seed, "baseline_neurons": baseline,
        "limitations": [
            "Up to 32 positive exemplars are selected strong firings, not a random sample.",
            "Sparse absence is not evidence of non-firing; these summaries do not estimate evaluation AUROC.",
        ],
        "contexts": context,
        "statistics": [{"neuron": n, **{k: stats_by_neuron[n][k] for k in fields}}
                       for n in neurons],
    }
    Path(args.output).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
