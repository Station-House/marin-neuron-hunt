"""CPU-only exact pre-target token overlap audit for the registered prompts."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from runner.prompts import load_tokenizer
from run_custom import ATLAS_REPO, ATLAS_REVISION, PROMPTS_FILE, load_and_validate_prompts

PREFIX = "pilot/fineweb-10m-sparse/summaries/"
GROUPS = ("should_fire", "other_far", "interrupted_as_far", "other_words_after_as")


def find_matches(prefix, exemplars):
    """Return exemplar IDs whose immediately preceding tokens equal the entire prefix."""
    return [rank for rank, context in exemplars if len(context) >= len(prefix)
            and context[-len(prefix):] == prefix]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    tokenizer = load_tokenizer()
    _, encoded, sanity = load_and_validate_prompts(tokenizer)

    def fetch(name):
        return hf_hub_download(ATLAS_REPO, PREFIX + name, repo_type="dataset", revision=ATLAS_REVISION)

    examples = pq.read_table(fetch("exemplars.parquet"), filters=[
        ("layer", "=", 39), ("neuron", "=", 22081), ("pole", "=", 1)
    ]).to_pylist()
    examples.sort(key=lambda r: r["rank"])
    if [row["rank"] for row in examples] != list(range(32)):
        raise ValueError("expected exactly the target's 32 positive exemplars")
    docs = sorted({row["token_idx"] // 2048 for row in examples})
    rows = pq.read_table(fetch("tokens.parquet"), columns=["token_idx", "token_id"],
                         filters=[("doc_id", "in", docs)]).to_pylist()
    tokens = {int(row["token_idx"]): int(row["token_id"]) for row in rows}
    contexts = []
    for row in examples:
        idx = int(row["token_idx"])
        start = max(idx - 10, (idx // 2048) * 2048 + 1)
        contexts.append((row["rank"], [tokens[i] for i in range(start, idx)]))

    report = []
    for group in GROUPS:
        for i, item in enumerate(encoded[group], 1):
            prefix = item.ids[1:item.pos]  # exclude BOS, retain the full prompt prefix
            if not 3 <= len(prefix) <= 10:
                raise ValueError(f"{group}/{i}: prefix length is outside preregistered 3–10 tokens")
            ranks = find_matches(prefix, contexts)
            report.append({
                "id": f"{group}/{i:02d}", "group": group, "marked_text": item.text,
                "target_token": item.token, "target_id": item.ids[item.pos], "target_position": item.pos,
                "expected_token": item.token, "prefix_group_check": "passed",
                "previous_token": tokenizer.convert_ids_to_tokens(item.ids[item.pos - 1]),
                "prefix_ids": prefix, "matching_exemplar_ranks": ranks, "excluded": bool(ranks),
            })
    retained = {
        "positive": sum(not x["excluded"] for x in report if x["group"] == "should_fire"),
        "far_control": sum(not x["excluded"] for x in report if x["group"] in ("other_far", "interrupted_as_far")),
        "other_as": sum(not x["excluded"] for x in report if x["group"] == "other_words_after_as"),
    }
    result = {
        "atlas_revision": ATLAS_REVISION,
        "prompts_sha256": hashlib.sha256(PROMPTS_FILE.read_bytes()).hexdigest(),
        "exemplar_count": len(examples),
        "retained": retained,
        "cutoffs": {k: (4 * n + 4) // 5 for k, n in retained.items()},
        "minimum_group_size_passed": all(n >= 10 for n in retained.values()),
        "sanity": {"target_token": sanity.token, "target_id": sanity.ids[sanity.pos],
                   "expected_token": "Ġfar", "target_position": sanity.pos,
                   "previous_token": tokenizer.convert_ids_to_tokens(sanity.ids[sanity.pos - 1]),
                   "prefix_group_check": "passed"},
        "prompts": report,
    }
    Path(args.output).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
