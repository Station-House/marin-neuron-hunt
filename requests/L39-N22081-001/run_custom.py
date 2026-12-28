"""Hand-run custom activation test for L39-N22081+.

Run in the Marin runner's GPU environment. This script measures activations only
when a maintainer runs it; token validation and score/bootstrap helpers can be
tested without loading the model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import yaml

from runner.prompts import Encoded, MARKED, MODEL_REPO, MODEL_SHA, encode

REQUEST_ID = "L39-N22081-001"
LAYER = 39
TARGET = 22081
BASELINE_N = 100
BOOTSTRAP_N = 10_000
POSITIVE_N = 23
OTHER_FAR_N = 15
INTERRUPTED_AS_N = 5
FAR_CONTROL_N = OTHER_FAR_N + INTERRUPTED_AS_N
OTHER_AS_N = 15
MIN_POSITIVE_ABOVE = 19
MIN_FAR_CONTROL_BELOW = 16
MIN_OTHER_AS_BELOW = 12
ATLAS_REPO = "Station-house/marin-32b-neuron-atlas"
ATLAS_REVISION = "6402b9eb747e285b2809d0c51a1b1b8bc2da27a8"
ATLAS_STATS = "pilot/fineweb-10m-sparse/summaries/pole_stats.parquet"
PROMPTS_FILE = Path(__file__).with_name("prompts.yaml")


def seed_for(request_id: str) -> int:
    """Match the runner's stable SHA-256 seed convention."""
    return int.from_bytes(hashlib.sha256(request_id.encode()).digest()[:8], "little")


def random_neurons(rng: np.random.Generator, n_neurons: int, count: int, exclude: set[int]) -> list[int]:
    pool = np.setdiff1d(np.arange(n_neurons), np.asarray(list(exclude), dtype=np.int64))
    return rng.choice(pool, size=count, replace=False).tolist()


def encode_custom(tok, text: str) -> Encoded:
    """Like runner.prompts.encode, but allow long type-E prompts up to 4096 tokens."""
    match = MARKED.match(text)
    if not match or "[[" in match.group(3):
        raise ValueError(f"{text!r}: mark exactly one target with [[ ]]")
    pre, target, post = match.groups()
    ids_pre = tok(pre)["input_ids"]
    ids_upto = tok(pre + target)["input_ids"]
    ids = tok(pre + target + post)["input_ids"]
    if ids_upto[:len(ids_pre)] != ids_pre or len(ids_upto) != len(ids_pre) + 1:
        raise ValueError(f"{text!r}: marked target is not exactly one token")
    if ids[:len(ids_upto)] != ids_upto:
        raise ValueError(f"{text!r}: text after target merges with it")
    if len(ids) > 4096:
        raise ValueError(f"{text!r}: {len(ids)} tokens exceeds the model context limit")
    if tok.bos_token_id is not None and ids[0] != tok.bos_token_id:
        raise ValueError("tokenizer did not prepend BOS")
    return Encoded(text, ids, len(ids_upto) - 1, tok.convert_ids_to_tokens(ids_upto[-1]))


def load_and_validate_prompts(tokenizer, path: Path = PROMPTS_FILE):
    prompts = yaml.safe_load(path.read_text(encoding="utf-8"))
    positives = prompts["should_fire"]
    other_far = prompts["should_not_fire"]
    interrupted_as_far = prompts["interrupted_as_far"]
    other_words = prompts["other_words_after_as"]
    if (
        len(positives), len(other_far), len(interrupted_as_far), len(other_words)
    ) != (POSITIVE_N, OTHER_FAR_N, INTERRUPTED_AS_N, OTHER_AS_N):
        raise ValueError("prompt group counts do not match the preregistered 23/15/5/15 design")
    all_eval = positives + other_far + interrupted_as_far + other_words
    if len(set(all_eval)) != len(all_eval):
        raise ValueError("duplicate evaluation prompt")

    encoded = {
        "should_fire": [],
        "other_far": [],
        "interrupted_as_far": [],
        "other_words_after_as": [],
    }
    groups = (
        ("should_fire", positives, "Ġfar", "as_far"),
        ("other_far", other_far, "Ġfar", "not_as"),
        ("interrupted_as_far", interrupted_as_far, "Ġfar", "interrupted_as"),
    )
    for group, texts, expected_token, prefix_kind in groups:
        for text in texts:
            item = encode(tokenizer, text)
            before = tokenizer.convert_ids_to_tokens(item.ids[max(1, item.pos - 8):item.pos])
            previous = before[-1] if before else None
            if item.token != expected_token:
                raise ValueError(f"expected target token {expected_token!r}, got {item.token!r}: {text}")
            if item.pos <= 1:
                raise ValueError(f"target is at the start of the prompt: {text}")
            if prefix_kind == "as_far" and previous != "Ġas":
                raise ValueError(f"wrong prefix grouping ({previous!r}): {text}")
            if prefix_kind == "not_as" and previous == "Ġas":
                raise ValueError(f"unexpected immediate as-prefix: {text}")
            if prefix_kind == "interrupted_as" and (previous == "Ġas" or "Ġas" not in before[:-1]):
                raise ValueError(f"expected nearby but interrupted as-prefix: {text}")
            encoded[group].append(item)

    token_counts = {"Ġlong": 0, "Ġsoon": 0, "Ġwell": 0}
    for text in other_words:
        item = encode(tokenizer, text)
        previous = tokenizer.convert_ids_to_tokens(item.ids[item.pos - 1])
        if item.token not in token_counts or previous != "Ġas":
            raise ValueError(f"expected long/soon/well immediately after as: {text}")
        token_counts[item.token] += 1
        encoded["other_words_after_as"].append(item)
    if token_counts != {"Ġlong": 5, "Ġsoon": 5, "Ġwell": 5}:
        raise ValueError(f"expected five prompts per alternate token, got {token_counts}")

    sanity_text = (path.parent / prompts["sanity_prompt_file"]).read_text(encoding="utf-8").rstrip("\n")
    sanity = encode_custom(tokenizer, sanity_text)
    sanity_previous = tokenizer.convert_ids_to_tokens(sanity.ids[sanity.pos - 1])
    if sanity.token != "Ġfar" or sanity_previous != "Ġas":
        raise ValueError("sanity exemplar must target Ġfar after Ġas")
    source = prompts["sanity_source"]
    if source["atlas_revision"] != ATLAS_REVISION:
        raise ValueError("sanity exemplar atlas revision does not match the pinned revision")
    if source["rank"] != 0 or source["atlas_activation"] <= source["pos_q99"]:
        raise ValueError("sanity prompt metadata must identify rank 0 and an above-q99 atlas firing")
    return prompts, encoded, sanity


def auroc_by_neuron(positive: np.ndarray, control: np.ndarray) -> np.ndarray:
    """AUROC for each activation column; ties count as half a win."""
    p = positive[:, None, :]
    c = control[None, :, :]
    return ((p > c) + 0.5 * (p == c)).mean(axis=(0, 1))


def specificity_scores(positive: np.ndarray, far_control: np.ndarray, other_as: np.ndarray) -> np.ndarray:
    """The lower AUROC across the two control families, per neuron."""
    auc_far = auroc_by_neuron(positive, far_control)
    auc_other_as = auroc_by_neuron(positive, other_as)
    return np.minimum(auc_far, auc_other_as)


def stability_check(original, repeated, thresholds):
    """Check activation drift and strict-q99 classification in matching row order."""
    if original.shape != repeated.shape or original.shape[1] != len(thresholds):
        raise ValueError("stability arrays have inconsistent shapes")
    if (not np.isfinite(original).all() or not np.isfinite(repeated).all()
            or not np.isfinite(thresholds).all() or (thresholds <= 0).any()):
        raise ValueError("stability inputs must be finite with positive thresholds")
    drift = np.abs(original - repeated) / thresholds[None, :]
    flips = (original > thresholds[None, :]) != (repeated > thresholds[None, :])
    maximum, count = float(np.max(drift)), int(flips.sum())
    return {"max_relative_drift": maximum, "q99_classification_flips": count,
            "passed": bool(maximum <= 0.05 and count == 0)}


def bootstrap_gap(
    positive: np.ndarray,
    far_control: np.ndarray,
    other_as: np.ndarray,
    n_boot: int,
    rng: np.random.Generator,
):
    """Stratified prompt and random-neuron bootstrap; column zero is the target."""
    baseline_indices = np.arange(1, positive.shape[1])
    gaps = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        pos_idx = rng.integers(0, len(positive), size=len(positive))
        far_idx = rng.integers(0, len(far_control), size=len(far_control))
        as_idx = rng.integers(0, len(other_as), size=len(other_as))
        sampled_baseline = rng.choice(baseline_indices, size=len(baseline_indices), replace=True)
        scores = specificity_scores(positive[pos_idx], far_control[far_idx], other_as[as_idx])
        baseline_p95 = np.quantile(scores[sampled_baseline], 0.95)
        gaps[b] = scores[0] - baseline_p95
    lo, hi = np.quantile(gaps, [0.10, 0.90])
    return gaps, (float(lo), float(hi))


def evaluate(
    acts: np.ndarray,
    thresholds: np.ndarray,
    rng: np.random.Generator,
    neuron_ids: list[int],
    group_sizes=(POSITIVE_N, FAR_CONTROL_N, OTHER_AS_N),
    stability_ok=True,
):
    """Pure score/readout logic. Rows: 23 positives, 20 far-controls, 15 other-as, 1 sanity.

    Columns: target neuron, then 100 sampled layer-39 neurons.
    """
    if any(n < 10 for n in group_sizes):
        raise ValueError("each retained prompt group must have at least 10 rows")
    if acts.shape != (sum(group_sizes) + 1, BASELINE_N + 1):
        raise ValueError(f"unexpected activation matrix shape {acts.shape}")
    if thresholds.shape != (BASELINE_N + 1,) or len(neuron_ids) != BASELINE_N + 1:
        raise ValueError(f"unexpected threshold vector shape {thresholds.shape}")

    if not np.isfinite(acts).all() or not np.isfinite(thresholds).all() or (thresholds <= 0).any():
        raise ValueError("activations and positive q99 thresholds must be finite, with q99 > 0")
    pos_end = group_sizes[0]
    far_end = pos_end + group_sizes[1]
    other_as_end = far_end + group_sizes[2]
    positive_acts = acts[:pos_end]
    far_control_acts = acts[pos_end:far_end]
    other_as_acts = acts[far_end:other_as_end]
    positive_fire = positive_acts > thresholds[None, :]
    far_control_fire = far_control_acts > thresholds[None, :]
    other_as_fire = other_as_acts > thresholds[None, :]

    positive_rate = positive_fire.mean(axis=0)
    far_control_rate = far_control_fire.mean(axis=0)
    other_as_rate = other_as_fire.mean(axis=0)
    auc_far = auroc_by_neuron(positive_acts, far_control_acts)
    auc_other_as = auroc_by_neuron(positive_acts, other_as_acts)
    worst_auc = np.minimum(auc_far, auc_other_as)
    baseline_p95 = float(np.quantile(worst_auc[1:], 0.95))
    gap = float(worst_auc[0] - baseline_p95)
    bootstrap, interval = bootstrap_gap(positive_acts, far_control_acts, other_as_acts, BOOTSTRAP_N, rng)

    positive_count = int(positive_fire[:, 0].sum())
    far_control_below_count = int((~far_control_fire[:, 0]).sum())
    other_as_below_count = int((~other_as_fire[:, 0]).sum())
    sanity_act = float(acts[-1, 0])
    sanity_ok = sanity_act > thresholds[0]
    passed = (
        positive_count >= math.ceil(0.8 * group_sizes[0])
        and far_control_below_count >= math.ceil(0.8 * group_sizes[1])
        and other_as_below_count >= math.ceil(0.8 * group_sizes[2])
        and gap > 0
        and interval[0] > 0
    )
    if not stability_ok:
        outcome = "inconclusive"
        reason = "batch-order stability check failed"
    elif not sanity_ok:
        outcome = "inconclusive"
        reason = "rank-0 pipeline sanity exemplar did not exceed the target pos_q99"
    elif passed:
        outcome = "confirmed"
        reason = None
    else:
        outcome = "refuted"
        reason = "one or more preregistered pass criteria were not met"

    return {
        "outcome": outcome,
        "reason": reason,
        "summary": {
            "positive_above_q99": positive_count,
            "positive_total": group_sizes[0],
            "far_control_at_or_below_q99": far_control_below_count,
            "far_control_total": group_sizes[1],
            "other_as_at_or_below_q99": other_as_below_count,
            "other_as_total": group_sizes[2],
            "target_positive_above_rate": float(positive_rate[0]),
            "target_far_control_above_rate": float(far_control_rate[0]),
            "target_other_as_above_rate": float(other_as_rate[0]),
            "target_auc_vs_far_controls": float(auc_far[0]),
            "target_auc_vs_other_as": float(auc_other_as[0]),
            "target_worst_group_auc": float(worst_auc[0]),
            "random_neuron_worst_auc_p95": baseline_p95,
            "target_minus_random_p95_worst_auc_gap": gap,
            "gap_bootstrap_80pct_interval": list(interval),
            "bootstrap_replicates": BOOTSTRAP_N,
            "sanity_activation": sanity_act,
            "sanity_threshold": float(thresholds[0]),
            "sanity_passed": bool(sanity_ok),
        },
        "bootstrap_gaps": bootstrap.tolist(),
        "per_neuron": [
            {
                "neuron": f"L{LAYER}-N{neuron_ids[i]}",
                "pos_q99": float(thresholds[i]),
                "positive_above_rate": float(positive_rate[i]),
                "far_control_above_rate": float(far_control_rate[i]),
                "other_as_above_rate": float(other_as_rate[i]),
                "auc_vs_far_controls": float(auc_far[i]),
                "auc_vs_other_as": float(auc_other_as[i]),
                "worst_group_auc": float(worst_auc[i]),
            }
            for i in range(BASELINE_N + 1)
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="/vol/models/marin-32b-bf16")
    parser.add_argument("--output", required=True, help="write raw custom-run JSON here, not under results/")
    parser.add_argument("--overlap-report", required=True, help="reviewed report from screen_overlap.py")
    parser.add_argument("--authorization", required=True, help="JSON forecast and maintainer approval record")
    args = parser.parse_args()

    overlap = json.loads(Path(args.overlap_report).read_text(encoding="utf-8"))
    approval = json.loads(Path(args.authorization).read_text(encoding="utf-8"))
    if overlap["atlas_revision"] != ATLAS_REVISION or overlap["prompts_sha256"] != hashlib.sha256(PROMPTS_FILE.read_bytes()).hexdigest():
        raise ValueError("overlap report does not match the pinned atlas and frozen prompt file")
    if not approval.get("maintainer") or not approval.get("approval_url") or not approval.get("rationale"):
        raise ValueError("a documented maintainer, approval URL and forecast rationale are required")
    forecast = approval["forecast"]
    counts = overlap["retained"]
    if (not all(math.isfinite(float(forecast[k])) for k in
                ("positive_above", "far_below", "other_as_below", "gap_interval_low"))
            or not overlap["minimum_group_size_passed"]
            or forecast["positive_above"] < math.ceil(0.8 * counts["positive"])
            or forecast["positive_above"] > counts["positive"]
            or forecast["far_below"] < math.ceil(0.8 * counts["far_control"])
            or forecast["far_below"] > counts["far_control"]
            or forecast["other_as_below"] < math.ceil(0.8 * counts["other_as"])
            or forecast["other_as_below"] > counts["other_as"]
            or forecast["gap_interval_low"] <= 0):
        raise ValueError("overlap or approved forecast does not meet the GPU go/no-go")

    import torch
    import transformers
    from huggingface_hub import hf_hub_download

    from runner.model import BATCH, Marin, Row
    from runner.prompts import load_tokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("this custom test must run in the maintainer's GPU environment")
    if BATCH != 16:
        raise RuntimeError("the preregistered batch size is 16")
    prompts, encoded, sanity = load_and_validate_prompts(load_tokenizer())
    stats_path = hf_hub_download(
        repo_id=ATLAS_REPO,
        filename=ATLAS_STATS,
        repo_type="dataset",
        revision=ATLAS_REVISION,
    )
    model = Marin.load(args.model_dir, stats_path)
    _, model_encoded, model_sanity = load_and_validate_prompts(model.tok)
    for group in encoded:
        if any(a.ids != b.ids or a.pos != b.pos for a, b in zip(encoded[group], model_encoded[group])):
            raise RuntimeError("model-directory tokenizer differs from the pinned tokenizer")
    if model_sanity.ids != sanity.ids or model_sanity.pos != sanity.pos:
        raise RuntimeError("model-directory tokenizer differs on the sanity exemplar")

    seed = seed_for(REQUEST_ID)
    rng = np.random.default_rng(seed)
    baseline = random_neurons(rng, model.n_neurons, BASELINE_N, {TARGET})
    neurons = [TARGET, *baseline]
    reads = [(LAYER, neuron) for neuron in neurons]

    groups = ("should_fire", "other_far", "interrupted_as_far", "other_words_after_as")
    report_rows = overlap["prompts"]
    expected_ids = [f"{group}/{i:02d}" for group in groups for i in range(1, len(encoded[group]) + 1)]
    if [r["id"] for r in report_rows] != expected_ids:
        raise ValueError("overlap report does not enumerate the frozen prompts in order")
    kept = {g: [] for g in groups}
    for entry, (group, item) in zip(report_rows, ((g, p) for g in groups for p in encoded[g])):
        if entry["marked_text"] != item.text or entry["excluded"] != bool(entry["matching_exemplar_ranks"]):
            raise ValueError("overlap report text or exclusion is inconsistent")
        if not entry["excluded"]:
            kept[group].append(item)
    sizes = (len(kept["should_fire"]), len(kept["other_far"]) + len(kept["interrupted_as_far"]),
             len(kept["other_words_after_as"]))
    if list(sizes) != [counts["positive"], counts["far_control"], counts["other_as"]]:
        raise ValueError("overlap report retained counts do not match its rows")
    all_items = [p for group in groups for p in kept[group]] + [sanity]
    rows = [Row(item.ids, item.pos) for item in all_items]
    acts, _, _ = model.run(rows, reads=reads)
    shuffle_rng = np.random.default_rng(seed)
    order = shuffle_rng.permutation(len(rows))
    shuffled_acts, _, _ = model.run([rows[i] for i in order], reads=reads)
    restored_acts = np.empty_like(shuffled_acts)
    restored_acts[order] = shuffled_acts
    if not np.isfinite(restored_acts).all():
        raise ValueError("shuffled activations contain non-finite values")
    thresholds = np.asarray(
        [model.stats(LAYER, neuron)["pos_q99"] for neuron in neurons],
        dtype=np.float64,
    )

    recorded_q99 = float(prompts["sanity_source"]["pos_q99"])
    if not np.isclose(thresholds[0], recorded_q99, rtol=0, atol=1e-6):
        raise RuntimeError(f"pinned atlas q99 mismatch: prompt file={recorded_q99}, loaded={thresholds[0]}")
    if not np.isfinite(thresholds).all() or (thresholds <= 0).any():
        raise ValueError("positive q99 thresholds must be finite and greater than zero")
    stability = stability_check(acts, restored_acts, thresholds)
    stability_ok = stability["passed"]
    result = evaluate(acts, thresholds, rng, neurons, sizes, stability_ok)
    result.update(
        {
            "request_id": REQUEST_ID,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "seed": seed,
            "random_neurons": baseline,
            "model": {"repo": MODEL_REPO, "revision": MODEL_SHA, "dtype": "bfloat16"},
            "atlas": {"repo": ATLAS_REPO, "revision": ATLAS_REVISION, "stats_file": ATLAS_STATS},
            "sanity_source": prompts["sanity_source"],
            "overlap_report": overlap,
            "forecast_authorization": approval,
            "stability": {**stability, "shuffled_order": order.tolist()},
            "runtime": {
                "gpu": torch.cuda.get_device_name(),
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "python": platform.python_version(),
                "model_dir": args.model_dir,
            },
            "prompts": [
                {
                    "group": group,
                    "text": item.text,
                    "target_token": item.token,
                    "target_id": item.ids[item.pos],
                    "target_position": item.pos,
                    "activations": acts[i].tolist(),
                    "shuffled_activations": restored_acts[i].tolist(),
                }
                for i, (group, item) in enumerate(
                    [("as_far_positive", p) for p in kept["should_fire"]]
                    + [("other_far_control", p) for p in kept["other_far"]]
                    + [("interrupted_as_far_control", p) for p in kept["interrupted_as_far"]]
                    + [("other_word_after_as_control", p) for p in kept["other_words_after_as"]]
                    + [("pipeline_sanity", sanity)]
                )
            ],
            "neuron_order": neurons,
        }
    )
    output = Path(args.output)
    results_dir = Path(__file__).resolve().parents[2] / "results"
    if output.resolve().is_relative_to(results_dir.resolve()):
        raise ValueError("write raw output outside results/; a maintainer publishes the reviewed result")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"outcome": result["outcome"], "summary": result["summary"], "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
