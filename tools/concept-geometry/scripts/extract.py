"""Extract per-layer mean-pooled residuals (and, for MoE models, per-layer routed-expert fractions) for a dataset.

    .venv/bin/python scripts/extract.py --model <mlx model> --data <units.jsonl> --out runs/<name> [--moe] [--max-tokens 512]

Input JSONL: one unit per line with at least "id" and "text" (other fields are copied to meta.jsonl).
Output: runs/<name>/resid.npy (N, n_layers, d_model) float16, meta.jsonl (input order), manifest.json;
with --moe also route_frac.npy (N, n_layers, n_experts) float16 = share of tokens routed to each expert (sums to top-k per layer).
Texts are encoded raw (no chat template), as in the pilot.

M2 instrument (protocol M2-music): `--prefix bos` prepends the tokenizer's BOS token (or a newline token if it has none)
and pools content tokens only; `--sink-check 200` runs the automatic sink check (concept_geometry.sink) on 200 random
units first and, if it fails, excludes the offending position classes from pooling (reported in the manifest).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--moe", action="store_true")
    ap.add_argument("--adapter", default=None, help="LoRA adapter directory (e.g. from scripts/dpo_lora.py)")
    ap.add_argument("--skip-first", type=int, default=0,
                    help="exclude the first N positions from mean pooling (attention-sink tokens; see scripts/diag_sink.py)")
    ap.add_argument("--prefix", choices=["none", "bos"], default="none",
                    help="bos: prepend BOS (newline if the tokenizer has none); the prefix is never pooled")
    ap.add_argument("--sink-check", type=int, default=0, help="run the sink check on N random units before extracting")
    a = ap.parse_args()

    import random

    import mlx.core as mx
    from mlx_lm import load

    from concept_geometry.instrument.mlx_capture import Capture, verify_identical

    rows = [json.loads(l) for l in open(a.data)]
    model, tok = load(a.model, adapter_path=a.adapter, tokenizer_config={"trust_remote_code": True})
    cap = Capture(model)
    n_moe = 0
    if a.moe:
        from concept_geometry.instrument.mlx_moe import patch_moe
        n_moe = patch_moe(cap)
    diff = verify_identical(model, tok)
    nL = cap.n_layers
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    prefix, prefix_kind = [], "none"
    if a.prefix == "bos":
        bos = getattr(tok, "bos_token_id", None)
        prefix, prefix_kind = ([int(bos)], "bos") if bos is not None else (tok.encode("\n", add_special_tokens=False)[-1:], "newline")
    P = len(prefix)

    def content_ids(text):
        return tok.encode(text, add_special_tokens=False)[: a.max_tokens - P]

    sink_report, excluded = None, set()
    if a.sink_check:
        from concept_geometry.sink import sink_check
        norms, sids = [], []
        for r in random.Random(0).sample(rows, min(a.sink_check, len(rows))):
            c = content_ids(r["text"])
            cap.state.data = {}
            cap.state.record_layers = set(range(nL))
            model(mx.array([prefix + c]))
            N = mx.stack([mx.linalg.norm(cap.data[L]["resid"][0][P:].astype(mx.float32), axis=-1) for L in range(nL)])
            mx.eval(N)
            norms.append(np.array(N))
            sids.append(c)
            cap.state.data, cap.state.record_layers = {}, set()
        rep = sink_check(norms, sids)
        sink_report = rep.__dict__
        excluded = set(rep.excluded)
        print(f"sink check: max rate before {max(rep.rate_before):.3f}, after {max(rep.rate_after):.3f}, "
              f"excluded {rep.excluded}, passed {rep.passed}", flush=True)
        if not rep.passed:
            raise SystemExit("sink check failed after the remedy; see protocol (stop and report)")

    from concept_geometry.sink import keep_mask

    resid = None
    route = None
    t0 = time.time()
    for i, r in enumerate(rows):
        c = content_ids(r["text"])
        ids = prefix + c
        cap.state.data = {}
        cap.state.record_layers = set(range(nL))
        if n_moe:
            cap.state.record_moe = set(range(nL))
        model(mx.array([ids]))
        k = a.skip_first if len(c) > a.skip_first else 0
        keep = keep_mask(c, excluded)
        keep[:k] = False
        if not keep.any():
            keep[:] = True
        sel = mx.array(np.nonzero(keep)[0] + P)
        R = mx.stack([cap.data[L]["resid"][0][sel].astype(mx.float32).mean(0) for L in range(nL)])
        mx.eval(R)
        if resid is None:
            resid = np.zeros((len(rows), nL, R.shape[-1]), dtype=np.float16)
        resid[i] = np.array(R)
        if n_moe:
            fr = []
            for L in range(nL):
                m = cap.data[L].get("moe")
                if m is None:
                    fr.append(None)
                    continue
                n_exp = int(model_experts(model, L))
                fr.append(mx.zeros((n_exp,)).at[m["inds"][0].reshape(-1)].add(1.0) / len(ids))
            if route is None:
                n_exp = max(int(f.shape[0]) for f in fr if f is not None)
                route = np.zeros((len(rows), nL, n_exp), dtype=np.float16)
            for L, f in enumerate(fr):
                if f is not None:
                    mx.eval(f)
                    route[i, L, : f.shape[0]] = np.array(f)
        cap.state.data, cap.state.record_layers, cap.state.record_moe = {}, set(), set()
        if (i + 1) % 200 == 0 or i == len(rows) - 1:
            el = time.time() - t0
            print(f"  {i + 1}/{len(rows)}  {el / (i + 1):.3f}s/unit", flush=True)
    np.save(out / "resid.npy", resid)
    if route is not None:
        np.save(out / "route_frac.npy", route)
    with (out / "meta.jsonl").open("w") as f:
        for r in rows:
            f.write(json.dumps({k: v for k, v in r.items() if k != "text"}) + "\n")
    manifest = {"model": a.model, "adapter": a.adapter, "skip_first": a.skip_first, "prefix": prefix_kind,
                "prefix_ids": prefix, "sink_check": sink_report, "data": a.data, "data_sha256": hashlib.sha256(Path(a.data).read_bytes()).hexdigest(),
                "n_units": len(rows), "n_layers": nL, "d_model": int(resid.shape[-1]), "max_tokens": a.max_tokens,
                "moe_blocks_patched": n_moe, "capture_max_logit_diff": diff, "seconds": round(time.time() - t0, 1)}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest, indent=1))


def model_experts(model, L):
    from concept_geometry.instrument.mlx_capture import layers_of
    return layers_of(model)[L].mlp.gate.weight.shape[0]


if __name__ == "__main__":
    main()
