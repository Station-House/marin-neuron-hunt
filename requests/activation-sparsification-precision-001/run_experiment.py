"""Task 54 execution coordinator. Requires maintainer-authorized H200 allocation."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import types
import unittest

import numpy as np
import torch
import precision_analysis as a
import historical_reference as h
import prepare_precision_study as p

ROOT = Path(__file__).resolve().parent
WIDTH, LAYERS, MAX_FORWARDS = 27648, 64, 6248
CONDITIONS = ('baseline', 'magnitude_4992', 'random_4992_48', 'random_4992_49', 'random_4992_50')


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, allow_nan=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def ensure_time(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError('Execution deadline reached')


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def load_hooks(repo):
    # Execute only the repository source whose Git blob was pinned in PR 266.
    raw = h.git_read(repo, h.RESULT_COMMIT, h.HOOK_PATH)
    h.verified_blob(raw, h.HOOK_BLOB)
    mod = types.ModuleType('pinned_sparsification')
    exec(compile(raw, h.HOOK_PATH, 'exec'), mod.__dict__)
    return mod


def reference_score(logits, ids):
    """Independent float64 log-sum-exp loss, chunked to bound temporary memory."""
    parts = []
    for start in range(0, ids.shape[1] - 1, 16):
        end = min(start + 16, ids.shape[1] - 1)
        z = logits[:, start:end].double()
        target = ids[:, start + 1:end + 1, None]
        parts.append(torch.logsumexp(z, dim=-1) - z.gather(-1, target).squeeze(-1))
    losses = torch.cat(parts, dim=-1)
    return {w: float(losses[:, n:].mean().item()) for w, n in zip(a.WINDOWS, (0, 16, 32))}


class Runner:
    def __init__(self, model, hooks, device, deadline, log, width=WIDTH, layers=LAYERS):
        self.model, self.hooks, self.device, self.deadline = model, hooks, device, deadline
        self.log, self.width, self.layers = log, width, layers
        self.count = 0

    @torch.inference_mode()
    def document(self, row, mode):
        ids = torch.tensor([row['token_ids']], dtype=torch.long, device=self.device)
        doc = row['doc_id']
        require(mode in ('historical', 'pilot', 'evaluation'), 'Unknown split')
        result = {'doc_id': doc, 'conditions': {}, 'integrity': {}, 'diagnostics': [], 'status': 'running'}
        self.log(mode, result)
        def forward(k=None, method=None, seed=None):
            ensure_time(self.deadline)
            require(self.count < MAX_FORWARDS, 'Forward budget exceeded')
            self.count += 1
            report = None
            if k is None:
                z = self.model(input_ids=ids, use_cache=False).logits
            else:
                with self.hooks.mask_mlp(self.model.model.layers, k, method, doc_ids=[doc], seed=seed,
                                         thorough=mode != 'evaluation', expected_positions=tuple(ids.shape)) as report:
                    z = self.model(input_ids=ids, use_cache=False).logits
                require(report == {'layers': self.layers, 'positions': self.layers * ids.numel()}, 'Incorrect hook coverage')
            if self.device.type == 'cuda':
                torch.cuda.synchronize(self.device)
            require(bool(torch.isfinite(z).all()), 'Nonfinite logits')
            ensure_time(self.deadline)
            return z, report
        def record(name, z, baseline, report=None, ref=False):
            metrics = {k: float(v.item()) for k, v in self.hooks.score(z, ids, baseline).items()}
            require(all(math.isfinite(v) for v in metrics.values()), 'Nonfinite metrics')
            require(all(metrics[w] >= 0 for w in a.WINDOWS), 'Negative loss')
            require(0 <= metrics['agreement'] <= 1, 'Invalid agreement')
            result['conditions'][name] = metrics
            if report is not None:
                result['integrity'][name] = report
            if ref:
                result.setdefault('float64', {})[name] = reference_score(z, ids)
            self.log(mode, result)
        try:
            base, _ = forward()
            record('baseline', base, base, ref=mode == 'pilot')
            if mode != 'historical':
                z, report = forward(self.width, 'magnitude')
                if not torch.equal(z, base):
                    diag = {'initial_max_abs_difference': float((z.float() - base.float()).abs().max().item())}
                    result['diagnostics'].append(diag)
                    self.log(mode, result)
                    require(mode == 'pilot', 'Full-retention identity failure in evaluation')
                    del z
                    repeat_base, _ = forward()
                    z, report = forward(self.width, 'magnitude')
                    diag.update(intact_repeat_exact=torch.equal(repeat_base, base),
                                repeat_identity_exact=torch.equal(z, repeat_base),
                                repeat_max_abs_difference=float((z.float()-repeat_base.float()).abs().max().item()))
                    self.log(mode, result)
                    require(diag['intact_repeat_exact'] and diag['repeat_identity_exact'], 'Unresolved pilot identity failure')
                    del repeat_base
                record('full_retention', z, base, report)
                del z
            z, report = forward(4992, 'magnitude')
            record('magnitude_4992', z, base, report, mode == 'pilot')
            del z
            if mode != 'historical':
                for seed in a.SEEDS:
                    z, report = forward(4992, 'random', seed)
                    record(f'random_4992_{seed}', z, base, report)
                    del z
            if mode == 'pilot':
                z, report = forward(1382, 'random', 48)
                record('random_1382_48', z, base, report)
                del z
                repeat_base, _ = forward()
                record('repeat_baseline', repeat_base, repeat_base, ref=True)
                z, report = forward(4992, 'magnitude')
                record('repeat_magnitude_4992', z, repeat_base, report, ref=True)
                del z, repeat_base
            result['status'] = 'complete'
            self.log(mode, result)
            return result
        except Exception as exc:
            result.update(status='invalid', error=str(exc))
            self.log(mode, result)
            raise


def pilot_gates(rows):
    require(len(rows) == 8 and all(r['status'] == 'complete' for r in rows), 'Incomplete pilot')
    def array(names, key):
        return np.array([[[r[key][name][w] for name in names] for r in rows] for w in a.WINDOWS], dtype=np.float64)
    original = array(CONDITIONS[:2], 'conditions')
    repeated = array(('repeat_baseline', 'repeat_magnitude_4992'), 'conditions')
    ref_original = array(CONDITIONS[:2], 'float64')
    ref_repeated = array(('repeat_baseline', 'repeat_magnitude_4992'), 'float64')
    return {'numerical': a.numerical_gate(original, repeated, ref_original, ref_repeated),
            'variance': a.pilot_variance(original[0,:,0], original[0,:,1]),
            'positive': a.positive_control(original[0,:,0], [r['conditions']['random_1382_48']['loss'] for r in rows])}


def complete_analysis(manifest, rows):
    require(len(rows) == a.N and [r['doc_id'] for r in rows] == [r['doc_id'] for r in manifest['evaluation']], 'Wrong evaluation order or size')
    require(all(r['status'] == 'complete' and set(r['conditions']) == set(CONDITIONS) | {'full_retention'} for r in rows), 'Invalid or incomplete evaluation')
    arrays = {w: [[r['conditions'][name][w] for name in CONDITIONS] for r in rows] for w in a.WINDOWS}
    out = a.analyze_arrays(manifest, arrays)
    out['descriptive'] = {name: {key: float(np.mean([r['conditions'][name][key] for r in rows])) for key in (*a.WINDOWS, 'kl', 'agreement')} for name in (*CONDITIONS, 'full_retention')}
    out['top1_meets_95_percent'] = out['descriptive']['magnitude_4992']['agreement'] >= .95
    out['historical_comparison'] = {'relative_loss_percent': 5.0853, 'loss_bounds': [4.629, 5.583], 'normalized_gap_pp': 689.9854, 'gap_bounds': [666.6806, 714.2479]}
    return out


def run(args):
    start = time.monotonic()
    deadline = start + args.max_seconds
    require(0 < args.max_seconds <= 7200, 'Invalid allocation limit')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    info = {'status': 'running', 'primary_verdict': None, 'forward_count': 0, 'model': p.MODEL, 'revision': p.MODEL_REVISION,
            'code_sha256': {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in ROOT.iterdir() if f.suffix in ('.py', '.md')}}
    path = args.output_dir / 'run.json'
    write_json(path, info)
    runner = None
    try:
        require(hashlib.sha256((ROOT/'DESIGN.md').read_bytes()).hexdigest() == a.DESIGN_SHA, 'Design checksum mismatch')
        manifest = a.load_manifest(args.manifest)
        info['manifest_sha256'] = a.MANIFEST_SHA
        # Run the independent statistical reference and boundary tests before inference.
        suite = unittest.defaultTestLoader.loadTestsFromNames(['test_precision_analysis', 'historical_reference.ReferenceTests', 'test_runner'])
        with (args.output_dir/'cpu_tests.txt').open('w', encoding='utf-8') as log:
            require(unittest.TextTestRunner(stream=log, verbosity=2).run(suite).wasSuccessful(), 'CPU tests failed')
        ref = h.prepare_reference(args.repo, args.manifest, args.allow_download)
        write_json(args.output_dir/'historical_inputs.json', ref)
        hooks = load_hooks(args.repo)
        ensure_time(deadline)
        require(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'BF16 CUDA required')
        require(torch.cuda.device_count() == 1 and 'H200' in torch.cuda.get_device_name(0), 'One visible H200 required')
        import transformers
        device = torch.device('cuda:0')
        info.update(torch=str(torch.__version__), transformers=transformers.__version__, numpy=np.__version__, cuda=torch.version.cuda,
                    gpu=torch.cuda.get_device_name(0), attention_backend='sdpa', dtype='bfloat16',
                    deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                    sdpa_flash=torch.backends.cuda.flash_sdp_enabled(), sdpa_math=torch.backends.cuda.math_sdp_enabled(),
                    sdpa_mem_efficient=torch.backends.cuda.mem_efficient_sdp_enabled(),
                    tf32_matmul=torch.backends.cuda.matmul.allow_tf32)
        try:
            info['driver'] = subprocess.check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'], text=True).strip()
        except (OSError, subprocess.CalledProcessError):
            info['driver'] = None
        info['historical_environment'] = {'gpu':'NVIDIA H200','dtype':'bfloat16','other_settings':'not independently recovered'}
        write_json(path, info)
        load_start = time.monotonic()
        model = transformers.AutoModelForCausalLM.from_pretrained(p.MODEL, revision=p.MODEL_REVISION, dtype=torch.bfloat16,
                                                                  device_map={'': 0}, attn_implementation='sdpa').eval()
        require(len(model.model.layers) == LAYERS and all(l.mlp.down_proj.in_features == WIDTH for l in model.model.layers), 'Wrong architecture')
        require(all(x.device == device and x.dtype == torch.bfloat16 for x in model.parameters()), 'Wrong device or dtype')
        require(getattr(model.config, '_commit_hash', None) == p.MODEL_REVISION, 'Model revision not verified')
        info['load_seconds'] = time.monotonic() - load_start
        def log(split, row):
            folder = args.output_dir / split
            folder.mkdir(exist_ok=True)
            write_json(folder / f"{row['doc_id']}.json", row)
        runner = Runner(model, hooks, device, deadline, log)
        ref_start = time.monotonic()
        history = [runner.document(r, 'historical') for r in ref['reference_rows']]
        info['historical_seconds'] = time.monotonic() - ref_start
        info['historical_gate'] = a.historical_gate([r['doc_id'] for r in history], ref['old_losses'], [[r['conditions'][n]['loss'] for n in CONDITIONS[:2]] for r in history])
        write_json(path, info)
        require(info['historical_gate']['passed'], 'Historical reference gate failed')
        pilot_start = time.monotonic()
        pilot = [runner.document(r, 'pilot') for r in manifest['pilot']]
        info['pilot_gates'] = pilot_gates(pilot)
        info['pilot_seconds'] = time.monotonic() - pilot_start
        info['projected_evaluation_seconds'] = info['pilot_seconds'] * 128 * 1.25
        info['available_evaluation_seconds'] = min(5400, deadline - time.monotonic())
        write_json(path, info)
        require(all(g['passed'] for g in info['pilot_gates'].values()), 'Pilot gate failed')
        require(info['projected_evaluation_seconds'] <= info['available_evaluation_seconds'], 'Runtime projection failed')
        eval_start = time.monotonic()
        runner.deadline = min(deadline, eval_start + 5400)
        rows = []
        for row in manifest['evaluation']:
            rows.append(runner.document(row, 'evaluation'))
            info['completed_evaluation_documents'] = len(rows)
            write_json(path, info)
        ensure_time(runner.deadline)
        info['evaluation_seconds'] = time.monotonic() - eval_start
        report = complete_analysis(manifest, rows)
        ensure_time(deadline)
        write_json(args.output_dir/'analysis.json', report)
        info.update(status='complete', primary_verdict=report['windows']['loss']['document_bootstrap']['verdict'])
    except Exception as exc:
        info.update(status='invalid', error=str(exc), primary_verdict=None)
        raise
    finally:
        info['forward_count'] = runner.count if runner else 0
        info['elapsed_seconds'] = time.monotonic() - start
        if torch.cuda.is_available():
            info['peak_allocated_bytes'] = torch.cuda.max_memory_allocated(0)
            info['peak_reserved_bytes'] = torch.cuda.max_memory_reserved(0)
        write_json(path, info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, default=ROOT/'precision_study_manifest_proposed.json')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--max-seconds', type=int, default=7200)
    parser.add_argument('--allow-download', action='store_true')
    parser.add_argument('--maintainer-approved', action='store_true', help='Only set after explicit compute authorization')
    args = parser.parse_args()
    if not args.maintainer_approved:
        parser.error('Explicit maintainer authorization required before running')
    run(args)


if __name__ == '__main__':
    main()
