"""Verify Task 54 historical inputs before loading the model.

Place beside precision_analysis.py and prepare_precision_study.py. No model
inference, network downloads by default, or repository writes are performed.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import unittest

import precision_analysis as analysis
import prepare_precision_study as prep

RESULT_COMMIT = '930b5494a5f9173503541c2537752b3c760ffe43'
RESULT_PATH = 'results/activation-sparsification-001.yaml'
RESULT_BLOB = '7f42c6463982e9af502a3727aedeca09daf9e28c'
HOOK_PATH = 'requests/activation-sparsification-001/sparsification.py'
HOOK_BLOB = 'b10e6272c1f8bfcc6656e61d6c1e14e1a71a8a0f'
REFERENCE_LOSSES = (
    (2693, 2.1721, 2.3445),
    (4691, 2.6209, 2.7338),
    (1175, 2.2596, 2.3857),
    (2955, 2.1912, 2.3527),
    (4497, 2.3780, 2.5189),
    (656, 1.5913, 1.6652),
    (2310, 2.1677, 2.1803),
    (3395, 2.2180, 2.3351),
)


def git_blob(raw):
    return hashlib.sha1(f'blob {len(raw)}\0'.encode('ascii') + raw).hexdigest()


def verified_blob(raw, expected):
    if git_blob(raw) != expected:
        raise ValueError('Git blob checksum mismatch')
    return hashlib.sha256(raw).hexdigest()


def git_read(repo, revision, path):
    return subprocess.check_output(['git', '-C', str(repo), 'show', f'{revision}:{path}'])


def reference_rows(data, original, new):
    if data.get('request') != 'activation-sparsification-001':
        raise ValueError('Wrong historical request')
    if data.get('model') != f'{prep.MODEL}@{prep.MODEL_REVISION} (bf16)':
        raise ValueError('Wrong historical model or dtype')
    published = data['per_prompt']
    ordered_ids = [r['doc_id'] for r in original['evaluation']]
    if len(ordered_ids) != 256 or len(set(ordered_ids)) != 256:
        raise ValueError('Wrong original evaluation size or duplicate IDs')
    if [r['doc_id'] for r in published] != ordered_ids:
        raise ValueError('Historical results and original manifest order differ')
    if ordered_ids != new['original_document_ids'][8:264]:
        raise ValueError('Original evaluation IDs differ from follow-up manifest')
    refs = original['evaluation'][:8]
    if tuple(r['doc_id'] for r in refs) != analysis.REFERENCE_IDS:
        raise ValueError('Wrong reference documents')
    actual = tuple((r['doc_id'], r['intact_loss'], r['magnitude_4992_loss']) for r in published[:8])
    if actual != REFERENCE_LOSSES:
        raise ValueError('Historical reference values differ from the pinned table')
    for row in refs:
        tokens = row['token_ids']
        if len(tokens) != 257 or tokens[0] != prep.BOS or any(type(t) is not int or not 0 <= t < prep.VOCAB for t in tokens):
            raise ValueError('Invalid historical reference token sequence')
    old = [[b, m] for _, b, m in actual]
    if not all(math.isfinite(x) and x >= 0 for pair in old for x in pair) or sum(b for b, _ in old) <= 0:
        raise ValueError('Invalid historical losses')
    return refs, old


def reproduce_original_and_screen(new, allow_download=False):
    """Use the same pinned metadata and selector as the prepared sample."""
    import duckdb
    from huggingface_hub import hf_hub_download

    def cached(name):
        return hf_hub_download(prep.DATASET, f'{prep.PREFIX}/summaries/{name}',
                               repo_type='dataset', revision=prep.REVISION,
                               local_files_only=not allow_download)

    with duckdb.connect() as db:
        rows = db.execute('SELECT doc_id, source_id FROM read_parquet(?)',
                          [cached('docs.parquet')]).fetchall()
        sources = {int(doc): source for doc, source in rows}
        prep.require(len(sources) == len(rows), 'Duplicate document metadata IDs')
        tokens = db.execute('''SELECT doc_id, list(pos ORDER BY pos, token_idx),
                    list(token_idx ORDER BY pos, token_idx), list(token_id ORDER BY pos, token_idx)
                    FROM read_parquet(?) WHERE pos BETWEEN 0 AND 256 GROUP BY doc_id''',
                            [cached('tokens.parquet')]).fetchall()
    counts, selected = prep.eligible(tokens, sources)
    original, calibration = prep.original_manifests(counts, selected)
    old = original['pilot'] + original['evaluation'] + calibration['calibration']
    pilot, evaluation, rejected = prep.new_sample(old, selected[296:])
    for key, actual in [('pilot', pilot), ('evaluation', evaluation), ('rejections', rejected),
                        ('counts', counts), ('original_document_ids', [r['doc_id'] for r in old])]:
        prep.require(new[key] == actual, f'Follow-up manifest reproduction mismatch: {key}')
    return original, calibration


def prepare_reference(repo, manifest, allow_download=False):
    """Return historical token windows and old losses only after provenance checks."""
    import yaml

    new = analysis.load_manifest(manifest)
    analysis.verified_clusters(new)
    raw = git_read(repo, RESULT_COMMIT, RESULT_PATH)
    source_sha256 = verified_blob(raw, RESULT_BLOB)
    hooks = git_read(repo, RESULT_COMMIT, HOOK_PATH)
    hook_sha256 = verified_blob(hooks, HOOK_BLOB)
    original, calibration = reproduce_original_and_screen(new, allow_download)
    refs, old_losses = reference_rows(yaml.safe_load(raw), original, new)
    reference_table = [{'doc_id': row['doc_id'], 'intact_loss': b, 'magnitude_4992_loss': m}
                       for row, (b, m) in zip(refs, old_losses)]
    return {'status': 'verified_inputs_only', 'source_commit': RESULT_COMMIT,
            'source_path': RESULT_PATH, 'source_git_blob_sha1': RESULT_BLOB,
            'source_sha256': source_sha256, 'hook_git_blob_sha1': HOOK_BLOB,
            'hook_sha256': hook_sha256,
            'reference_table_sha256': prep.digest(reference_table),
            'original_manifest_sha256': prep.digest(original),
            'original_calibration_sha256': prep.digest(calibration),
            'followup_manifest_sha256': analysis.MANIFEST_SHA,
            'reference_table': reference_table, 'reference_rows': refs,
            'old_losses': old_losses, 'model_inference': False}


class ReferenceTests(unittest.TestCase):
    def fixture(self):
        ids = list(analysis.REFERENCE_IDS) + list(range(10000, 10248))
        original = {'evaluation': [{'doc_id': d, 'token_ids': [prep.BOS] + [d] * 256} for d in ids]}
        new = {'original_document_ids': list(range(20000, 20008)) + ids + list(range(21000, 21032))}
        data = {'request': 'activation-sparsification-001', 'model': f'{prep.MODEL}@{prep.MODEL_REVISION} (bf16)',
                'per_prompt': [{'doc_id': d, 'intact_loss': b, 'magnitude_4992_loss': m} for d, b, m in REFERENCE_LOSSES] +
                [{'doc_id': d, 'intact_loss': 2., 'magnitude_4992_loss': 2.1} for d in ids[8:]]}
        return data, original, new

    def test_valid_reference(self):
        refs, old = reference_rows(*self.fixture())
        self.assertEqual(tuple(r['doc_id'] for r in refs), analysis.REFERENCE_IDS)
        self.assertEqual(old[4], [2.378, 2.5189])
        self.assertTrue(analysis.historical_gate(analysis.REFERENCE_IDS, old, old)['passed'])

    def test_wrong_revision(self):
        data, original, new = self.fixture()
        data['model'] = 'another revision'
        with self.assertRaises(ValueError):
            reference_rows(data, original, new)

    def test_tampered_loss(self):
        data, original, new = self.fixture()
        data['per_prompt'][0]['intact_loss'] += .001
        with self.assertRaises(ValueError):
            reference_rows(data, original, new)

    def test_wrong_order(self):
        data, original, new = self.fixture()
        data['per_prompt'][0], data['per_prompt'][1] = data['per_prompt'][1], data['per_prompt'][0]
        with self.assertRaises(ValueError):
            reference_rows(data, original, new)

    def test_wrong_token(self):
        data, original, new = self.fixture()
        original['evaluation'][0]['token_ids'][0] = 0
        with self.assertRaises(ValueError):
            reference_rows(data, original, new)

    def test_blob(self):
        raw = b'hello\n'
        self.assertEqual(git_blob(raw), 'ce013625030ba8dba906f756967f9e9ca394464a')
        self.assertEqual(verified_blob(raw, git_blob(raw)), hashlib.sha256(raw).hexdigest())
        with self.assertRaises(ValueError):
            verified_blob(raw + b'x', git_blob(raw))

    def test_historical_failure(self):
        _, old = reference_rows(*self.fixture())
        new = [pair.copy() for pair in old]
        new[0][1] += .0004 * (sum(b for b, _ in old) / len(old))
        result = analysis.historical_gate(analysis.REFERENCE_IDS, old, new)
        self.assertFalse(result['passed'])
        self.assertAlmostEqual(result['maximum_pp'], .04)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path)
    parser.add_argument('--manifest', type=Path, default=Path(__file__).with_name('precision_study_manifest_proposed.json'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--allow-download', action='store_true')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(ReferenceTests)
        return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
    if args.repo is None or args.output is None:
        parser.error('--repo and --output are required for input preparation')
    if args.output.exists():
        parser.error('Output already exists')
    out = prepare_reference(args.repo, args.manifest, args.allow_download)
    with args.output.open('xb') as f:
        f.write(prep.payload(out))
    print(json.dumps({k: v for k, v in out.items() if k not in ('reference_rows', 'old_losses', 'reference_table')}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
