"""Prepare a proposed independent sample for Marin activation sparsification, task 54.

No model loading or inference. The original manifests must reproduce exactly.
Only cached atlas summaries are used unless --allow-download is specified.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

DATASET = 'Station-house/marin-32b-neuron-atlas'
REVISION = '6402b9eb747e285b2809d0c51a1b1b8bc2da27a8'
PREFIX = 'pilot/fineweb-10m-sparse'
MODEL = 'marin-community/marin-32b-base'
MODEL_REVISION = 'f19b346615212ff9a6d92c10861a9cdb100cbf97'
ORIGINAL_EVAL_SHA = '0f5d724d8720b92abaf5ddf7a682cd897c6b9ee6c4626f62357b6a1cd5cfe3a7'
ORIGINAL_CAL_SHA = 'b0c9eb6415770ee2f11f4422d3ff2934895cca213e4aa6b7c58ba6f93ba25d12'
SEED, BOS, VOCAB, LENGTH = 48, 128000, 128256, 257
PILOT_N, EVAL_N = 8, 1024


def require(ok, message):
    if not ok:
        raise ValueError(message)


def payload(data):
    return (json.dumps(data, indent=2, ensure_ascii=True, allow_nan=False) + '\n').encode('utf-8')


def digest(data):
    return hashlib.sha256(payload(data)).hexdigest()


def eligible(rows, sources):
    # Reproduce the selection rules and order in request 001.
    ordered = sorted(rows, key=lambda r: (hashlib.sha256(
        f'{SEED}:{int(r[0])}'.encode('ascii')).digest(), int(r[0])))
    seen_ids, seen_sources, seen_sequences = set(), set(), set()
    counts = {'documents': len(rows), 'invalid_window': 0,
              'duplicate_source': 0, 'duplicate_prefix': 0, 'eligible_unique': 0}
    selected = []
    for doc, positions, indices, ids in ordered:
        doc = int(doc)
        require(doc not in seen_ids and doc in sources, f'Unexpected or repeated document ID: {doc}')
        seen_ids.add(doc)
        if (positions != list(range(LENGTH)) or len(indices) != LENGTH
                or any(i is None for i in indices)
                or any(b != a + 1 for a, b in zip(indices, indices[1:]))
                or len(ids) != LENGTH or ids[0] != BOS
                or any(i is None or not 0 <= i < VOCAB for i in ids)):
            counts['invalid_window'] += 1
            continue
        source, seq = sources[doc], tuple(ids)
        if source is not None and source != '' and source in seen_sources:
            counts['duplicate_source'] += 1
            continue
        if seq in seen_sequences:
            counts['duplicate_prefix'] += 1
            continue
        if source is not None and source != '':
            seen_sources.add(source)
        seen_sequences.add(seq)
        counts['eligible_unique'] += 1
        selected.append({'doc_id': doc, 'source_id': source,
                         'start_token_idx': int(indices[0]), 'token_ids': list(seq)})
    require(seen_ids == set(sources), 'Document and token metadata do not agree')
    return counts, selected


def original_manifests(counts, selected):
    require(len(selected) >= 296, 'Insufficient original documents')
    metadata = {'task': 'task #48', 'dataset': DATASET, 'dataset_revision': REVISION,
                'prefix': PREFIX, 'model': MODEL, 'model_revision': MODEL_REVISION,
                'selection_seed': SEED, 'selection_order': 'SHA-256 of seed:doc_id, ascending'}
    evaluation = {**metadata, 'token_positions': [0, LENGTH - 1], 'bos_token_id': BOS,
                  'scored_tokens_per_passage': LENGTH - 1, 'counts': counts,
                  'pilot': selected[:8], 'evaluation': selected[8:264]}
    calibration = {**metadata, 'eligible_entries_one_based': [265, 296],
                   'token_positions': [0, LENGTH - 1], 'bos_token_id': BOS,
                   'evaluation_manifest_sha256': ORIGINAL_EVAL_SHA,
                   'counts': counts, 'calibration': selected[264:296]}
    require(digest(evaluation) == ORIGINAL_EVAL_SHA,
            f'Original evaluation manifest checksum mismatch: {digest(evaluation)}')
    require(digest(calibration) == ORIGINAL_CAL_SHA,
            f'Original calibration manifest checksum mismatch: {digest(calibration)}')
    for key in ('doc_id', 'source_id', 'start_token_idx'):
        values = [r[key] for r in selected[:296]]
        require(all(v is not None and v != '' for v in values) and len(set(values)) == 296,
                f'Invalid original {key}')
    return evaluation, calibration


def shingles(ids):
    # Exclude BOS; compare contiguous five-token sets, not token counts.
    return set(zip(*(ids[1 + i:] for i in range(5))))


class DuplicateIndex:
    def __init__(self):
        self.postings = defaultdict(list)
        self.sizes = {}

    def add(self, doc, grams):
        require(doc not in self.sizes and grams, 'Invalid duplicate index entry')
        self.sizes[doc] = len(grams)
        for gram in grams:
            self.postings[gram].append(doc)

    def match(self, grams):
        require(bool(grams), 'Empty shingle set')
        shared = Counter(doc for gram in grams for doc in self.postings.get(gram, ()))
        hits = [(doc, inter / (len(grams) + self.sizes[doc] - inter))
                for doc, inter in shared.items()
                if 5 * inter >= 4 * (len(grams) + self.sizes[doc] - inter)]
        return min(hits, key=lambda x: (-x[1], x[0])) if hits else None


def new_sample(original, candidates, pilot_n=PILOT_N, eval_n=EVAL_N):
    require(pilot_n > 0 and eval_n > 0, 'Invalid sample size')
    idx = DuplicateIndex()
    docs, sources, prefixes, starts = set(), set(), set(), set()
    accepted, rejected = [], []

    def add(row):
        doc = row['doc_id']
        docs.add(doc)
        sources.add(row['source_id'])
        prefixes.add(tuple(row['token_ids']))
        starts.add(row['start_token_idx'])
        idx.add(doc, shingles(row['token_ids']))

    for row in original:
        add(row)
    for row in candidates:
        doc, source = row['doc_id'], row['source_id']
        seq = tuple(row['token_ids'])
        reason = None
        if source is None or source == '':
            reason = 'missing_source_id'
        elif doc in docs or source in sources or seq in prefixes or row['start_token_idx'] in starts:
            reason = 'identity_or_exact_prefix_overlap'
        else:
            hit = idx.match(shingles(seq))
            if hit:
                rejected.append({'doc_id': doc, 'reason': 'near_duplicate_prefix',
                                 'matched_doc_id': hit[0], 'jaccard': hit[1]})
                continue
        if reason:
            rejected.append({'doc_id': doc, 'reason': reason})
            continue
        add(row)
        accepted.append(row)
        if len(accepted) == pilot_n + eval_n:
            break
    require(len(accepted) == pilot_n + eval_n, 'Insufficient disjoint screened documents')
    return accepted[:pilot_n], accepted[pilot_n:], rejected


def prepare(args):
    require(not args.output.exists(), f'Output already exists: {args.output}')
    import duckdb
    from huggingface_hub import hf_hub_download

    def cached(name):
        path = hf_hub_download(DATASET, f'{PREFIX}/summaries/{name}', repo_type='dataset',
                               revision=REVISION, local_files_only=not args.allow_download)
        print('Reading', name, flush=True)
        return path

    docs_path, tokens_path = cached('docs.parquet'), cached('tokens.parquet')
    with duckdb.connect() as db:
        metadata = db.execute('SELECT doc_id, source_id FROM read_parquet(?)', [docs_path]).fetchall()
        sources = {int(doc): source for doc, source in metadata}
        require(len(sources) == len(metadata), 'Duplicate document metadata IDs')
        rows = db.execute('''SELECT doc_id, list(pos ORDER BY pos, token_idx),
                                    list(token_idx ORDER BY pos, token_idx),
                                    list(token_id ORDER BY pos, token_idx)
                             FROM read_parquet(?) WHERE pos BETWEEN 0 AND 256
                             GROUP BY doc_id''', [tokens_path]).fetchall()
    counts, selected = eligible(rows, sources)
    ev, cal = original_manifests(counts, selected)
    original = ev['pilot'] + ev['evaluation'] + cal['calibration']
    print('Verified both original manifest hashes; 296 original documents excluded.', flush=True)
    pilot, evaluation, rejected = new_sample(original, selected[296:])
    out = {'task': 'task #54', 'task_link': 'task:18c7b14c',
           'status': 'proposed_pending_design_review', 'dataset': DATASET,
           'dataset_revision': REVISION, 'prefix': PREFIX, 'model': MODEL,
           'model_revision': MODEL_REVISION, 'selection_seed': SEED,
           'selection_order': 'Continue original SHA-256 order after first 296 eligible documents',
           'near_duplicate_rule': 'Set Jaccard of contiguous five-token shingles, excluding BOS; reject >= 0.8 against any original or accepted prefix',
           'original_eval_manifest_sha256': ORIGINAL_EVAL_SHA,
           'original_calibration_manifest_sha256': ORIGINAL_CAL_SHA,
           'original_document_ids': [r['doc_id'] for r in original],
           'token_positions': [0, 256], 'bos_token_id': BOS,
           'scored_tokens_per_passage': 256, 'counts': counts,
           'rejections': rejected, 'pilot': pilot, 'evaluation': evaluation,
           'model_inference': False}
    with args.output.open('xb') as f:
        f.write(payload(out))
    print(json.dumps({'original_documents_excluded': len(original),
                      'pilot_documents': len(pilot), 'evaluation_documents': len(evaluation),
                      'scored_evaluation_tokens': len(evaluation) * 256,
                      'rejections': dict(Counter(r['reason'] for r in rejected)),
                      'manifest_sha256': digest(out), 'output': str(args.output.resolve()),
                      'model_inference': False}, indent=2))


def self_test():
    def row(doc, offset, source=None, ids=None):
        return {'doc_id': doc, 'source_id': str(doc) if source is None else source,
                'start_token_idx': doc * 2048, 'token_ids': ids or [BOS] + list(range(offset, offset + 256))}
    old = row(1, 1000)
    near = row(2, 1001)  # shifted by one token
    first = row(3, 3000)
    first_near = row(4, 3002)
    second = row(5, 5000)
    p, e, rejected = new_sample([old], [near, first, first_near, second], 1, 1)
    assert [r['doc_id'] for r in p + e] == [3, 5]
    assert [r['doc_id'] for r in rejected] == [2, 4]
    # Exact threshold: eight shared of ten union is excluded.
    idx = DuplicateIndex()
    idx.add(1, set(range(9)))
    assert idx.match(set(range(1, 10))) == (1, .8)
    assert idx.match(set(range(2, 11))) is None
    # Exact source reuse with otherwise distinct text is excluded.
    p, e, rejected = new_sample([old], [row(2, 2000, '1'), first, second], 1, 1)
    assert rejected[0]['reason'] == 'identity_or_exact_prefix_overlap'
    # An insufficient sample must fail closed.
    try:
        new_sample([old], [near, first], 1, 1)
    except ValueError:
        pass
    else:
        raise AssertionError('Insufficient sample accepted')
    # Original hash verification must reject fabricated manifests.
    try:
        original_manifests({}, [row(i, i * 300) for i in range(296)])
    except ValueError as exc:
        assert 'checksum mismatch' in str(exc)
    else:
        raise AssertionError('Fabricated manifest accepted')
    print('Synthetic tests passed: near duplicates, exact threshold, source overlap, insufficient sample, original hash guard.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('precision_study_manifest_proposed.json'))
    parser.add_argument('--allow-download', action='store_true', help='Permit downloading only the two pinned summaries')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        prepare(args)
