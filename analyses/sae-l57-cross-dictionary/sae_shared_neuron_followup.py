"""Retest fixed shared sparse-input nominations on previously unused token positions."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import sae_activation_validation as av

P = av.pilot
BASE_SHA = "a82b237f7958e542d430a251e460b39ae5e7641f2c138d69f055e19392f5d532"
PER_DOC = 512
CANDIDATES = {
    "32k": [(81, 7526), (1016, 2669), (2189, 2381), (3660, 2669),
            (4663, 3412), (10944, 2669), (13044, 2669)],
    "64k": [(5418, 3412), (9090, 2669), (32098, 2669),
            (43937, 2381), (53243, 7526)],
}


def fresh_tokens(ids, docs, pos, per_doc):
    # Exclude every position used in the original 128-position-per-doc run.
    old, _, _ = ORIGINAL_SELECT(ids, docs, pos, 128)
    keep = ~np.isin(ids, old)
    return ORIGINAL_SELECT(ids[keep], docs[keep], pos[keep], PER_DOC)


ORIGINAL_SELECT = av.select_tokens


def read_fresh(paths):
    av.select_tokens = fresh_tokens
    try:
        return av.load_data(paths)
    finally:
        av.select_tokens = ORIGINAL_SELECT


def latent_values(ids, vals, latent):
    return np.where(ids == latent, vals, 0).sum(axis=1)


def assess(z, x, docs, neuron, controls):
    fires, rs, medians, nvalid = [], [], [], []
    for doc in (1, 2):
        m = docs == doc
        fires.append(int(np.count_nonzero(z[m] > 0)))
        r = av.correlations(z[m], x[m][:, np.r_[neuron, controls]])
        rs.append(av.finite(r[0]))
        medians.append(av.med(np.abs(r[1:])))
        nvalid.append(int(np.isfinite(r[1:]).sum()))
    finite = all(v is not None for v in rs)
    corr = bool(finite and rs[0]*rs[1] > 0 and min(map(abs, rs)) >= .3)
    ctrl = bool(finite and min(nvalid) >= 10 and
                all(v is not None for v in medians) and
                all(abs(r) > c for r, c in zip(rs, medians)))
    return dict(fire_doc1=fires[0], fire_doc2=fires[1],
                r_doc1=rs[0], r_doc2=rs[1],
                control_median_doc1=medians[0], control_median_doc2=medians[1],
                valid_controls_doc1=nvalid[0], valid_controls_doc2=nvalid[1],
                eligible_ge8=min(fires)>=8 and finite,
                passes_original_min2=bool(min(fires)>=2 and corr and ctrl),
                passes_rate_matched_min8=bool(min(fires)>=8 and corr and ctrl))


def run_one(name, path, x, scale, docs):
    n = P.SPECS[name][1]
    h, base = P.read_header(path)
    E, edt = P.map_rows(path, h, base, 'encoder.weight', (n, av.DIM))
    D, ddt = P.map_rows(path, h, base, 'W_dec', (n, av.DIM))
    b, dt = P.map_rows(path, h, base, 'encoder.bias', (n,))
    be = P.fp32(b, dt)
    b, dt = P.map_rows(path, h, base, 'b_dec', (av.DIM,))
    bd = P.fp32(b, dt)
    lat = np.array([l for l, _ in CANDIDATES[name]])
    nom = av.nominations(P.fp32(E[lat], edt), P.fp32(D[lat], ddt),
                         av.MASK)['joint_product']
    av.require(np.array_equal(nom, [v for _, v in CANDIDATES[name]]),
               'Fixed nominations do not match checkpoint')
    del D
    a = av.sparsify(x, scale)
    if name == '32k':
        a /= scale
    ids, vals = av.encode(a, E, edt, be, bd, av.K, av.CHUNK, True)
    ranked = np.argsort(np.std(x[docs == 0], axis=0), kind='stable')
    inverse = np.argsort(ranked)
    return [dict(dictionary=name, latent=l, neuron=v,
                 **assess(latent_values(ids, vals, l), x, docs, v,
                          av.controls_for(v, ranked, inverse)))
            for l, v in CANDIDATES[name]]


def self_test():
    ids = np.arange(3*2047)
    docs = np.repeat(np.arange(3), 2047)
    pos = np.tile(np.arange(1, 2048), 3)
    old, _, _ = ORIGINAL_SELECT(ids, docs, pos, 128)
    fresh, fd, _ = fresh_tokens(ids, docs, pos, 128)
    assert len(fresh) == 1536 and not np.intersect1d(old, fresh).size
    assert np.array_equal(np.bincount(fd), [512]*3)
    np.testing.assert_array_equal(latent_values(np.array([[1, 2], [3, 2]]),
                                               np.array([[4, 5], [6, 7]]), 1), [4, 0])
    rng = np.random.default_rng(65)
    docs = np.repeat(np.arange(3), 32)
    z = np.tile(np.arange(1, 33, dtype=np.float32), 3)
    x = rng.normal(size=(96, 30)); x[:, 0] = z
    out = assess(z, x, docs, 0, np.arange(1, 21))
    assert out['passes_rate_matched_min8'] and out['passes_original_min2']
    z[:] = 0
    assert not assess(z, x, docs, 0, np.arange(1, 21))['passes_original_min2']
    print('Follow-up self-test passed.', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--self-test', action='store_true')
    ap.add_argument('--output', type=Path, default=Path('task65_followup_results'))
    ap.add_argument('--prior', type=Path, default=Path('task65_activation_results'))
    args = ap.parse_args()
    self_test()
    if args.self_test:
        return
    av.require(not args.output.exists(), 'Choose a new --output directory')
    av.require(P.sha256(Path(av.__file__)) == BASE_SHA, 'Unexpected activation script version')
    av.require(P.sha256(Path(P.__file__)) == av.PILOT_SHA, 'Unexpected pilot script version')
    prior_file = args.prior/'validation_summary.json'
    prior_csv = args.prior/'latent_validation.csv'
    prior = json.loads(prior_file.read_text(encoding='utf-8'))
    av.require(prior['script_sha256'] == BASE_SHA and prior['n_per_doc']==128,
               'Unexpected prior results')
    with prior_csv.open(newline='', encoding='utf-8') as f:
        records = [r for r in csv.DictReader(f) if r['condition']=='sparse64'
                   and r['method']=='joint_product' and r['repeat_valid']=='True']
    sets = {n: {int(r['neuron']) for r in records if r['dictionary']==n}
            for n in CANDIDATES}
    shared = sets['32k'] & sets['64k']
    for name in CANDIDATES:
        fixed = sorted((int(r['latent']), int(r['neuron'])) for r in records
                       if r['dictionary']==name and int(r['neuron']) in shared)
        av.require(fixed==sorted(CANDIDATES[name]), 'Prior candidate list mismatch')
    from huggingface_hub import hf_hub_download
    paths = {k: Path(hf_hub_download(av.ATLAS, av.PREFIX+v, repo_type='dataset',
             revision=av.ATLAS_REV, local_files_only=True)) for k,v in av.FILES.items()}
    hashes = {k: P.sha256(v) for k,v in paths.items()}
    av.require(hashes==prior['input_hashes'], 'Input hashes differ')
    x, scale, ids, docs, pos = read_fresh(paths)
    av.require(len(ids)==3*PER_DOC and not np.intersect1d(ids, prior['sample']['token_idx']).size,
               'Sample overlaps prior run or has wrong size')
    rows = []
    for name,(filename,n,size) in P.SPECS.items():
        path = Path(hf_hub_download(P.REPO, filename, revision=P.REV, local_files_only=True))
        av.require(path.stat().st_size==size and P.sha256(path)==av.EXPECTED[name],
                   'Checkpoint mismatch')
        print('Evaluating '+name, flush=True)
        rows.extend(run_one(name,path,x,scale,docs))
    overlap = {}
    for rule in ('eligible_ge8','passes_original_min2','passes_rate_matched_min8'):
        sets = {n: {r['neuron'] for r in rows if r['dictionary']==n and r[rule]}
                for n in CANDIDATES}
        overlap[rule] = {n:sorted(v) for n,v in sets.items()}
        overlap[rule]['shared'] = sorted(sets['32k'] & sets['64k'])
    result = dict(task=65, layer=57, condition='sparse64', positions_per_doc=PER_DOC,
                  script_sha256=P.sha256(Path(__file__)), prior_summary_sha256=P.sha256(prior_file),
                  prior_csv_sha256=P.sha256(prior_csv), input_hashes=hashes,
                  checkpoint_hashes=av.EXPECTED, atlas_revision=av.ATLAS_REV, checkpoint_revision=P.REV,
                  sample=dict(token_idx=ids.tolist(), doc_id=docs.tolist(), pos=pos.tolist()),
                  candidates=CANDIDATES, overlap=overlap, rows=rows,
                  limitations=['Fixed exploratory candidates selected using the prior evaluation documents.',
                               'Unused positions from the same documents, not independent documents.',
                               '32k normalization uses the atlas scale proxy; no causal or semantic claims.',
                               'Eight firings per evaluation document matches the prior minimum firing rate.',
                               'Control ranks estimated on unused positions in document 0.'])
    args.output.mkdir(parents=True,exist_ok=False)
    with (args.output/'followup_summary.json').open('x', encoding='utf-8') as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(overlap,indent=2))
    print('Saved:',args.output.resolve())


if __name__ == '__main__':
    main()
