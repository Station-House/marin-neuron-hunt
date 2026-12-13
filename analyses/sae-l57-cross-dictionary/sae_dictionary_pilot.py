"""Compare layer-57 SAE neuron nominations from pinned local checkpoints.

StationHouse task 65: weight-based screening and dictionary-size sensitivity.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import struct
import sys
import tempfile
import numpy as np

REPO = 'alxcspr/stationhouse'
REV = '5b6a7495fbdb9923306bd4773cb17989bf11ecfe'
DIM = 27648
SPECS = {
    '32k': ('sae-32k/layer=57/sae_L57_final/sae.safetensors', 32768, 3623999840),
    '64k': ('sae-64k/layer=57/sae_L57w64_final_s21000/sae.safetensors', 65536, 7247944032),
}
MASK = (3872, 13777)  # historical outlier neurons, sensitivity only
DTYPES = {'BF16': '<u2', 'F16': '<f2', 'F32': '<f4'}
METHODS = ('native_agreement', 'joint_product')
RESAMPLE_SEED = 65
RESAMPLE_DRAWS = 200


def read_header(path):
    with path.open('rb') as f:
        b = f.read(8)
        if len(b) != 8:
            raise ValueError('Truncated safetensors header')
        n, = struct.unpack('<Q', b)
        if not 0 < n <= 100_000_000 or n + 8 > path.stat().st_size:
            raise ValueError('Invalid header length')
        h = json.loads(f.read(n))
    return h, n + 8


def map_rows(path, header, base, key, shape):
    h = header[key]
    if tuple(h['shape']) != tuple(shape) or h['dtype'] not in DTYPES:
        raise ValueError(f'Unexpected {key}: {h}')
    dt = np.dtype(DTYPES[h['dtype']])
    a, b = h['data_offsets']
    if a < 0 or b - a != int(np.prod(shape)) * dt.itemsize or base + b > path.stat().st_size:
        raise ValueError(f'Invalid offsets for {key}')
    return np.memmap(path, dtype=dt, mode='r', offset=base+a, shape=shape), h['dtype']


def fp32(x, dtype):
    if dtype == 'BF16':
        return (x.astype(np.uint32) << 16).view(np.float32)
    return x.astype(np.float32, copy=True)


def unique_top(x):
    # Exclude all-zero rows and exact ties rather than arbitrarily picking the first index.
    idx = np.argmax(x, axis=1)
    peak = x[np.arange(len(x)), idx]
    valid = (peak > 0) & (np.sum(x == peak[:, None], axis=1) == 1)
    return idx, valid


def nominate(e, d, mask=()):
    if not np.isfinite(e).all() or not np.isfinite(d).all():
        raise ValueError('Nonfinite encoder/decoder weights')
    e = np.abs(e)
    d = np.abs(d)
    if mask:
        e[:, mask] = 0
        d[:, mask] = 0
    et, ev = unique_top(e)
    dt, dv = unique_top(d)
    joint = e * d
    if not np.isfinite(joint).all():
        raise ValueError('Nonfinite joint product')
    jt, jv = unique_top(joint)
    return {'native_agreement': et[ev & dv & (et == dt)],
            'joint_product': jt[jv], 'encoder_top': et[ev], 'decoder_top': dt[dv]}


def scan(path, n, dim, chunk, masks, progress=False):
    h, base = read_header(path)
    E, edt = map_rows(path, h, base, 'encoder.weight', (n, dim))
    D, ddt = map_rows(path, h, base, 'W_dec', (n, dim))
    counts = {name: {k: np.zeros(dim, dtype=np.int64) for k in (*METHODS, 'encoder_top', 'decoder_top')} for name in masks}
    for start in range(0, n, chunk):
        stop = min(start+chunk, n)
        e, d = fp32(E[start:stop], edt), fp32(D[start:stop], ddt)
        for name, mask in masks.items():
            for key, idx in nominate(e, d, mask).items():
                counts[name][key] += np.bincount(idx, minlength=dim)
        if progress and (stop == n or stop % 4096 == 0):
            print(f'  {stop:,}/{n:,} latents', flush=True)
    del E, D
    return counts, {k: {'dtype': h[k]['dtype'], 'shape': h[k]['shape']} for k in ('encoder.weight', 'W_dec')}


def top_counts(x, limit=10):
    ids = np.lexsort((np.arange(len(x)), -x))
    return [{'neuron': int(i), 'count': int(x[i])} for i in ids[:limit] if x[i] > 0]


def describe(c, n):
    out = {}
    for key, x in c.items():
        total = int(x.sum())
        out[key] = {'nominated_latents': total, 'fraction_of_all_latents': total/n,
                    'distinct_neurons': int(np.count_nonzero(x)), 'top_neurons': top_counts(x)}
    # Descriptive independence benchmark using empirical top-neuron marginals.
    out['native_agreement_independent_marginal_fraction'] = float(np.dot(c['encoder_top'].astype(float)/n, c['decoder_top'].astype(float)/n))
    return out


def compare(a, b):
    sa, sb = a > 0, b > 0
    inter, union = int((sa & sb).sum()), int((sa | sb).sum())
    # Total variation compares nomination frequency distributions regardless of dictionary size.
    pa = a/a.sum() if a.sum() else None
    pb = b/b.sum() if b.sum() else None
    return {'shared_neurons': inter, 'union_neurons': union,
            'jaccard': inter/union if union else None,
            'fraction_32k_neurons_shared': inter/int(sa.sum()) if sa.any() else None,
            'fraction_64k_neurons_shared': inter/int(sb.sum()) if sb.any() else None,
            'total_variation': float(np.abs(pa-pb).sum()/2) if pa is not None and pb is not None else None}



def matched_latent_comparison(a, b, n_a, n_b, rng, draws=RESAMPLE_DRAWS):
    """Subsample the larger dictionary without replacement, including non-nominating latents."""
    a, b = np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)
    if a.shape != b.shape or (a < 0).any() or (b < 0).any():
        raise ValueError('Invalid nomination counts')
    if not 0 < n_a <= n_b or a.sum() > n_a or b.sum() > n_b or draws < 1:
        raise ValueError('Invalid dictionary sizes or draw count')
    # Each latent contributes one category: its nominated neuron, or no nomination.
    population = np.append(b, n_b - b.sum())
    rows = []
    for _ in range(draws):
        sampled = rng.multivariate_hypergeometric(population, n_a)[:-1]
        metrics = compare(a, sampled)
        metrics['sampled_nomination_count'] = int(sampled.sum())
        rows.append(metrics)
    results = {}
    for key in ('shared_neurons', 'jaccard', 'fraction_32k_neurons_shared',
                'fraction_64k_neurons_shared', 'total_variation', 'sampled_nomination_count'):
        values = [r[key] for r in rows if r[key] is not None]
        results[key] = {'valid_draws': len(values)}
        if values:
            q = np.quantile(values, [0.025, 0.5, 0.975])
            results[key].update(p025=float(q[0]), median=float(q[1]), p975=float(q[2]))
    return {'draws': draws, 'sample_size': n_a, 'source_size': n_b,
            'interval_type': 'empirical subsampling percentiles, not confidence intervals',
            'metrics': results}


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def self_test():
    e = np.array([[3,1,0], [1,2,0], [0,0,0], [2,2,1]], np.float32)
    d = np.array([[2,1,0], [4,1,0], [0,0,0], [2,2,1]], np.float32)
    n = nominate(e,d)
    np.testing.assert_array_equal(n['native_agreement'], [0])
    np.testing.assert_array_equal(n['joint_product'], [0,0])
    scale = np.array([2.,0.5,4.], np.float32)
    np.testing.assert_array_equal(nominate(e/scale,d*scale)['joint_product'],n['joint_product'])
    np.testing.assert_array_equal(nominate(e,d,(0,))['native_agreement'], [1,1,1])
    assert compare(np.array([1,2,0]),np.array([2,0,1]))['jaccard'] == 1/3
    # A same-size draw retains the entire dictionary, including non-nominations.
    a, b = np.array([1,2,0]), np.array([2,0,1])
    matched = matched_latent_comparison(a,b,4,4,np.random.default_rng(65),5)
    assert matched['metrics']['jaccard']['median'] == compare(a,b)['jaccard']
    assert matched['metrics']['sampled_nomination_count']['median'] == 3
    empty = matched_latent_comparison(np.zeros(3,int),np.zeros(3,int),2,4,np.random.default_rng(65),5)
    assert empty['metrics']['jaccard']['valid_draws'] == 0
    full = matched_latent_comparison(np.array([2,0]),np.array([4,0]),2,4,np.random.default_rng(65),5)
    assert full['metrics']['jaccard']['median'] == 1
    assert full['metrics']['sampled_nomination_count']['median'] == 2
    for dtype in DTYPES:
        def encode(x):
            return (x.view(np.uint32) >> 16).astype('<u2').tobytes() if dtype == 'BF16' else x.astype(DTYPES[dtype]).tobytes()
        a,b = encode(e),encode(d)
        header = {'encoder.weight': {'dtype': dtype, 'shape': [4,3], 'data_offsets':[0,len(a)]},
                  'W_dec': {'dtype': dtype, 'shape':[4,3], 'data_offsets':[len(a),len(a)+len(b)]}}
        payload = json.dumps(header).encode()
        payload += b' ' * ((-len(payload)) % 8)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'toy.safetensors'
            p.write_bytes(struct.pack('<Q',len(payload))+payload+a+b)
            got,_=scan(p,4,3,2,{'all':(), 'mask':(0,)})
            single,_=scan(p,4,3,1,{'all':(), 'mask':(0,)})
            for mode, mask in [('all',()),('mask',(0,))]:
                for key, idx in nominate(e,d,mask).items():
                    np.testing.assert_array_equal(got[mode][key],np.bincount(idx,minlength=3))
                    np.testing.assert_array_equal(got[mode][key],single[mode][key])
    print('Self-test passed: nomination, ties/zeros, masking, reciprocal scaling, overlap, matched-size resampling, chunk invariance, F32/F16/BF16 reading.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--output',type=Path,default=Path('task65_pilot_results'))
    args=p.parse_args()
    if args.self_test:
        self_test(); return
    self_test()
    from huggingface_hub import hf_hub_download
    masks={'unmasked':(), 'outlier_masked':MASK}
    paths={}
    for name,(file,n,size) in SPECS.items():
        path=Path(hf_hub_download(REPO,file,revision=REV,local_files_only=True))
        if path.stat().st_size != size:
            raise ValueError(f'{name}: wrong checkpoint size')
        paths[name]=path
    if args.output.exists():
        raise FileExistsError(f'Output already exists: {args.output}. Choose --output with a new path.')
    summary={'task':65,'layer':57,'repo':REPO,'revision':REV,'numpy_version':np.__version__,'python_version':sys.version.split()[0],
             'resampling_seed':RESAMPLE_SEED,'resampling_draws':RESAMPLE_DRAWS,
             'script_sha256':sha256(Path(__file__)), 'chunk_latents':128,'masked_neurons':list(MASK),
             'limitations':['Weight-only exploratory screen, no firing-frequency filter or activation validation.',
                '32k and 64k differ in preprocessing and training; no causal width interpretation.',
                'Joint product |encoder_i * decoder_i| cancels positive reciprocal coordinate scaling, but does not establish feature identity.',
                'Native agreement is coordinate-dependent; both masked and unmasked versions reported.',
                'All absolute-weight nominations ignore sign; agreement is not evidence of shared semantics.',
                'Matched-size subsampling addresses dictionary size only, not training or activity differences.',
                'Independence benchmark is descriptive, not a significance test.'], 'checkpoints':{},'comparisons':{}}
    all_counts={}
    for name,(file,n,size) in SPECS.items():
        print(f'Scanning {name} (local cache only)',flush=True)
        c, tensors=scan(paths[name],n,DIM,128,masks,True)
        print(f'Hashing {name}',flush=True)
        summary['checkpoints'][name]={'file':file,'bytes':size,'sha256':sha256(paths[name]),'tensors':tensors,'modes':{m:describe(v,n) for m,v in c.items()}}
        all_counts[name]=c
    rng = np.random.default_rng(RESAMPLE_SEED)
    for mode in masks:
        summary['comparisons'][mode]={}
        for k in METHODS:
            a, b = all_counts['32k'][mode][k], all_counts['64k'][mode][k]
            summary['comparisons'][mode][k] = compare(a,b)
            summary['comparisons'][mode][k]['matched_latents'] = matched_latent_comparison(
                a,b,SPECS['32k'][1],SPECS['64k'][1],rng)
    args.output.mkdir(parents=True,exist_ok=False)
    with (args.output/'neuron_counts.csv').open('x',newline='',encoding='utf-8') as f:
        w=csv.writer(f); cols=[(n,m,k) for n in SPECS for m in masks for k in (*METHODS,'encoder_top','decoder_top')]
        w.writerow(['neuron']+['_'.join(c) for c in cols])
        for i in range(DIM):
            w.writerow([i]+[int(all_counts[n][m][k][i]) for n,m,k in cols])
    with (args.output/'summary.json').open('x',encoding='utf-8') as f:
        json.dump(summary,f,indent=2,allow_nan=False)
    print(json.dumps(summary['comparisons'],indent=2),flush=True)
    print('Saved:',args.output.resolve(),flush=True)

if __name__=='__main__':
    main()
