"""Evaluate layer-57 SAE neuron nominations against cached token activations."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import sae_dictionary_pilot as pilot

ATLAS = 'Station-house/marin-32b-neuron-atlas'
ATLAS_REV = '6402b9eb747e285b2809d0c51a1b1b8bc2da27a8'
PREFIX = 'pilot/fineweb-1m/'
FILES = {'tokens': 'summaries/tokens.parquet', 'scale': 'summaries/neuron_scale.parquet',
         'gate': 'deep/site=gate_pre/layer=57/part-00000.parquet',
         'up': 'deep/site=up/layer=57/part-00000.parquet'}
EXPECTED = {'32k': '6b5454f13b5e277b5531a07b9e1dfdebe3617743e0e0a350f8bb6217742dd149',
            '64k': 'cc63369ef7469093f2e01c47a896ca646699372ae3a94e29dd11dd4a656dbc19'}
PILOT_SHA = '126c033fda140652c9435a4e0ce4b4d958d737044c53029b2de1ff1137e49003'
DIM, K, N_PER_DOC, CHUNK = 27648, 32, 128, 512
MASK = pilot.MASK
CONDITIONS = ('sparse64', 'dense')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def select_tokens(ids, docs, pos, per_doc):
    chosen = []
    for doc in (0, 1, 2):
        ix = np.flatnonzero(docs == doc)
        ix = ix[np.argsort(pos[ix])]
        require(len(ix) >= per_doc and len(np.unique(pos[ix])) == len(ix), 'Invalid document coverage')
        chosen.extend(ix[np.linspace(0, len(ix)-1, per_doc, dtype=int)])
    ix = np.array(chosen)
    require(len(np.unique(ids[ix])) == len(ix), 'Duplicate sampled token IDs')
    return ids[ix], docs[ix], pos[ix]


def load_data(paths):
    import pyarrow as pa
    import pyarrow.parquet as pq
    t = pq.read_table(paths['tokens'], columns=['token_idx', 'doc_id', 'pos'],
                      filters=[('doc_id', 'in', [0, 1, 2]), ('pos', '>', 0)])
    all_ids, all_docs, all_pos = (np.asarray(t[k]) for k in ('token_idx', 'doc_id', 'pos'))
    for doc in (0, 1, 2):
        require(np.array_equal(np.sort(all_pos[all_docs == doc]), np.arange(1, 2048)),
                f'Unexpected position coverage for document {doc}')
    ids, docs, pos = select_tokens(all_ids, all_docs, all_pos, N_PER_DOC)
    def site(key):
        t = pq.read_table(paths[key], columns=['token_idx', 'vec'], filters=[('token_idx', 'in', ids.tolist())])
        got = np.asarray(t['token_idx'])
        require(len(got) == len(ids) and len(np.unique(got)) == len(ids) and set(got) == set(ids), 'Token mismatch: '+key)
        v = t['vec'].combine_chunks()
        require(pa.types.is_fixed_size_list(v.type) and v.type.list_size == DIM and not v.null_count and not v.values.null_count, 'Invalid vectors: '+key)
        a = v.values.slice(v.offset*DIM, len(v)*DIM).to_numpy(zero_copy_only=False).reshape(len(v), DIM)
        lookup = {int(z): i for i, z in enumerate(got)}
        return a[[lookup[int(z)] for z in ids]].astype(np.float32)
    g, u = site('gate'), site('up')
    x = g*np.exp(-np.logaddexp(np.float32(0), -g))*u
    s = pq.read_table(paths['scale'], columns=['neuron','scale'], filters=[('layer','=',57)])
    order = np.argsort(np.asarray(s['neuron']))
    scale = np.asarray(s['scale'], dtype=np.float32)[order]
    require(np.array_equal(np.asarray(s['neuron'])[order], np.arange(DIM)), 'Invalid scale neuron IDs')
    require(np.isfinite(x).all() and np.isfinite(scale).all() and (scale > 0).all(), 'Invalid input values')
    return x, np.maximum(scale, np.float32(1e-4)), ids, docs, pos


def sparsify(x, scale, k=64):
    require(0 < k <= x.shape[1], 'Invalid retention count')
    # Stable sorting resolves ties by ascending neuron index.
    idx = np.argsort(-np.abs(x/scale), axis=1, kind='stable')[:, :k]
    z = np.zeros_like(x)
    np.put_along_axis(z, idx, np.take_along_axis(x, idx, axis=1), axis=1)
    return z


def encode(x, E, edt, b_enc, b_dec, k, chunk, progress=False):
    """Exact chunked TopK search over all encoder rows, then ReLU."""
    x = (x-b_dec).astype(np.float32)
    best_v = np.full((len(x), k), -np.inf, dtype=np.float32)
    best_i = np.full((len(x), k), E.shape[0], dtype=np.int64)
    for a in range(0, len(E), chunk):
        b = min(a+chunk, len(E))
        w = pilot.fp32(E[a:b], edt)
        pre = x @ w.T + b_enc[a:b]
        require(np.isfinite(pre).all(), 'Nonfinite encoder output')
        v = np.concatenate([best_v, pre], axis=1)
        i = np.concatenate([best_i, np.broadcast_to(np.arange(a,b), pre.shape)], axis=1)
        # Sort by activation descending, then latent ID ascending.
        o = np.lexsort((i, -v), axis=1)[:, :k]
        best_v = np.take_along_axis(v,o,axis=1)
        best_i = np.take_along_axis(i,o,axis=1)
        if progress and (b == len(E) or b % 8192 == 0):
            print(f'  Encoded {b:,}/{len(E):,} latents', flush=True)
    return best_i, np.maximum(best_v,0)


def nominations(e,d,mask):
    e, d = np.abs(e), np.abs(d)
    e[:,mask] = 0; d[:,mask] = 0
    et, ev = pilot.unique_top(e); dt, dv = pilot.unique_top(d)
    jt, jv = pilot.unique_top(e*d)
    return {'native_agreement': np.where(ev & dv & (et==dt),et,-1),
            'joint_product': np.where(jv,jt,-1)}


def correlations(y, x):
    y = np.asarray(y,dtype=np.float64); x = np.asarray(x,dtype=np.float64)
    y = y-y.mean(); x = x-x.mean(axis=0)
    denom = np.linalg.norm(y)*np.linalg.norm(x,axis=0)
    return np.divide(y@x,denom,out=np.full(x.shape[1],np.nan),where=denom>0)


def controls_for(neuron, ranked, inverse, count=20):
    r = inverse[neuron]
    pool = ranked[max(0,r-128):min(len(ranked),r+129)]
    pool = pool[(pool != neuron) & ~np.isin(pool,MASK)]
    rng = np.random.default_rng(65+int(neuron))
    return rng.choice(pool,min(count,len(pool)),replace=False)


def med(values):
    vals = [float(v) for v in values if v is not None and np.isfinite(v)]
    return float(np.median(vals)) if vals else None


def finite(v):
    return float(v) if np.isfinite(v) else None


def validate_condition(name, condition, ids, vals, active, nom, x, docs):
    # Compact matrix for latents that fired at least once in this condition.
    live = np.unique(ids[vals>0]); z = np.zeros((len(ids),len(live)),np.float32)
    rr, cc = np.where(vals>0)
    z[rr,np.searchsorted(live,ids[rr,cc])] = vals[rr,cc]
    doc_masks = [docs==i for i in range(3)]
    fire = np.array([(z[m]>0).sum(axis=0) for m in doc_masks])
    ranked = np.argsort(np.std(x[doc_masks[0]],axis=0),kind='stable')
    inverse = np.argsort(ranked)
    rows=[]; summary={}
    for method in pilot.METHODS:
        nn = nom[method][np.searchsorted(active,live)]
        eligible = (fire[0]>=3) & (nn>=0)
        repeat = (fire[1]>=2) & (fire[2]>=2)
        for j in np.flatnonzero(eligible):
            n = int(nn[j]); c = controls_for(n,ranked,inverse)
            rs=[]; cs=[]; nc=[]
            for m in doc_masks[1:]:
                r = correlations(z[m,j], x[m][:,np.r_[n,c]])
                rs.append(finite(r[0])); cs.append(med(np.abs(r[1:])))
                nc.append(int(np.isfinite(r[1:]).sum()))
            valid = bool(repeat[j] and all(v is not None for v in rs))
            passed = bool(valid and rs[0]*rs[1]>0 and min(map(abs,rs))>=0.3)
            exceeds = bool(valid and min(nc)>=10 and all(v is not None for v in cs) and all(abs(r)>q for r,q in zip(rs,cs)))
            rows.append({'dictionary':name,'condition':condition,'method':method,'latent':int(live[j]),'neuron':n,
                         'fire_doc0':int(fire[0,j]),'fire_doc1':int(fire[1,j]),'fire_doc2':int(fire[2,j]),
                         'r_doc1':rs[0],'r_doc2':rs[1], 'control_median_abs_r_doc1':cs[0], 'control_median_abs_r_doc2':cs[1],
                         'valid_controls_doc1':nc[0],'valid_controls_doc2':nc[1],
                         'repeat_valid':valid,'same_sign_abs_r_ge_0_3':passed,'beats_control_both':exceeds,
                         'passes_both_rules':passed and exceeds})
        r = [v for v in rows if v['method']==method]; v = [q for q in r if q['repeat_valid']]; p = [q for q in v if q['same_sign_abs_r_ge_0_3']]
        supported = [q for q in p if q['passes_both_rules']]
        summary[method] = {'active_latents_any_doc':int(len(live)), 'active_latents_doc0_ge3':int((fire[0]>=3).sum()),
                          'discovery_nominations':len(r),'repeat_valid':len(v),'passes_correlation_rule':len(p),
                          'beats_control_both':sum(q['beats_control_both'] for q in v),
                          'median_abs_r_doc1':med([abs(q['r_doc1']) for q in v]),'median_abs_r_doc2':med([abs(q['r_doc2']) for q in v]),
                          'correlation_rule_neurons':sorted(set(q['neuron'] for q in p)),
                          'passes_both_rules':len(supported),
                          'control_supported_neurons':sorted(set(q['neuron'] for q in supported))}
    return rows,summary


def run_dictionary(name,path,x,scale,docs):
    n=pilot.SPECS[name][1]; h,base=pilot.read_header(path)
    E,edt=pilot.map_rows(path,h,base,'encoder.weight',(n,DIM)); D,ddt=pilot.map_rows(path,h,base,'W_dec',(n,DIM))
    b,dt=pilot.map_rows(path,h,base,'encoder.bias',(n,)); b_enc=pilot.fp32(b,dt); del b
    b,dt=pilot.map_rows(path,h,base,'b_dec',(DIM,)); b_dec=pilot.fp32(b,dt); del b
    sparse=sparsify(x,scale)
    a=np.concatenate([sparse,x],axis=0)
    if name=='32k': a/=scale
    ids,vals=encode(a,E,edt,b_enc,b_dec,K,CHUNK,True)
    active=np.unique(ids[vals>0]); nom={m:[] for m in pilot.METHODS}
    for a in range(0,len(active),128):
        sel=active[a:a+128]
        got=nominations(pilot.fp32(E[sel],edt),pilot.fp32(D[sel],ddt),MASK)
        for m in nom: nom[m].append(got[m])
    nom={m:np.concatenate(v) if v else np.empty(0,dtype=int) for m,v in nom.items()}
    del E,D
    rows=[]; results={}
    for j,condition in enumerate(CONDITIONS):
        sl=slice(j*len(x),(j+1)*len(x))
        r,s=validate_condition(name,condition,ids[sl],vals[sl],active,nom,x,docs)
        rows.extend(r);results[condition]=s
    return rows,results


def self_test():
    rng=np.random.default_rng(65); x=rng.normal(size=(12,9)).astype(np.float32); e=rng.normal(size=(19,9)).astype(np.float32)
    be=rng.normal(size=19).astype(np.float32); bd=rng.normal(size=9).astype(np.float32)
    pre=(x-bd)@e.T+be; ref=np.argsort(-pre,axis=1,kind='stable')[:,:4]
    for chunk in (1,5,19):
        i,v=encode(x,e,'F32',be,bd,4,chunk)
        np.testing.assert_array_equal(i,ref);np.testing.assert_allclose(v,np.maximum(np.take_along_axis(pre,ref,1),0),atol=2e-6)
    i,v=encode(np.ones((1,2),np.float32),np.ones((6,2),np.float32),'F32',np.zeros(6),np.zeros(2),2,3)
    np.testing.assert_array_equal(i,[[0,1]])
    a=np.array([[1,4,-3,0]],dtype=np.float32);s=np.array([1,4,1,1],np.float32)
    np.testing.assert_array_equal(sparsify(a,s,2),[[1,0,-3,0]])
    y=np.arange(10); np.testing.assert_allclose(correlations(y,np.stack([y,-y],1)),[1,-1])
    assert np.isnan(correlations(y,np.ones((10,1)))[0])
    n=nominations(np.array([[1,2,0],[4,1,0]],np.float32),np.array([[1,3,0],[1,5,0]],np.float32),())
    np.testing.assert_array_equal(n['native_agreement'],[1,-1]); np.testing.assert_array_equal(n['joint_product'],[1,1])
    ids,docs,pos=select_tokens(np.arange(30),np.repeat(np.arange(3),10),np.tile(np.arange(10),3),3)
    np.testing.assert_array_equal(ids,[0,4,9,10,14,19,20,24,29])
    # End-to-end metric aggregation on a known positive and negative relation.
    docs=np.repeat(np.arange(3),8); y=np.tile(np.arange(1,9,dtype=np.float32),3)
    x=np.random.default_rng(66).normal(size=(24,300)).astype(np.float32);x[:,5]=y
    r,s=validate_condition('test','test',np.zeros((24,1),int),y[:,None],np.array([0]),{m:np.array([5]) for m in pilot.METHODS},x,docs)
    assert all(q['same_sign_abs_r_ge_0_3'] and q['beats_control_both'] for q in r)
    assert s['native_agreement']['control_supported_neurons']==[5]
    assert s['native_agreement']['passes_both_rules']==1
    # A strong relation with no usable control correlations is not control-supported.
    flat=np.zeros_like(x);flat[:,5]=y
    r,s=validate_condition('test','test',np.zeros((24,1),int),y[:,None],np.array([0]),{m:np.array([5]) for m in pilot.METHODS},flat,docs)
    assert all(q['same_sign_abs_r_ge_0_3'] and not q['passes_both_rules'] for q in r)
    assert s['native_agreement']['control_supported_neurons']==[]
    # A negative association must also be eligible if its sign repeats.
    x[:,5]=-y
    r,s=validate_condition('test','test',np.zeros((24,1),int),y[:,None],np.array([0]),{m:np.array([5]) for m in pilot.METHODS},x,docs)
    assert all(q['passes_both_rules'] and q['r_doc1']<0 and q['r_doc2']<0 for q in r)
    print('Self-test passed: TopK, tie handling, chunk invariance, sparsification, nominations, token sampling, correlations and validation summary.')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--self-test',action='store_true');p.add_argument('--output',type=Path,default=Path('task65_activation_results'));args=p.parse_args()
    self_test()
    if args.self_test:return
    require(not args.output.exists(),f'Output already exists: {args.output}. Use --output with a new path.')
    require(pilot.sha256(Path(pilot.__file__))==PILOT_SHA,'Pilot script differs from the executed revised version')
    from huggingface_hub import hf_hub_download
    import pyarrow
    paths={k:Path(hf_hub_download(ATLAS,PREFIX+v,repo_type='dataset',revision=ATLAS_REV,local_files_only=True)) for k,v in FILES.items()}
    print('Reading cached activations',flush=True);x,scale,ids,docs,pos=load_data(paths)
    result={'task':65,'layer':57,'atlas_revision':ATLAS_REV,'checkpoint_revision':pilot.REV,
            'script_sha256':pilot.sha256(Path(__file__)),'pilot_script_sha256':PILOT_SHA,'numpy_version':np.__version__, 'pyarrow_version':pyarrow.__version__, 'python_version':sys.version.split()[0],
            'sample':{'token_idx':ids.tolist(),'doc_id':docs.tolist(),'pos':pos.tolist()},'conditions':list(CONDITIONS),'n_per_doc':N_PER_DOC,'chunk':CHUNK,
            'masked_neurons':list(MASK),'input_hashes':{k:pilot.sha256(v) for k,v in paths.items()},'checkpoint_hashes':{},'dictionaries':{},'overlap':{},
            'rules':{'screen_doc':0,'evaluation_docs':[1,2],'min_screen_fires':3,'min_fires_each_evaluation_doc':2,'correlation_threshold':0.3,'min_finite_controls_per_evaluation_doc':10,'correlation_target':'raw dense MLP neuron activation for both input conditions','controls':'20 neurons sampled from nearby discovery-document activation-std ranks (+/-128), excluding target and historical outliers'},
            'limitations':['32k uses the available 1M atlas scale as a proxy for training-time normalization; exact training scale unverified.', 'Sparse64 reconstructed from dense data; not guaranteed byte-identical to the training stream.', 'Dense input is an off-training-distribution sensitivity check.', 'Three previously studied documents only; token dependence and possible training overlap preclude population or causal claims.', 'Correlation measures association, not feature semantics or intervention effects.', 'Weight nominations ignore sign and do not isolate dictionary width. Thresholds are descriptive, not significance tests.', 'Nearby discovery variance ranks are a heuristic control, not exact variance matching or an independent null distribution.', 'A shared supported neuron does not establish that the dictionaries represent the same feature or sign.']}
    rows=[]
    for name,(filename,n,size) in pilot.SPECS.items():
        path=Path(hf_hub_download(pilot.REPO,filename,revision=pilot.REV,local_files_only=True));require(path.stat().st_size==size,'Checkpoint size mismatch')
        print('Verifying '+name,flush=True); sha=pilot.sha256(path);require(sha==EXPECTED[name],'Checkpoint hash mismatch');result['checkpoint_hashes'][name]=sha
        print('Evaluating '+name,flush=True);r,s=run_dictionary(name,path,x,scale,docs);rows.extend(r);result['dictionaries'][name]=s
    for condition in CONDITIONS:
        result['overlap'][condition]={}
        for m in pilot.METHODS:
            result['overlap'][condition][m]={}
            for rule in ('correlation_rule_neurons','control_supported_neurons'):
                a,b=[set(result['dictionaries'][name][condition][m][rule]) for name in pilot.SPECS]
                result['overlap'][condition][m][rule]={'shared':sorted(a&b),'count_shared':len(a&b),'count_union':len(a|b),'jaccard':len(a&b)/len(a|b) if a|b else None}
    args.output.mkdir(parents=True,exist_ok=False)
    fields=['dictionary','condition','method','latent','neuron','fire_doc0','fire_doc1','fire_doc2','r_doc1','r_doc2','control_median_abs_r_doc1','control_median_abs_r_doc2','valid_controls_doc1','valid_controls_doc2','repeat_valid','same_sign_abs_r_ge_0_3','beats_control_both','passes_both_rules']
    with (args.output/'latent_validation.csv').open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    with (args.output/'validation_summary.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result['overlap'],indent=2));print('Saved:',args.output.resolve(),flush=True)

if __name__=='__main__': main()
