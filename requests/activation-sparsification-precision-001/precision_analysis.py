"""CPU statistical and numerical-gate helpers for Marin task #54.

No model inference or GPU authorization. All inputs use float64 loss values.
"""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np

MANIFEST_SHA = '4e186c7b31b11280b98e290a62c77c9c4311903b9913c7a4f4c395488f8810c1'
DESIGN_SHA = '485be3e0898453c52ebb80d7d35316d11dfaaf350d5e7beef1f984c3c8971e29'
REFERENCE_IDS = (2693, 4691, 1175, 2955, 4497, 656, 2310, 3395)
WINDOWS = ('loss', 'loss_after_16', 'loss_after_32')
SEEDS = (48, 49, 50)
N = 1024
DRAWS = 10000
TOL = .025


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_manifest(path):
    raw = Path(path).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == MANIFEST_SHA, 'Manifest SHA-256 mismatch')
    m = json.loads(raw)
    require(len(m['pilot']) == 8 and len(m['evaluation']) == N, 'Incorrect split sizes')
    old = m['original_document_ids']; rows = m['pilot'] + m['evaluation']
    require(len(old) == len(set(old)) == 296, 'Original document IDs invalid')
    require(not set(old).intersection(r['doc_id'] for r in rows), 'Original document overlap')
    for key in ('doc_id', 'source_id', 'start_token_idx'):
        vals = [r[key] for r in rows]
        require(len(set(vals)) == len(rows) and all(v is not None and v != '' for v in vals), f'Duplicate/missing {key}')
    seq = [tuple(r['token_ids']) for r in rows]
    require(len(set(seq)) == len(rows), 'Repeated token prefix')
    require(all(len(s)==257 and s[0]==128000 and all(type(t) is int and 0<=t<128256 for t in s) for s in seq), 'Invalid token IDs')
    order = sorted(rows, key=lambda r: hashlib.sha256(f"48:{r['doc_id']}".encode()).digest())
    require(rows == order, 'Manifest order mismatch')
    return m


def clusters(rows):
    """Connected components at Jaccard >= .5, with deterministic manifest order."""
    ids = [r['doc_id'] for r in rows]
    require(len(ids)==len(set(ids)), 'Duplicate document ID')
    parent = list(range(len(rows)))
    def root(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    postings = defaultdict(list); sizes=[]; edges=[]; max_sim=0.
    for i,r in enumerate(rows):
        seq = r['token_ids'][1:]
        grams = {tuple(seq[j:j+5]) for j in range(len(seq)-4)}
        require(bool(grams), 'Empty shingle set')
        overlap = Counter(j for g in grams for j in postings[g])
        for j,inter in overlap.items():
            union = len(grams)+sizes[j]-inter; sim=inter/union
            max_sim=max(max_sim,sim)
            if 2*inter>=union:
                a,b=root(i),root(j); parent[max(a,b)]=min(a,b)
                edges.append({'documents':[ids[j],ids[i]], 'jaccard':sim})
        for g in grams: postings[g].append(i)
        sizes.append(len(grams))
    groups=defaultdict(list)
    for i in range(len(rows)): groups[root(i)].append(i)
    return list(groups.values()), edges, max_sim


def verified_clusters(m):
    groups,edges,max_sim=clusters(m['evaluation'])
    require(len(groups)==1023 and len(edges)==1 and set(edges[0]['documents'])=={307,4766}, 'Unexpected cluster structure')
    require(abs(max_sim-.6711409395973155)<1e-8, 'Unexpected maximum Jaccard')
    return groups,edges,max_sim


def losses(x, shape=None):
    x=np.asarray(x,dtype=np.float64)
    require((shape is None or x.shape==shape) and x.size>0 and np.isfinite(x).all() and (x>=0).all(), 'Invalid loss array')
    return x


def bounds(x):
    x=np.asarray(x,dtype=np.float64)
    require(x.size>0 and np.isfinite(x).all(), 'Invalid bootstrap contrasts')
    return np.quantile(x,[.05,.95],method='linear').tolist()


def verdict(lb,gb):
    lo,hi=lb; gl,gh=gb
    require(np.isfinite([lo,hi,gl,gh]).all() and lo<=hi and gl<=gh,'Invalid bounds')
    if hi<=5 and gl>5: return 'confirmed'
    if lo>5 or gh<=5: return 'refuted'
    return 'inconclusive'


def loss_side(b):
    return 'within_tolerance' if b[1]<=5 else 'above_tolerance' if b[0]>5 else 'unresolved'


def gap_side(b):
    return 'above_margin' if b[0] > 5 else 'at_or_below_margin' if b[1] <= 5 else 'unresolved'


def interpretation_differs(primary, sensitivity):
    """Flag changes to either component, even if the joint verdict is unchanged."""
    return any(primary[key] != sensitivity[key] for key in ('loss_side', 'gap_side', 'verdict'))


def draws(n):
    return np.random.default_rng(48).integers(0,n,size=(DRAWS,n))


def contrast(a, ix, groups=None):
    """a: [documents, intact, magnitude, random48, random49, random50]."""
    a=losses(a); require(a.ndim==2 and a.shape[1]==5,'Expected five paired conditions')
    b,m=a[:,0],a[:,1]; r=a[:,2:].mean(axis=1)
    compact=np.column_stack((b,m,r-m))
    require(b.mean()>0,'Nonpositive intact mean')
    if groups is not None:
        require(sorted(j for g in groups for j in g)==list(range(len(a))), 'Invalid cluster partition')
        compact=np.array([compact[g].sum(axis=0) for g in groups],dtype=np.float64)
    require(ix.ndim==2 and ix.size>0 and np.issubdtype(ix.dtype,np.integer) and ix.min()>=0 and ix.max()<len(compact),'Invalid bootstrap indices')
    # Small batches bound memory. Same index array is used for both contrasts and every window.
    d=[]; gap=[]
    for start in range(0,len(ix),256):
        s=compact[ix[start:start+256]].sum(axis=1)
        require((s[:,0]>0).all(),'Nonpositive bootstrap intact mean')
        d.extend(100*(s[:,1]/s[:,0]-1)); gap.extend(100*s[:,2]/s[:,0])
    lb,gb=bounds(d),bounds(gap)
    delta=float(100*(m.mean()/b.mean()-1)); g=float(100*(r-m).mean()/b.mean())
    return {'intact_loss':float(b.mean()),'magnitude_loss':float(m.mean()),'random_loss_by_seed':a[:,2:].mean(axis=0).tolist(),
            'relative_loss_percent':delta,'loss_bounds':lb,'normalized_gap_pp':g,'gap_bounds':gb,
            'loss_side':loss_side(lb),'gap_side':gap_side(gb),'verdict':verdict(lb,gb),'loss_prediction_miss':not 4<=delta<=6.5,'gap_prediction_miss':not 650<=g<=730}


def analyze_arrays(m, window_arrays):
    """Analysis only. Caller must establish run validity before using results."""
    groups,edges,max_sim=verified_clusters(m); ix=draws(N); cx=draws(len(groups))
    report={}; ids=np.array([r['doc_id'] for r in m['evaluation']])
    require(set(window_arrays)==set(WINDOWS),'Missing or unexpected scoring window')
    for w in WINDOWS:
        a=losses(window_arrays[w],(N,5)); primary=contrast(a,ix); cluster=contrast(a,cx,groups)
        report[w]={'document_bootstrap':primary,'cluster_bootstrap':cluster,
                   'cluster_interpretation_differs':interpretation_differs(primary,cluster)}
    a=losses(window_arrays['loss'],(N,5)); b=a[:,0]; mag=a[:,1]; d=mag-b
    full=report['loss']['document_bootstrap']['relative_loss_percent']
    denom=b.sum()-b; require((denom>0).all(),'Nonpositive leave-one-out intact mean')
    loo=100*((mag.sum()-mag)/denom-1)
    influence={'leave_one_out':[{'omitted_doc_id':int(i),'relative_loss_percent':float(v),'change_pp':float(v-full)} for i,v in zip(ids,loo)],
               'loo_min':float(loo.min()),'loo_max':float(loo.max())}
    for label,key in [('exclude_ten_largest',-d),('exclude_ten_smallest',d)]:
        omitted=np.lexsort((ids,key))[:10]; keep=np.ones(N,dtype=bool); keep[omitted]=False
        res=contrast(a[keep],draws(N-10)); influence[label]={'omitted_doc_ids':ids[omitted].tolist(),**res,'loss_interpretation_differs':res['loss_side']!=report['loss']['document_bootstrap']['loss_side']}
    return {'windows':report,'influence':influence,'cluster_edges':edges,'max_jaccard':max_sim,'cluster_count':len(groups),'numpy_version':np.__version__,'resamples':DRAWS,'seed':48}


def pilot_variance(base,mag):
    b=losses(base,(8,)); m=losses(mag,(8,)); require(b.mean()>0,'Nonpositive pilot baseline')
    sd=float(np.std(100*(m-1.04*b)/b.mean(),ddof=1))
    return {'sd_pp':sd,'passed':bool(np.isfinite(sd) and sd<=6.4)}


def positive_control(base,control):
    b=losses(base,(8,)); c=losses(control,(8,)); require(b.mean()>0,'Nonpositive pilot baseline')
    return {'relative_loss_percent':float(100*(c.mean()/b.mean()-1)), 'passed':bool(c.mean()>1.05*b.mean())}


def numerical_gate(original,repeated,reference_original,reference_repeated):
    """Each array is [window, document, condition] with intact/magnitude columns."""
    o,r,fo,fr=[losses(a,(3,8,2)) for a in (original,repeated,reference_original,reference_repeated)]
    b=o[:,:,0].mean(axis=1); require((b>0).all(),'Nonpositive pilot denominator')
    diff=lambda a:a[:,:,1]-a[:,:,0]
    checks={k:100*np.abs(d)/b[:,None] for k,d in [('repeat',diff(o)-diff(r)),('reference_original',diff(o)-diff(fo)),('reference_repeated',diff(r)-diff(fr))]}
    maximum=float(max(x.max() for x in checks.values()))
    return {'maximum_pp':maximum,'passed':bool(maximum<=TOL),'discrepancies_pp':{k:v.tolist() for k,v in checks.items()}}


def historical_gate(ids,old,new):
    """Paired comparison only. Runner must independently establish provenance."""
    require(tuple(ids)==REFERENCE_IDS,'Wrong historical reference IDs/order')
    old,new=losses(old,(8,2)),losses(new,(8,2)); b=old[:,0].mean();require(b>0,'Nonpositive historical denominator')
    signed=100*((new[:,1]-new[:,0])-(old[:,1]-old[:,0]))/b
    return {'ids':list(ids),'old_losses':old.tolist(),'new_losses':new.tolist(),'signed_discrepancy_pp':signed.tolist(),'absolute_discrepancy_pp':np.abs(signed).tolist(),'maximum_pp':float(np.abs(signed).max()),'passed':bool(np.abs(signed).max()<=TOL)}
