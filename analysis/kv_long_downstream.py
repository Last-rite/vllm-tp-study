"""Design-based whole-trace accepted-row measurement, including long-context pairs."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from statistics import mean
import numpy as np
from analysis.kv_cache_residency import digest, read
from analysis.kv_downstream_terms import ROOT, POP
from analysis.kv_downstream_sampling import SAMPLE, generate, prior_vectors
from analysis.kv_onpolicy import TAU
from analysis.kv_overnight_device import prepare_inputs, stage_dir
from analysis.kv_overnight_screen import OUT, atomic_json, fingerprint, private_rows

PROTO=OUT/'long-downstream-protocol.md'
LOCK=OUT/'long-downstream-sample.json'
CONTROL=OUT/'long-downstream-concordance.json'
FROZEN=OUT/'downstream-estimation-fit.json'
PRED=ROOT/'expected-contributions.npy'


def split_length(v):
    longest=max(v['origin_size'],v['target_size'])
    return int(np.searchsorted([8192,12288],longest,side='left'))


def seal():
    population=read(POP)['pairs'];old=read(SAMPLE);known,proof=prior_vectors()
    assert old['existing_sources']==proof and len(population.keys() & known.keys())==old['known_pairs']
    by=defaultdict(list)
    for k in sorted(population.keys() & known.keys()):
        r=population[k];by[min(3,max(r['origin_size'],r['target_size'])//1536)].append(k)
    buckets=[sorted(g,key=lambda x:fingerprint('calibrate-long-chunk-v1',x)) for g in by.values()]
    ctrl=[]
    while len(ctrl)<24:
        for v in buckets:
            if v and len(ctrl)<24:ctrl.append(v.pop())
    sets=defaultdict(list)
    for k,r in population.items():
        if max(r['origin_size'],r['target_size'])<=6144 or k in known:continue
        name=f"{split_length(r)}/"+('positive' if r['positive']>=r['negative'] else 'negative')
        sets[name].append(k)
    rng=np.random.default_rng(8410952);groups={}
    for name,items in sorted(sets.items()):
        weight=[population[k]['positive']+population[k]['negative'] for k in items]
        ps=np.array(weight,dtype=float)/sum(weight);census=len(items)<=32
        indices=np.arange(len(items)) if census else rng.choice(len(items),size=32,p=ps)
        groups[name]=dict(population=len(items),mass=sum(weight),census=census,
                draws=[dict(id=items[i],probability=float(ps[i])) for i in indices])
    ids=sorted({v['id'] for g in groups.values() for v in g['draws']},key=lambda k:fingerprint('long-split-v1',k))
    assert sum(g['population'] for g in groups.values())==9458
    block=[ids[::2],ids[1::2]]
    obj=dict(protocol=digest(PROTO),population=digest(POP),bounded_draw=digest(SAMPLE),controls=ctrl,groups=groups,shards=block,
             repeats=[b[0] for b in block])
    if LOCK.exists():assert read(LOCK)==obj
    else:atomic_json(LOCK,obj)
    return obj


def stage(which):
    l=read(LOCK)
    if which=='control':name='chunk-confirm';ids=l['controls'];repeat=[];mark=LOCK
    else:
        assert read(CONTROL)['passes'] and read(FROZEN)['long_sample']==digest(LOCK)
        index=int(which);name='downstream-long'+which;ids=l['shards'][index];repeat=l['repeats'];mark=FROZEN
    cases=generate(ids)
    for c in cases:c['repeat']=c['id'] in repeat
    prepare_inputs('reveal',cases,name,digest(mark))


def scores(layout,sealfile):
    prefix=layout+'-device-reveal';p=OUT/(prefix+'-scores.npz')
    rc=read(OUT/(prefix+'-accounting.json'));local=stage_dir('reveal',layout)
    data=private_rows(local/'probe.json.gz')
    assert rc['scores_sha256']==digest(p) and rc['inputs']==digest(local/'checksums') and data['decision_sha256']==digest(sealfile)
    f=np.load(p)
    expected={r['id']+'/'+w for r in data['cases'] for w in (['A','alt'] if r['repeat'] else ['A'])}
    assert set(f.files)==expected
    return f


def concordance():
    known,_=prior_vectors();l=read(LOCK);rows=[]
    with scores('chunk-confirm',LOCK) as f:
        for k in l['controls']:
            a=f[k+'/A'];b=known[k]
            assert a.shape==b.shape and np.isfinite(a).all()
            nf=int(np.count_nonzero((a>TAU)!=(b>TAU)))
            rows.append(dict(id=k,rows=len(a),flips=nf,score_mae=float(np.abs(a-b).mean())))
    n=sum(r['rows'] for r in rows);flips=sum(r['flips'] for r in rows)
    worst=max(r['flips']/r['rows'] for r in rows)
    out=dict(lock=digest(LOCK),rows=rows,total_rows=n,flips=flips,rate=flips/n,worst=worst,passes=flips/n<=.01 and worst<=.03)
    atomic_json(CONTROL,out);print('chunk concordance',n,flips,worst,out['passes'])


def prediction():
    s=read(SAMPLE);d=read(POP);a=d['pairs'];known,proof=prior_vectors();assert s['existing_sources']==proof
    parts=private_rows(ROOT/'parts.json.gz')
    from analysis.kv_feedback_lag import source_lengths
    sizes=source_lengths(read(OUT/'rag-residency.json'))
    @lru_cache(maxsize=20000)
    def past(h,start):
        t=0;seq=[]
        for k in parts[h]:
            if t>=start:break
            seq.append(k);t+=sizes[k]
        assert t==start
        return tuple(seq)
    def features(r):
        a,b=(past(r[k],r['start_'+k]) for k in ('origin','target'));left=set(a);right=set(b)
        k=0
        for aa,bb in zip(reversed(a),reversed(b)):
            if aa!=bb:break
            k+=sizes[aa]
        sz=r['target_size'];n=r['n'];st=r['start_target']
        common=len(left & right)/max(1,len(left | right))
        x=[1.,np.log1p(sz)/9.,np.log1p(r['origin_size'])/9.,np.log1p(st)/9.,np.log1p(r['start_origin'])/9.,
           np.log1p(abs(r['start_origin']-st))/9.,np.log1p(sz-st-n)/9.,np.log1p(k)/9.,common,
           st/sz,r['start_origin']/r['origin_size'],n/500.,float(a[-1:]==b[-1:]),float(a==b)]
        # Equal-count bins permit within-passage variation in both scores and signed coefficients.
        q=(np.arange(8)+.5)/8
        return np.column_stack([np.tile(x,(8,1)),q,q*q,q*common,q*(st/sz),q*np.log1p(k)/9.])
    train=sorted(a.keys() & known.keys());X=[];y=[]
    for k in train:
        u=a[k];X.extend(features(u));y.extend(np.mean(t) for t in np.array_split(known[k]<=TAU,8))
    X=np.array(X);y=np.array(y);assert len(train)==s['known_pairs'] and len(train)*8==len(y)
    penalty=np.eye(X.shape[1])*4;penalty[0,0]=0
    beta=np.linalg.solve(X.T@X+penalty,X.T@y)
    with np.load(ROOT/'signed.npz') as wt:
        predictions=[]
        for k,r in a.items():
            rp=np.clip(features(r)@beta,0,1)
            coeff=np.array([int(z.sum()) for z in np.array_split(wt[k],8)])
            predictions.append(float(rp@coeff))
    v=np.array(predictions)
    if PRED.exists():assert np.array_equal(np.load(PRED),v)
    else:np.save(PRED,v)
    obj=dict(population=digest(POP),known_sources=proof,training_pairs=len(train),known_ids_digest=fingerprint(train),
             key_order=fingerprint(list(a)),long_sample=digest(LOCK),predictions=digest(PRED),coefficients=beta.tolist(),
             train_bin_mae=float(np.abs(np.clip(X@beta,0,1)-y).mean()))
    if FROZEN.exists():assert read(FROZEN)==obj
    else:atomic_json(FROZEN,obj)
    print('frozen estimator:',len(predictions),'predictions',len(train),'known training pairs')


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['seal','stage','control','fit']);ap.add_argument('part',nargs='?')
    args=ap.parse_args()
    if args.mode=='seal':
        l=seal();print('long groups',[(k,g['population'],len(g['draws'])) for k,g in l['groups'].items()])
    elif args.mode=='stage':stage(args.part)
    elif args.mode=='control':concordance()
    else:prediction()
