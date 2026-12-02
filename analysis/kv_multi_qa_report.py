"""Family-paired token F1 and repair outcomes on genuinely routed multi-passage QA."""
from collections import defaultdict
from statistics import mean
import numpy as np
from scipy.stats import beta

from analysis.kv_cache_residency import digest,read
from analysis.kv_multi_qa_h100_prior import SEAL
from analysis.kv_multi_qa_decode import label
from analysis.kv_overnight_screen import OUT,atomic_json


def run():
    policy=read(SEAL);records=[];receipts={};shards=[]
    for i in range(4):
        marker=OUT/(label(i)+'-accounting.json')
        if not marker.exists():continue
        r=read(marker);p=OUT/(label(i)+'-answers.json')
        assert r['state']=='COMPLETED' and r['files']['answers.json']==digest(p)
        d=read(p);assert d['lock']==digest(SEAL) and len(d['rows'])==12
        shards.append(i);receipts[str(i)]=digest(marker);records.extend(d['rows'])
    if not records:return None
    families={r['request'] for r in records};n=len(families)
    assert len({r['id'] for r in records})==len(records)==2*n
    dense_f1=mean(r['dense']['f1'] for r in records);dense_em=sum(r['dense']['em'] for r in records)
    arms={};rng=np.random.default_rng(739313)
    sample=rng.integers(0,n,size=(20000,n))
    for t,choices in policy['arms'].items():
        lookup={r['id']:r['decision']['choices'] for r in choices}
        summary={}
        for arm in ('signed_metadata','row_metadata','mse','l1'):
            deltas=defaultdict(list);picked=[];row_gains=[];earlier=[];later=[]
            for row in records:
                decisions=lookup[row['id']]
                val=row['arms']['AB'[decisions[arm]]+'/'+t]
                ref=row['arms']['AB'[decisions['signed_metadata']]+'/'+t]
                picked.append(val);row_gains.append(ref['failed']-val['failed'])
                deltas[row['request']].append(val['f1']-row['dense']['f1'])
            assert all(len(d)==2 for d in deltas.values())
            delta=np.array([mean(deltas[k]) for k in sorted(deltas)])
            boots=delta[sample].mean(axis=1);low=float(np.quantile(boots,.05));losing=sum(any(y<0 for y in ds) for ds in deltas.values())
            summary[arm]=dict(mean_f1=mean(x['f1'] for x in picked),em=sum(x['em'] for x in picked),
                 dense_sequences=sum(x['same_tokens'] for x in picked),truncated=sum(x['truncated'] for x in picked),
                 mean_f1_minus_dense=float(delta.mean()),paired_article_interval=np.quantile(boots,[.025,.975]).tolist(),
                 one_sided_lower=low,empirical_margin_cleared=low>-.01,
                 articles_with_any_f1_loss=losing,loss_risk_upper=1. if losing==n else float(beta.ppf(.95,losing+1,n-losing)),
                 mean_failed_rows=mean(x['failed'] for x in picked),rows_saved_vs_signed=mean(row_gains))
        arms[t]=dict(policies=summary,
                     differing_donor_f1=sum(r['arms']['A/'+t]['f1']!=r['arms']['B/'+t]['f1'] for r in records),
                     differing_donor_sequences=sum(r['arms']['A/'+t]['sequence_sha256']!=r['arms']['B/'+t]['sequence_sha256'] for r in records))
    return dict(protocol=digest(OUT/'multi-qa-h100-protocol.md'),secondary=digest(OUT/'multi-qa-secondary-design.md'),
                seal=digest(SEAL),shards=shards,receipts=receipts,complete=len(shards)==4,articles=n,questions=len(records),
                dense_f1=dense_f1,dense_em=dense_em,dense_truncated=sum(r['dense']['truncated'] for r in records),thresholds=arms)


if __name__=='__main__':
    d=run()
    if d:
        atomic_json(OUT/'multi-qa-h100-results.json',d)
        print('questions',d['questions'],'complete',d['complete'],'dense F1',d['dense_f1'])
        for t,a in d['thresholds'].items():print(t,a['policies']['mse'])
