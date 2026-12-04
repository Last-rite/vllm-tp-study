"""Exploratory question sensitivity and focal passage repair costs of the actual packed executor."""
from collections import defaultdict
from statistics import mean
import numpy as np
from analysis.kv_cache_residency import read,digest
from analysis.kv_history_report import paired
from analysis.kv_multi_qa_h100_prior import inputs,QA,SEAL,FIT
from analysis.kv_overnight_screen import OUT,atomic_json


def run():
    qa=read(QA);tasks={r['id']:r for r in inputs('dispatch')};lock=read(SEAL)
    variant={u['id']:u for f in qa['public_rows'] for u in f['variants']}
    proofs={};observations=[]
    for shard in range(4):
        base=f'multi-qa-part{shard}';rc=read(OUT/(base+'-accounting.json'))
        src=OUT/(base+'-current.npz');answers=OUT/(base+'-answers.json')
        assert digest(src)==rc['files']['current.npz'] and digest(answers)==rc['files']['answers.json']
        proofs[base]=digest(OUT/(base+'-accounting.json'))
        with np.load(src) as labels:
            for a in read(answers)['rows']:
                task=tasks[a['id']];v=variant[a['id']]
                spans=sorted(task['spans'],key=lambda s:s['views']['Z']['start'])
                assert len(spans)==2 and sum(s['id']==v['owner_span'] for s in spans)==1
                for t,fit in read(FIT)['operating_points'].items():
                    tau=fit['tau'];per={}
                    for w in 'AB':
                        score=labels[a['id']+'/'+w];assert len(score)==sum(s['length'] for s in spans)
                        offset=0
                        for s in spans:
                            per.setdefault(s['id'],[]).append(int(np.count_nonzero(score[offset:offset+s['length']]>tau)));offset+=s['length']
                        assert sum(x['AB'.index(w)] for x in per.values())==a['arms'][w+'/'+t]['failed']
                    arm=next(row['decision'] for row in lock['arms'][t] if row['id']==a['id'])
                    observations.append(dict(request=a['request'],id=a['id'],owner=v['owner_span'],threshold=t,
                             length=v['target_tokens'],per_span=per,choices=arm['choices'],gaps=arm['gaps']))
    groups={}
    for t in lock['arms']:
        families=defaultdict(list)
        for r in observations:
            if r['threshold']==t:families[r['request']].append(r)
        computed=[]
        for fam,(a,b) in families.items():
            assert a['owner']!=b['owner'] and a['per_span'].keys()==b['per_span'].keys()
            sums=[np.sum(list(x['per_span'].values()),axis=0) for x in (a,b)]
            ga,gb=[int(v[0]-v[1]) for v in sums]
            owner_minus_other=mean(sum(x['per_span'][x['owner']])-sum(y['per_span'][x['owner']]) for x,y in ((a,b),(b,a)))/2
            computed.append(dict(request=fam,gaps=[ga,gb],matched_lengths=a['length']==b['length'],reverse=ga*gb<0,
                                 oracle_saving=(abs(ga)+abs(gb)-abs(ga+gb))/4,owner_row_change=owner_minus_other,
                                 predicted_gap_shift={arm:abs(a['gaps'][arm]-b['gaps'][arm]) for arm in a['gaps']},
                                 flipped={arm:a['choices'][arm]!=b['choices'][arm] for arm in a['choices']}))
        groups[t]={}
        for key,rows in [('all',computed),('equal_length',[r for r in computed if r['matched_lengths']])]:
            groups[t][key]=dict(articles=len(rows),reverse=sum(r['reverse'] for r in rows),
                large_reverse=sum(r['reverse'] and min(map(abs,r['gaps']))>=5 for r in rows),oracle_saving=paired([r['oracle_saving'] for r in rows]),
                mean_absolute_gap_shift=paired([abs(r['gaps'][1]-r['gaps'][0]) for r in rows]),owner_minus_other_rows=paired([r['owner_row_change'] for r in rows]),
                choice_flips={k:sum(r['flipped'][k] for r in rows) for k in rows[0]['flipped']})
        groups[t]['rows']=computed
    return dict(qa=digest(QA),decisions=digest(SEAL),receipts=proofs,thresholds=groups)


if __name__=='__main__':
    d=run();atomic_json(OUT/'multi-qa-routing-adaptation.json',d)
    for k,v in d['thresholds'].items():print(k,v['all'])
