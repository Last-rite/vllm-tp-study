"""Verify the December 3 service and routing claims using files in the checkout alone."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

BASE=Path(__file__).resolve().parents[1]/'results/kv/overnight_residency'


def read(name):
    return json.loads((BASE/(name+'.json')).read_text())


def sha(name):
    return sha256((BASE/(name+'.json')).read_bytes()).hexdigest()


def hardware(stage,output='raw.json'):
    receipt=read(stage+'-accounting')
    result_name=stage+'-'+output.removesuffix('.json')
    assert receipt['files'][output]==sha(result_name)
    assert receipt['state']=='COMPLETED' and receipt['exit']=='0:0'
    raw=read(result_name)
    assert raw['job']==receipt['job'] and raw['design']==sha(stage+'-design')
    return raw


def service():
    for stage in ('natural-executor-calibration','natural-hybrid-executor','natural-high-reuse','natural-anchor-service'):
        raw=hardware(stage);s=read(stage+'-results')
        assert s['raw']==sha(stage+'-raw')
        rows=read(stage+'-design')['rows']
        assert [x['id'] for x in raw['rows']]==[x['id'] for x in rows]
        print(stage,len(rows),'H100 cases')
    raw=hardware('natural-anchor-service')['rows']
    des=read('natural-anchor-service-design')['rows']
    groups={}
    for panel in ('ordinary','high'):
        pairs=[(r,e) for r,e in zip(raw,des,strict=True) if e['panel']==panel]
        savings=[]
        for r,e in pairs:
            assert r['hash']['upper']==e['failed_sha']
            assert all(len(v)==8 for v in r['timing'].values())
            savings.append(median(r['timing']['dense'])-median(r['timing']['anchor']))
        groups[panel]=round(mean(savings),3)
        print(panel,'wins',sum(x>0 for x in savings),'of',len(savings),'mean ms saved',groups[panel])
    trace=read('natural-kernel-trace-results')
    assert trace['unassigned']==0 and trace['report_sha']==read('natural-kernel-trace-profile')['sha256']
    return groups


def routing():
    close=read('natural-close-confirmation-results')
    assert close['choices']==sha('natural-close-confirmation-choices')
    c=close['report']['all']['effects']['close_history_over_base']
    assert (c['switches'],c['wins'],c['losses'])==(34,13,14)
    stream=read('natural-path-oracle-results')['groups']['independent/32/90']
    assert stream['exact']==stream['evaluated_orders']==48
    gains=stream['per_arrival_over_context']
    assert gains['minimum']<=gains['history']<=gains['optimum']
    print('close gate',c['switches'],'changes,',round(c['saved']['mean'],3),'rows per repository')
    print('independent full-stream history',round(gains['history'],5),'oracle',round(gains['optimum'],5),'rows per arrival')
    pop=read('natural-high-reuse-population')
    assert sum(r['appearances'] for r in pop['rows'])==pop['appearances']
    for t in ('10','20','30','40'):
        m=[r for r in pop['rows'] if 100*r['accepted']>=int(t)*r['N']]
        assert pop['above_percent'][t]==dict(unique=len(m),appearances=sum(r['appearances'] for r in m))
    print('single-resident path',pop['appearances'],'of',pop['arrivals'],'arrivals;',pop['above_percent']['20']['appearances'],'at 20%')
    for name in ['natural-fresh-mode','natural-recurring-mode']:
        rr=read(name+'-results');d=read(name+'-decisions')
        assert rr['decisions']==sha(name+'-decisions') and rr['original']==d['original']
        assert set(rr['per_case'])=={k for ids in d['selected'].values() for k in ids}
        print(name,'covered',rr['covered'],'of',rr['original'],'timed',len(rr['per_case']),'history ms/arrival',
              round(rr['ms_saved_history_over_metadata_per_original_arrival'],7))

    cal=read('natural-calibrated-mode-results')
    assert cal['lock']==sha('natural-calibrated-mode-decisions')
    original=read('natural-recurring-mode-results')
    assert len(original['per_case'])==6
    measured=read('natural-mode-choice-attribution')['effects']['calibrated']
    gain=sum(v['contribution_ms'] for v in measured['rows'])
    assert abs(gain-cal['measured_sample_ms_saved'])<1e-8
    assert len(measured['rows'])==cal['compared'] and len(measured['unmeasured'])==cal['unpriced_disagreement_cases']
    print('calibrated mode',cal['compared'],'priced,',cal['unpriced_disagreement_cases'],'unpriced,',
          round(gain,3),'ms measured,',round(1000*cal['estimated_ms_per_original_arrival'],4),'estimated microseconds/arrival')


def quality():
    raw=hardware('natural-anchor-quality')
    design=read('natural-anchor-quality-design')
    totals=Counter();equal=Counter()
    for x,r in zip(raw['rows'],design['rows'],strict=True):
        assert x['id']==r['id']
        selected=x['arms']['AB'[r['choice']['close_history']]]
        totals[r['group']]+=1
        equal[r['group']]+=int(selected['greedy_equal'])
        assert selected['common_prefix']<=x['dense_greedy_length']<=32
    stats=read('natural-anchor-quality-results')
    weighted=sum(v['eligible']*equal[k]/totals[k] for k,v in design['strata'].items())/sum(v['eligible'] for v in design['strata'].values())
    assert abs(weighted-stats['arms']['close_history']['metrics']['identical_greedy']['mean'])<1e-12
    print('functional check',sum(equal.values()),'of',sum(totals.values()),'identical greedy continuations; weighted',round(weighted,4))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('part',choices=['service','routing','quality','all'])
    mode=p.parse_args().part
    for name,f in [('service',service),('routing',routing),('quality',quality)]:
        if mode in (name,'all'):f()
