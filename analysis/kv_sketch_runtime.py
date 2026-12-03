"""Measure lexical decision work at a matched 128-byte per-worker resident budget."""
import argparse
import os
from pathlib import Path
import subprocess
import numpy as np
from analysis.kv_cache_residency import digest,read
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json
from analysis.kv_rag_transfer_eval import pred,select
from analysis.kv_selective_work import MODEL,inputs,feature,TAU
from analysis.kv_tool_summary_budget import FIT,Projector,all_features,widths,ARMS,SEEDS

CPP=Path('harness/kv_lexical_summary_timing.cpp')
PROTO=OUT/'sketch-runtime-protocol.md'
PN=SEEDS[0]
ARMS4=('exact',*ARMS)


def setup(panel):
    records,_,obs=inputs(panel)
    cmp=read(OUT/f'tool-summary-budget-{panel}-lock.json')
    original=read(OUT/f'selective-{panel}-choices.json')
    m=read(FIT)['models'];models=[read(MODEL)['models']['context'],*[m[f'{PN}/128/{a}'] for a in ARMS]]
    proj=Projector(PN);signfile=PRIVATE/'sketch-runtime-signs-96.bin'
    matrix=np.zeros((len(proj.signs),96),dtype=np.int8);matrix[:,:86]=proj.signs[:,:86]
    if signfile.exists():assert np.array_equal(np.fromfile(signfile,dtype=np.int8).reshape(-1,96),matrix)
    else:matrix.tofile(signfile)
    inp=PRIVATE/f'sketch-runtime-{panel}.txt'
    with inp.open('w') as out:
        def line(*v):print(*v,file=out)
        line(len(records))
        for model in models:
            tail=model['coef'][8:];line(*tail,*([0.]*(8-len(tail))))
        for e,orig in zip(records,original['rows'],strict=True):
            k=e['id'];assert orig['id']==k
            x=feature(e,obs);sketch,fb=all_features(e,obs,proj)
            features=[x['context'],*[sketch['128/'+a] for a in ARMS]]
            gaps=[float(pred(model,v)) for model,v in zip(models,features,strict=True)]
            choices=[orig['choices']['context'],*[cmp['rows'][k][f'{PN}/128/{a}'] for a in ARMS]]
            assert choices==[select(g,fb) for g in gaps]
            failed=[int(np.sum(obs[k+'/'+w][:,0]>TAU)) for w in 'AB']
            line(e['length'],fb,*failed);line(*[float(np.dot(v[:8],model['coef'][:8])+model['intercept']) for v,model in zip(features,models,strict=True)])
            line(*gaps);line(*choices);early={}
            for w in ('A','A2','B','B2','Z'):
                raw=e['views'][w];t=tuple(raw['tokens'][:raw['start']]);early[w]=proj.signature(t)
                line(len(t),*t)
            for arm in ARMS:
                sizes=widths(128,arm!='full_budget')
                for worker,w in enumerate('AB'):
                    bits=[early[w+role][i,:n] for j,role in enumerate(('','2')) for i,n in enumerate(sizes[j])]
                    packed=np.packbits(np.concatenate(bits),bitorder='little').tobytes()
                    if arm!='full_budget':packed+=(failed[worker] if arm=='with_history' else 0).to_bytes(2,'little')
                    assert len(packed)==128;line(packed.hex())
    return inp,signfile


def run(panel):
    inp,bank=setup(panel);binary=PRIVATE/f'sketch-runtime-{panel}';raw=PRIVATE/f'sketch-runtime-{panel}-timing.txt'
    flags=['-O3','-march=native','-std=c++17','-Wall','-Wextra','-Werror']
    subprocess.run(['g++',*flags,str(CPP),'-o',str(binary)],check=True)
    core=max(os.sched_getaffinity(0))
    with raw.open('w') as f:subprocess.run([str(binary),str(inp),str(bank),'24'],preexec_fn=lambda:os.sched_setaffinity(0,{core}),stdout=f,check=True)
    data=np.loadtxt(raw,dtype=np.int64);n=len(read(OUT/f'selective-{panel}-choices.json')['rows'])
    assert data.shape==(n*8*24,4) and len(set(map(tuple,data[:,:3].tolist())))==len(data) and np.all(data[:,-1]>0)
    methods={};order={}
    for j in range(8):
        key=('cached/' if j>=4 else 'on_demand/')+ARMS4[j%4];a=data[data[:,2]==j]
        methods[key]=dict(samples=len(a),mean_us=a[:,3].mean()/1000,p50_us=np.median(a[:,3])/1000,p95_us=np.quantile(a[:,3],.95)/1000)
        order[key]=[float(a[a[:,0]==r,3].mean()/1000) for r in range(24)]
    cpu=next(s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name'))
    atomic_json(OUT/f'sketch-runtime-{panel}.json',dict(protocol=digest(PROTO),source=digest(CPP),input=digest(inp),bank=digest(bank),bank_bytes=bank.stat().st_size,
          raw=digest(raw),labels=digest(OUT/f'tool-summary-budget-{panel}-lock.json'),exact=digest(OUT/f'selective-{panel}-choices.json'),panel=panel,
          verified_packed_bytes=n*6*128,verified_decisions=len(data),cpu=cpu,core=core,flags=flags,compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],
          methods=methods,paired_round_means_us=order))
    print(panel,{k:round(v['mean_us'],3) for k,v in methods.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('panel',choices=['primary','external']);run(p.parse_args().panel)
