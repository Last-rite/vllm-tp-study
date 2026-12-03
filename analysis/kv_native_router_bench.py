"""Run the local native decision pipeline and check measurements from balanced adjacent orderings."""
import argparse
import os
import platform
import subprocess
from pathlib import Path
import numpy as np
from analysis.kv_cache_residency import digest,read
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json

SOURCE=Path('harness/kv_selective_timing.cpp')


def bench(panel):
    policy=OUT/f'selective-{panel}-choices.json';expected=len(read(policy)['rows'])
    inp=PRIVATE/f'selective-{panel}-native-input.txt';binary=PRIVATE/'selective-timing';out=PRIVATE/f'selective-{panel}-timing.txt'
    build=['g++','-O3','-std=c++17','-Wall','-Wextra','-Werror',str(SOURCE),'-o',str(binary)]
    subprocess.run(build,check=True)
    allowed=sorted(os.sched_getaffinity(0));core=allowed[-1]
    def pin():os.sched_setaffinity(0,{core})
    with out.open('w') as f:subprocess.run([str(binary),str(inp),'24'],preexec_fn=pin,stdout=f,check=True)
    data=np.loadtxt(out,dtype=np.int64);assert data.shape==(24*expected*8,6)
    assert len(set(map(tuple,data[:,:3].tolist())))==len(data)
    names=['full','geometry_cascade','history_cascade','certified_geometry']
    res={};paired={}
    for warm in (0,1):
        tag='existing_incoming_summary' if warm else 'build_incoming_on_demand'
        times={}
        for arm,name in enumerate(names):
            a=data[data[:,2]==warm*4+arm]
            assert len(a)==24*expected and np.all(a[:,-1]>0)
            times[name]=np.array([a[a[:,0]==r,-1].mean()/1000 for r in range(24)])
            res[tag+'/'+name]=dict(samples=len(a),mean_us=float(a[:,-1].mean()/1000),p50_us=float(np.median(a[:,-1])/1000),
                 p95_us=float(np.quantile(a[:,-1],.95)/1000),mean_lexical_terms=float(a[:,4].mean()),fraction_no_lexical=float(np.mean(a[:,4]==0)))
        for name,base in [('geometry_cascade','full'),('history_cascade','full'),('history_cascade','geometry_cascade'),('certified_geometry','full')]:
            delta=times[base]-times[name]
            paired[tag+'/'+name+'-over-'+base]=dict(mean_us=float(delta.mean()),median_block_us=float(np.median(delta)),
                    block_05_95_us=np.quantile(delta,[.05,.95]).tolist(),faster_blocks=int(np.sum(delta>0)))
    cpu=[line.split(':',1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')][0]
    report=dict(source=digest(SOURCE),inputs=digest(inp),policy=digest(policy),raw=digest(out),rounds=24,requested_core=core,cpu=cpu,
                compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],flags=build[1:6],machine=platform.machine(),
                methods=res,pairs=paired,checks=24*expected*8,unit='microseconds',timer='std::chrono::steady_clock',warmup_rounds=1,order='eight-arm Williams design, three cycles per request')
    atomic_json(OUT/f'selective-{panel}-native-timing.json',report)
    print(panel,[(k,round(v['mean_us'],2)) for k,v in res.items()])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('panel',choices=['primary','external']);bench(p.parse_args().panel)
