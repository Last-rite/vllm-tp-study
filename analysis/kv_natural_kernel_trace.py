"""Acquire a bounded local-inspectable Nsight Systems file and attribute GPU work to dispatcher components."""
import argparse,sqlite3,subprocess
from bisect import bisect_right
from collections import Counter,defaultdict
from pathlib import Path
from shutil import copyfile
from statistics import median
from analysis.kv_cache_residency import digest,read
from analysis.kv_long_agent_external import keep
from analysis.kv_natural_hybrid_executor import ROOT as PREV,SEAL as OLD
from analysis.kv_natural_output_quality import submit
from analysis.kv_overnight_device import ssh,scp
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json,private_rows
import shlex

STAGE='natural-kernel-trace';ROOT=PRIVATE/STAGE;DEST=ROOT/'router-backends.nsys-rep'
SEAL=OUT/(STAGE+'-design.json');PROTO=OUT/(STAGE+'-protocol.md')


def prepare():
    previous=read(OLD);cases=[r for r in previous['rows'] if r['N']==4096];m=median(r['accepted'] for r in cases)
    e=min(cases,key=lambda r:(abs(r['accepted']-m),r['id']))
    keep(SEAL,dict(previous=digest(OLD),protocol=digest(PROTO),rows=[e]))
    d=private_rows(PREV/'probe.json.gz');case=next(v for v in d['cases'] if v['id']==e['id'])
    ROOT.mkdir(exist_ok=True);atomic_json(ROOT/'probe.json.gz',dict(design=digest(SEAL),tau=d['tau'],cases=[case]))
    sources={'kv_natural_hybrid_executor.py':Path('harness/kv_natural_hybrid_executor.py')}
    for n in ['kv_packed_prefill.py','kv_executor.py','kv_sdpa_upper.py']:sources[n]=PREV/n
    for n,f in sources.items():copyfile(f,ROOT/n)
    batch=Path('scripts/nano5/shape_trace.sbatch').read_text().split('../reference-env/bin/python -u kv_shape_trace.py ordinary')[0]
    (ROOT/'submit.sbatch').write_text(batch+"nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop --output=router-backends ../reference-env/bin/python -u kv_natural_hybrid_executor.py --trace\n")
    sums=[f'{digest(ROOT/n)}  {n}' for n in ['probe.json.gz',*sources,'submit.sbatch']]
    sums.extend(l for l in (PREV/'checksums').read_text().splitlines() if '  model/' in l)
    (ROOT/'checksums').write_text('\n'.join(sums)+'\n');copyfile(ROOT/'checksums',OUT/(STAGE+'-inputs.sha256'))


def collect():
    job=(ROOT/'job').read_text().strip();remote=(ROOT/'remote').read_text().strip()
    line=ssh('sacct -n -X -j '+job+' --format=JobID,State,ExitCode,ElapsedRaw,AllocTRES -P');print(line)
    s=line.split('|')
    if len(s)<5 or s[1] in ('RUNNING','PENDING','COMPLETING'):return
    assert s[:3]==[job,'COMPLETED','0:0'];checks=ssh('cd '+shlex.quote(remote)+' && sha256sum router-backends.nsys-rep hybrid.json').splitlines()
    raw=OUT/(STAGE+'-raw.json')
    for (source,dst),l in zip([('router-backends.nsys-rep',DEST),('hybrid.json',raw)],checks,strict=True):
        scp(['nano5:'+remote+'/'+source,dst]);assert digest(dst)==l.split()[0]
    scp(['nano5:'+remote+'/slurm-'+job+'.log',OUT/(STAGE+'-'+job+'.txt')])
    assert read(raw)['design']==digest(SEAL)
    manifest=OUT/(STAGE+'-profile.json')
    keep(manifest,dict(report=DEST.name,bytes=DEST.stat().st_size,sha256=digest(DEST),location=str(DEST.relative_to(PRIVATE))))
    atomic_json(OUT/(STAGE+'-accounting.json'),dict(job=job,state=s[1],exit=s[2],gpu_seconds=int(s[3]),tres=s[4],
       files={'profile.json':digest(manifest),'raw.json':digest(raw),'inputs.sha256':digest(ROOT/'checksums')}))


def report():
    out=ROOT/'backends.sqlite'
    assert digest(DEST)==read(OUT/(STAGE+'-profile.json'))['sha256']
    if not out.exists():subprocess.run(['nsys','export','--type','sqlite','--output',str(out),str(DEST)],check=True)
    with sqlite3.connect(out.resolve().as_uri()+'?mode=ro',uri=True) as conn:
        names=dict(conn.execute('select id,value from StringIds'));nv=defaultdict(list)
        for x,y,tid,txt,ident in conn.execute('select start,end,globalTid,text,textId from NVTX_EVENTS where end is not null'):
            label=txt or names.get(ident,'')
            if label.startswith(('kv_arm/','kv_layer/','kv_phase/')):nv[tid,label.split('/')[0]].append((x,y,label))
        starts={}
        for k,v in nv.items():
            v.sort();starts[k]=[x[0] for x in v];assert all(a[1]<=b[0] for a,b in zip(v,v[1:]))
        def where(tid,t,kind):
            key=(tid,kind);i=bisect_right(starts.get(key,[]),t)-1
            return nv[key][i][2] if i>=0 and t<nv[key][i][1] else None
        launches={}
        for kind in ('DRIVER','RUNTIME'):
            table='CUPTI_ACTIVITY_KIND_'+kind
            if not conn.execute('select name from sqlite_master where name=?',(table,)).fetchone():continue
            for cid,tid,t in conn.execute('select correlationId,globalTid,start from '+table):
                arm=where(tid,t,'kv_arm')
                if arm:
                    layer=where(tid,t,'kv_layer');part=where(tid,t,'kv_phase') or ('lower' if layer and int(layer.split('/')[1])<5 else 'upper' if layer else 'other')
                    launches[cid]=(arm,part)
        tot=Counter();count=Counter();by=defaultdict(Counter);sym=defaultdict(Counter);missing=0
        for cid,ts,short,full in conn.execute('select correlationId,end-start,shortName,demangledName from CUPTI_ACTIVITY_KIND_KERNEL'):
            if cid not in launches:missing+=1;continue
            arm,part=launches[cid];_,name,rep=arm.split('/');key=name,int(rep);ms=ts*1e-6
            tot[key]+=ms;count[key]+=1;by[name][part]+=ms;sym[name][names[full or short]]+=ms
    arms=read(OUT/(STAGE+'-raw.json'))['arms']
    assert set(tot)=={(a,r) for a in arms for r in (0,1)} and missing==0,(set(tot),missing)
    result={a:dict(mean_kernel_ms=(tot[a,0]+tot[a,1])/2,mean_kernel_calls=(count[a,0]+count[a,1])/2,
       phase_mean_ms={k:v/2 for k,v in by[a].items()},top_kernel_mean_ms={k:v/2 for k,v in sym[a].most_common(8)}) for a in arms}
    keep(OUT/(STAGE+'-results.json'),dict(report_sha=digest(DEST),export_sha=digest(out),protocol=digest(PROTO),unassigned=missing,arms=result))
    print('profile',DEST,[(a,round(v['mean_kernel_ms'],2),v['mean_kernel_calls']) for a,v in result.items()])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','submit','collect','report']);mode=p.parse_args().action
    {'prepare':prepare,'submit':lambda:submit(ROOT,STAGE,4),'collect':collect,'report':report}[mode]()
