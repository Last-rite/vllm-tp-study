"""Submit one capped natural tool verifier acquisition and validate every geometry group."""
import argparse
from pathlib import Path
import shlex
import numpy as np
from analysis.kv_cache_residency import digest,read
from analysis.kv_natural_tool_stream_inputs import SEAL,ROOT
from analysis.kv_overnight_device import ssh,scp
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json,private_rows
from analysis.kv_onpolicy import TAU

STAGE='natural-path-h100'
LOCAL=PRIVATE/STAGE


def submit(local=LOCAL):
    assert not (local/'submit-attempt').exists()
    base=Path('../kv-history-reliability-work/remote_trial.txt').read_text().strip()
    model=Path('../kv-sparse-timing-work/run-dir.txt').read_text().strip()+'/model'
    remote=ssh('mktemp -d '+shlex.quote(base+'/natural-tool-stream-XXXXXXXX'))
    (local/'remote').write_text(remote+'\n')
    names=[v.split('  ',1)[1] for v in (local/'checksums').read_text().splitlines() if '  model/' not in v]
    scp([*[local/n for n in ['checksums',*names]],'nano5:'+remote+'/'])
    (local/'submit-attempt').write_text(remote+'\n')
    job=ssh('cd '+shlex.quote(remote)+' && ln -s '+shlex.quote(model)+' model && sbatch --time=12 --parsable submit.sbatch > submitted-id && cat submitted-id',timeout=115)
    assert job.isdigit();(local/'job').write_text(job+'\n');print('natural stream',job,flush=True)


def collect(local=LOCAL,stage=STAGE,design=SEAL):
    remote=(local/'remote').read_text().strip();job=(local/'job').read_text().strip()
    receipt=ssh('sacct -n -X -j '+job+' --format=JobID,State,ExitCode,ElapsedRaw,AllocTRES -P');print(receipt)
    f=receipt.split('|')
    if len(f)<5 or f[1] in ('RUNNING','PENDING','COMPLETING'):return
    assert f[:3]==[job,'COMPLETED','0:0']
    sums=ssh('cd '+shlex.quote(remote)+' && sha256sum scores.npz metrics.json').splitlines();files={}
    for name,line in zip(['scores.npz','metrics.json'],sums,strict=True):
        dst=OUT/(stage+'-'+name);scp(['nano5:'+remote+'/'+name,dst]);assert digest(dst)==line.split()[0];files[name]=digest(dst)
    scp(['nano5:'+remote+'/slurm-'+job+'.log',OUT/(stage+'-'+job+'.txt')])
    info=read(OUT/(stage+'-metrics.json'));assert info['selection']==digest(design) and info['job']==job
    files['inputs.sha256']=digest(local/'checksums');assert files['inputs.sha256']==digest(OUT/(stage+'-inputs.sha256'))
    atomic_json(OUT/(stage+'-accounting.json'),dict(job=job,state=f[1],exit=f[2],gpu_seconds=int(f[3]),tres=f[4],files=files))


def controls(stage=STAGE,design=SEAL,controls_name="natural-path-controls.json",proof="natural-path-mask-concordance.json"):
    c=read(OUT/controls_name);gold=OUT/'long-agent-device-reveal-scores.npz'
    assert digest(gold)==c['source'];n=0;errors=0;tested={}
    raw=OUT/(stage+'-scores.npz');assert digest(raw)==read(OUT/(stage+'-accounting.json'))['files']['scores.npz']
    with np.load(raw) as measured,np.load(gold) as original:
        for uid in c['ids']:
            expected=original[uid+'/A']<=TAU;flags=measured['control/'+uid]
            y=np.unpackbits(flags[1,0],bitorder='little',count=len(expected)).astype(bool)
            assert (np.unpackbits(flags[1,1],bitorder='little',count=len(expected))==1).all()
            n+=len(y);e=int(sum(expected!=y));errors+=e;tested[uid]=e
        for tag in read(design)['segments']:
            pack=private_rows(ROOT/(tag+'.json.gz'));audit=read(OUT/('natural-tool-segment-'+tag+'.json'))
            src=read(OUT/'long-agent-replication'/(tag+'.json'))
            assert all(audit['counts'][w]==src['conditions'][w+'/affinity']['counts'] for w in ('1','8','32'))
            for u,ids in pack['units'].items():
                a=measured[tag+'/'+u];v=pack['views'][ids[0]];length=len(v['tokens'])-32-v['start']
                assert a.shape==(len(ids),len(ids),(length+7)//8)
                assert all(np.unpackbits(a[i,i],bitorder='little',count=length).all() for i in range(len(ids)))
    assert errors==0
    atomic_json(OUT/proof,dict(source=digest(raw),control=digest(gold),rows=n,errors=errors,per_prompt=tested))
    print('all rows agree on eight matched prior full-eager controls',n)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['submit','collect','controls']);a=p.parse_args();{'submit':submit,'collect':collect,'controls':controls}[a.action]()
