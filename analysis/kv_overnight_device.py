"""Prepare isolated single-H100 label jobs, seal local decisions, and compare the two backends."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import shlex
from shutil import copyfile
from statistics import mean
import subprocess

import numpy as np

from analysis.kv_cache_residency import digest,read
from analysis.kv_fresh_policy import calibration
from analysis.kv_history_report import paired
from analysis.kv_natural_ambiguity import train_data
from analysis.kv_overnight_probe import decide
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json,private_rows


def rosters():
    records=[]
    for panel in 'AB':
        raw=PRIVATE/f'roster-{panel}.json.gz'
        seal=read(OUT/f'roster-{panel}.json')
        assert digest(raw)==seal['private']
        items=private_rows(raw)
        assert [r['id'] for r in items]==[r['id'] for r in seal['rows']]
        records.extend(items)
    assert len({r['id'] for r in records})==len(records)
    assert len(records)>=32 and len({r['repo'] for r in records})>=16
    assert not {r['repo'] for r in records if r['panel']=='A'} & {r['repo'] for r in records if r['panel']=='B'}
    return records


def ssh(cmd,timeout=30):
    return subprocess.check_output(['ssh','-o','BatchMode=yes','-o','ProxyCommand=false','-o','ConnectTimeout=6','nano5',cmd],text=True,timeout=timeout).strip()


def scp(args):
    subprocess.run(['scp','-q','-o','BatchMode=yes','-o','ProxyCommand=false',*map(str,args)],check=True,timeout=60)


PATH_LAYOUTS=tuple(f'path-{panel}{index}' for panel in ('main','light') for index in (1,2,3))


CHUNK_LAYOUTS=('chunk-confirm','downstream-long0','downstream-long1')


def label(layout):
    if layout in CHUNK_LAYOUTS or layout=='tool-decision-loss':return layout+'-device'
    if layout in PATH_LAYOUTS:return layout+'-device'
    return {'swe':'device','rag':'rag-device','factor':'factor-device','transport':'transport-device','row-history':'row-history-device','volatility':'volatility-device','capacity-transfer':'capacity-transfer-device','multi-passage':'multi-passage-device','multi-qa':'multi-qa-device','topic':'topic-device','question':'question-device','online-context':'online-context-device','order':'order-device','census':'census-device','long-agent':'long-agent-device','long-agent-external':'long-agent-external-device','asym':'asym-device','path-eval':'path-eval-device','downstream':'downstream-device','coarse-order':'coarse-order-device'}[layout]


def stage_dir(stage,layout='swe'):
    return PRIVATE/(label(layout)+'-'+stage)


def prepare(stage):
    rows=rosters();prior=stage=='history'
    keys=('A','B','A2','B2') if prior else ('A','B','Z')
    cases=[dict(id=r['id'],length=r['length']-32,views={k:r['views'][k] for k in keys}) for r in rows]
    prepare_inputs(stage,cases,'swe',None if prior else digest(OUT/'device-lock.json'))


def prepare_inputs(stage,cases,layout,seal=None):
    source=stage_dir(stage,layout);source.mkdir(exist_ok=True)
    data=dict(stage=stage,cases=cases,layout='rag' if layout in PATH_LAYOUTS else {'transport':'rag','volatility':'swe','capacity-transfer':'row-history','multi-passage':'row-history','multi-qa':'row-history','topic':'row-history','question':'question','online-context':'row-history','order':'rag','census':'row-history','long-agent':'row-history','long-agent-external':'row-history','tool-decision-loss':'row-history','asym':'rag','path-eval':'rag','downstream':'whole-component','coarse-order':'rag'}.get(layout,layout))
    if stage=='reveal':
        assert seal and len(seal)==64
        data['decision_sha256']=seal
    probe=source/'probe.json.gz';atomic_json(probe,data)
    runner='kv_overnight_factors.py' if layout=='factor' else 'kv_overnight_labels.py'
    if layout in CHUNK_LAYOUTS:runner='kv_long_context_labels.py'
    files={'kv_causal_tool_probe.py':Path('harness')/runner,
           'causal_tool_probe.sbatch':Path('scripts/nano5/causal_tool_probe.sbatch'),
           'kv_executor.py':Path('../kv-sparse-timing-work/kv_executor.py'),
           'kv_packed_prefill.py':Path('harness/kv_packed_prefill.py')}
    ref=(OUT.parent/'paired_executor/test-articles/run-513062/input-sha256').read_text().splitlines()
    model=[l for l in ref if l.endswith(('  model/config.json','  model/model-00001-of-00005.safetensors'))]
    assert len(model)==2
    for name,p in files.items():copyfile(p,source/name)
    if layout in CHUNK_LAYOUTS:
        batch=source/'causal_tool_probe.sbatch'
        batch.write_text(batch.read_text().replace('timeout 210 ', 'timeout 525 '))
    paths=[probe,*[source/name for name in files]]
    checks=''.join(f'{digest(p)}  {p.name}\n' for p in paths)+'\n'.join(model)+'\n'
    (source/'checksums').write_text(checks)
    (OUT/f'{label(layout)}-{stage}-inputs.sha256').write_text(checks)
    print(stage,len(cases),'cases',digest(probe))


def submit(stage,layout='swe'):
    source=stage_dir(stage,layout)
    assert not (source/'job').exists() and not (source/'submit-attempt').exists(), 'recover existing submission before retrying'
    base=Path('../kv-history-reliability-work/remote_trial.txt').read_text().strip()
    model=Path('../kv-sparse-timing-work/run-dir.txt').read_text().strip()+'/model'
    remote=ssh('mktemp -d '+shlex.quote(base+'/overnight-'+label(layout)+'-'+stage+'-XXXXXXXX'))
    (source/'remote').write_text(remote+'\n')
    paths=[source/n for n in ('probe.json.gz','kv_causal_tool_probe.py','causal_tool_probe.sbatch','kv_executor.py','kv_packed_prefill.py','checksums')]
    scp([*paths,'nano5:'+remote+'/'])
    # Save the job marker on Nano5 as well in case the connection drops after submission.
    wall=' --time=00:03:00' if layout in ('rag','factor','transport','row-history','capacity-transfer','multi-passage','multi-qa','topic','question','online-context','order','census','long-agent','long-agent-external','tool-decision-loss','asym','path-eval','downstream','coarse-order',*PATH_LAYOUTS) else ''
    if layout in {'asym','long-agent','long-agent-external','tool-decision-loss'}:wall=' --time=00:05:00'
    if layout in CHUNK_LAYOUTS:wall=' --time=00:09:00'
    command='cd '+shlex.quote(remote)+' && ln -s '+shlex.quote(model)+' model && sbatch --parsable'+wall+' causal_tool_probe.sbatch > submitted-id && cat submitted-id'
    (source/'submit-attempt').write_text(remote+'\n')
    job=ssh(command,timeout=115)
    assert job.isdigit()
    (source/'job').write_text(job+'\n')
    print(stage,job,remote)


def collect(stage,layout='swe'):
    source=stage_dir(stage,layout);remote=(source/'remote').read_text().strip();job=(source/'job').read_text().strip()
    acct=ssh('sacct -n -X -j '+job+' --format=JobID,State,ExitCode,ElapsedRaw,AllocTRES -P')
    fields=acct.split('|')
    print(acct)
    if len(fields)<5 or fields[1] in ('RUNNING','PENDING','COMPLETING'):return
    if fields[0]!=job or fields[1:3]!=['COMPLETED','0:0']:raise RuntimeError(acct)
    sha=ssh('cd '+shlex.quote(remote)+' && sha256sum scores.npz').split()[0]
    scp(['nano5:'+remote+'/scores.npz',source/'scores.npz'])
    assert digest(source/'scores.npz')==sha
    dest=OUT/f'{label(layout)}-{stage}-scores.npz'
    copyfile(source/'scores.npz',dest)
    scp(['nano5:'+remote+'/slurm-'+job+'.log',OUT/f'{label(layout)}-{stage}-{job}.txt'])
    atomic_json(OUT/f'{label(layout)}-{stage}-accounting.json',dict(job=job,gpu_seconds=int(fields[3]),tres=fields[4],state=fields[1],scores_sha256=sha,inputs=digest(source/'checksums')))


def decisions():
    rows=rosters();train,fit=train_data();curve,_=calibration()
    path=OUT/'device-history-scores.npz';acct=read(OUT/'device-history-accounting.json')
    assert digest(path)==acct['scores_sha256']
    expected={r['id']+'/'+w for r in rows for w in 'AB' if r['views'][w+'2'] is not None}
    with np.load(path) as npz:
        assert set(npz.files)==expected
        choices=[]
        for r in rows:
            fail={}
            for w in 'AB':
                k=r['id']+'/'+w
                if k not in expected:continue
                a=npz[k];assert a.shape==(r['length']-32,) and np.isfinite(a).all()
                fail[w]=int((a>fit['tau']).sum())
            choices.append(dict(decide(r,fail,train,fit,curve),panel=r['panel']))
    return dict(protocol=digest(OUT/'device-label-protocol.md'),scores=digest(path),threshold=fit['tau'],
                rosters={s:digest(OUT/f'roster-{s}.json') for s in 'AB'},rows=choices)


def report():
    seal=read(OUT/'device-lock.json');path=OUT/'device-reveal-scores.npz'
    assert digest(path)==read(OUT/'device-reveal-accounting.json')['scores_sha256']
    curve,_=calibration();rows=[]
    with np.load(path) as scores:
        assert set(scores.files)=={r['id']+'/'+w for r in seal['rows'] for w in 'AB'}
        for r in seal['rows']:
            y=[]
            for w in 'AB':
                v=scores[r['id']+'/'+w]
                assert v.shape==(r['eligible'],) and np.isfinite(v).all()
                y.append(1024-r['eligible']+int((v>seal['threshold']).sum()))
            rows.append(dict(r,active=y,cost=[curve[z] for z in y]))
    groups={}
    for panel in 'AB':
        groups[panel]={}
        for n in (1,2):
            sub=[r for r in rows if r['panel']==panel and r['prior_count']==n]
            if not sub:continue
            d={}
            for arm in ('metadata','history','carry'):
                gains=[r['cost'][r['choices']['metadata']]-r['cost'][r['choices'][arm]] for r in sub]
                d[arm]=dict(proxy_gain=paired(gains),switches=sum(r['choices']['metadata']!=r['choices'][arm] for r in sub),
                      wins=sum(g>0 for g in gains),losses=sum(g<0 for g in gains),row_gain=mean(r['active'][r['choices']['metadata']]-r['active'][r['choices'][arm]] for r in sub),
                      row_mae=mean(abs(k-t) for r in sub for k,t in zip(r['forecasts_rows'][arm],r['active'])))
            groups[panel][str(n)]=dict(tasks=len(sub),repositories=len({r['repo'] for r in sub}),arms=d)
    return dict(seal=digest(OUT/'device-lock.json'),revealed=digest(path),groups=groups,rows=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('prepare','submit','collect','freeze','report'));p.add_argument('stage',nargs='?',choices=('history','reveal'))
    p.add_argument('--layout',choices=('swe','rag','factor','transport','row-history','volatility','capacity-transfer','multi-passage','multi-qa','topic','question','online-context','order','census','long-agent','long-agent-external','tool-decision-loss','asym','path-eval','downstream','coarse-order',*CHUNK_LAYOUTS,*PATH_LAYOUTS),default='swe');a=p.parse_args()
    if a.action=='freeze':
        data=decisions();target=OUT/'device-lock.json'
        if target.exists():assert read(target)==data
        else:atomic_json(target,data)
        print(len(data['rows']),'device choices')
    elif a.action=='report':
        data=report();atomic_json(OUT/'device-results.json',data);print(data['groups'])
    else:
        if not a.stage:p.error('stage required')
        if a.action=='prepare':
            assert a.layout=='swe';prepare(a.stage)
        else:{'submit':submit,'collect':collect}[a.action](a.stage,a.layout)
