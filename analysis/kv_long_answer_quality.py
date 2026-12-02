"""Prepare a reproducible full-model quality panel and retrieve checkpointed Slurm results."""
import argparse
from pathlib import Path
import shlex
from shutil import copyfile
from statistics import mean

from analysis.kv_cache_residency import read,digest
from analysis.kv_history_report import paired
from analysis.kv_overnight_device import ssh,scp
from analysis.kv_overnight_screen import OUT,PRIVATE,atomic_json,fingerprint
from analysis.kv_rag_attention_transport import independent
from analysis.kv_rag_transfer_eval import cases
from analysis.kv_rag_transfer_inputs import CORPUS,ENC


def prepare():
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file(str(ENC))
    def enc(text):return tok.encode(text,add_special_tokens=False).ids
    lookup={q['id']:(article['title'],para['context'],q) for article in read(CORPUS)['data'] for para in article['paragraphs'] for q in para['qas']}
    groups=[sorted(rows,key=lambda e:fingerprint('overnight-full-answer-v1',e['id']))[:8] for rows in (cases(),independent())]
    rows=[r for pair in zip(*groups) for r in pair]
    assert len({r['id'] for r in rows})==len({r['article_sha256'] for r in rows})==len(rows)==16
    lead=enc('<|im_start|>user\nRead the supplied excerpts. Answer the final question with only the shortest correct answer from the text.\n\nExcerpts:\n')
    assert lead[0]==tok.token_to_id('<|im_start|>')
    tau={k:a['threshold'] for k,a in read(OUT/'rag-fit-lock.json')['arms'].items()}
    model_ref=(OUT.parent/'paired_executor/test-articles/run-513062/input-sha256').read_text().splitlines()
    model=[s for s in model_ref if '  model/' in s]
    assert len(model)==10
    meta=[]
    for shard in range(2):
        root=PRIVATE/f'quality-{shard}';root.mkdir(exist_ok=True);private=[]
        for e in rows[8*shard:8*shard+8]:
            title,context,q=lookup[e['question']]
            assert e['article_sha256']==fingerprint(title)
            z=e['views']['Z'];passage=z['tokens'][z['start']:z['start']+e['length']]
            paragraph=tok.encode(context,add_special_tokens=False)
            assert paragraph.ids[:e['length']]==passage
            boundary=paragraph.offsets[e['length']-1][1]
            assert any(ans['answer_start']+len(ans['text'])<=boundary for ans in q['answers'])
            suffix=enc('\n\nFinal question: '+q['question']+'\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')
            v={}
            for w in ('A','B','Z'):
                old=e['views'][w]
                tokens=lead+old['tokens']+(suffix if w=='Z' else [])
                v[w]=dict(tokens=tokens,start=len(lead)+old['start'])
            private.append(dict(id=e['id'],length=e['length'],answers=[a['text'] for a in q['answers']],views=v))
            meta.append(dict(id=e['id'],shard=shard,article_sha256=e['article_sha256'],question=e['question'],eligible=e['length'],
                role_inputs={w:fingerprint(v[w]) for w in v},target_tokens=len(v['Z']['tokens']),target_offset=v['Z']['start']))
        raw=root/'probe.json.gz';atomic_json(raw,dict(families=private,thresholds=tau))
        overrides={'kv_executor.py':Path('../kv-sparse-timing-work/kv_executor.py'),'long_answer_probe.sbatch':Path('scripts/nano5/long_answer_probe.sbatch')}
        for n in ('kv_packed_prefill.py','kv_paired_run.py','kv_long_answer_probe.py'):overrides[n]=Path('harness')/n
        for n,p in overrides.items():copyfile(p,root/n)
        (root/'checksums').write_text(''.join(f'{digest(root/n)}  {n}\n' for n in ['probe.json.gz',*overrides])+'\n'.join(model)+'\n')
        copyfile(root/'checksums',OUT/f'quality-inputs-{shard}.sha256')
    atomic_json(OUT/'quality-roster.json',dict(protocol=digest(OUT/'quality-protocol.md'),thresholds=tau,rows=meta))


def submit(i):
    root=PRIVATE/f'quality-{i}';job_marker=root/'job';assert not job_marker.exists()
    if i:
        data=read(OUT/'quality-0-answers.json')
        assert len(data['rows'])==8 and mean(r['dense']['f1'] for r in data['rows'])>=.5
    base=Path('../kv-history-reliability-work/remote_trial.txt').read_text().strip()
    model=Path('../kv-sparse-timing-work/run-dir.txt').read_text().strip()+'/model'
    remote=ssh('mktemp -d '+shlex.quote(base+f'/overnight-answer-q{i}-XXXXXXXX'))
    (root/'remote').write_text(remote+'\n')
    scp([*[p for p in sorted(root.iterdir()) if p.name not in ('remote','job')],'nano5:'+remote+'/'])
    job=ssh('cd '+shlex.quote(remote)+' && ln -s '+shlex.quote(model)+' model && sbatch --parsable long_answer_probe.sbatch > submitted-id && cat submitted-id')
    assert job.isdigit();job_marker.write_text(job+'\n');print(job)


def collect(i):
    root=PRIVATE/f'quality-{i}';remote=(root/'remote').read_text().strip();job=(root/'job').read_text().strip()
    acct=ssh('sacct -n -X -j '+job+' --format=JobID,State,ExitCode,ElapsedRaw,AllocTRES -P');print(acct,flush=True)
    f=acct.split('|')
    if len(f)<5 or f[1] in ('PENDING','RUNNING','COMPLETING'):return
    assert f[0]==job
    dst=OUT/f'quality-{i}-answers.json'
    scp(['nano5:'+remote+'/slurm-'+job+'.log',OUT/f'quality-{i}-{job}.txt'])
    has=ssh('cd '+shlex.quote(remote)+' && if test -f answers.json; then sha256sum answers.json; else echo missing; fi')
    completed=f[1:3]==['COMPLETED','0:0']
    if has!='missing':
        raw=root/'answers.raw.json';scp(['nano5:'+remote+'/answers.json',raw]);assert digest(raw)==has.split()[0]
        a=read(raw)
        # Public evidence retains token digests, metrics and independent gold evaluation.
        for row in a['rows']:
            for score in [row['dense'],*row['arms'].values()]:
                ids=score.pop('ids');score['sequence_sha256']=fingerprint(ids);score['output_tokens']=len(ids)
                score.pop('answer')
        if completed:assert len(a['rows'])==8
        atomic_json(dst,a)
    atomic_json(OUT/f'quality-{i}-accounting.json',dict(job=job,state=f[1],exit=f[2],gpu_seconds=int(f[3]),tres=f[4],raw_scores=has.split()[0]))
    if not completed:raise RuntimeError(acct)


def report():
    paths=sorted(OUT.glob('quality-[01]-answers.json'));rows=[r for p in paths for r in read(p)['rows']]
    assert rows and len({r['id'] for r in rows})==len(rows)
    result={}
    for t in ('fixed','development_median'):
        def vs(r):return [r['arms'][w+'/'+t] for w in 'AB']
        assert all(a['same_tokens']==(a['sequence_sha256']==r['dense']['sequence_sha256']) for r in rows for a in vs(r))
        correct=[r for r in rows if r['dense']['em']]
        result[t]=dict(dense_f1=mean(r['dense']['f1'] for r in rows),dense_em=sum(r['dense']['em'] for r in rows),
            paired_f1_difference=paired([mean(a['f1'] for a in vs(r))-r['dense']['f1'] for r in rows]),
            sparse_em=sum(a['em'] for r in rows for a in vs(r)),donor_options=2*len(rows),
            exact_dense_sequence=sum(a['same_tokens'] for r in rows for a in vs(r)),same_first=sum(a['same_first'] for r in rows for a in vs(r)),
            donor_dependent_em=sum(vs(r)[0]['em']!=vs(r)[1]['em'] for r in rows),
            dense_correct_options=2*len(correct),lost_correct_answers=sum(not a['em'] for r in correct for a in vs(r)),
            mean_rows_reused=mean(a['reused'] for r in rows for a in vs(r)),mean_rows_eligible=mean(r['eligible'] for r in rows))
    d=dict(protocol=digest(OUT/'quality-protocol.md'),shards={p.name:digest(p) for p in paths},families=len(rows),
           forced_fresh_controls=[r['control'] for r in rows if 'control' in r],thresholds=result)
    atomic_json(OUT/'quality-results.json',d);print(d)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=('prepare','submit','collect','report'));p.add_argument('--shard',type=int,choices=(0,1),default=0);a=p.parse_args()
    if a.stage in ('submit','collect'):{'submit':submit,'collect':collect}[a.stage](a.shard)
    else:{'prepare':prepare,'report':report}[a.stage]()
