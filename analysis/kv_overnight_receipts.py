"""Check each local Slurm receipt against its archived raw outputs, and account for pending work."""
import re

from analysis.kv_cache_residency import digest, read
from analysis.kv_overnight_screen import OUT, PRIVATE, atomic_json
from analysis.kv_long_answer_quality import public_answers


def verify(cutoff=None):
    receipts = {}
    for path in sorted(OUT.glob('*-accounting.json')):
        if cutoff is not None and path.stat().st_mtime>cutoff:continue
        record = read(path); stage = path.name.removesuffix('-accounting.json'); job = record['job']
        if job in receipts:
            raise ValueError('duplicate accounting receipt for '+job)
        match = re.search(r'(?:^|,)gres/gpu=(\d+)(?:,|$)', record['tres'])
        recovered=record.get('preserved_complete',False)
        assert match and record.get('exit','0:0')=='0:0'
        if recovered:
            assert stage=='path-eval-device-reveal' and record['state']=='TIMEOUT'
            assert digest(OUT/f'path-eval-timeout-{job}.txt')==record['log']
        else:
            assert record['state']=='COMPLETED'
        gpus = int(match[1]); seconds = record['gpu_seconds']
        assert seconds >= 0 and seconds % gpus == 0
        if 'files' in record:
            outputs = {stage+'-'+name:sha for name,sha in record['files'].items()}
        elif 'raw_scores' in record:
            raw = PRIVATE / stage / 'answers.raw.json'
            assert digest(raw)==record['raw_scores']
            public = stage+'-answers.json'
            assert public_answers(raw)==read(OUT/public)
            outputs = {public:digest(OUT/public)}
        elif 'scores_sha256' in record:
            outputs = {stage+'-scores.npz': record['scores_sha256'], stage+'-inputs.sha256': record['inputs']}
        else:
            raw = stage+'-raw.json' if stage.startswith('live-pilot') else stage+'.json'
            outputs = {raw:record['sha256']}
        for name,expected in outputs.items():
            if digest(OUT/name)!=expected:
                raise ValueError('SHA-256 mismatch in '+name)
        receipts[job]=dict(stage=stage, gpus=gpus, elapsed_s=seconds//gpus, gpu_seconds=seconds,
                           receipt_sha256=digest(path), verified=sorted(outputs), state=record['state'])
    failures={}
    for f in sorted(OUT.glob('*-failure-*.json')):
        if cutoff is not None and f.stat().st_mtime>cutoff:continue
        rec=read(f);job=rec['job'];stage=f.name.split('-failure-')[0]
        assert job not in receipts and job not in failures and rec['state']=='FAILED'
        assert digest(OUT/f'{stage}-failed-{job}.txt')==rec['log']
        assert digest(OUT/f'{stage}-failed-{job}-inputs.sha256')==rec['inputs']
        failures[job]=dict(stage=stage,state=rec['state'],gpu_seconds=rec['gpu_seconds'],receipt_sha256=digest(f))
    known = sum(r['gpu_seconds'] for r in receipts.values())+sum(r['gpu_seconds'] for r in failures.values())
    pending = {}
    for path in sorted(OUT.glob('*-submission.json')):
        if cutoff is not None and path.stat().st_mtime>cutoff:continue
        job = read(path)
        if job['job'] not in receipts and job['job'] not in failures:
            pending[job['job']]=dict(stage=path.name.removesuffix('-submission.json'), receipt_sha256=digest(path),
                     maximum_gpu_seconds=job['request_gpus']*job['maximum_wall_seconds'])
    assert receipts
    recovered=[j for j,r in receipts.items() if r['state']!='COMPLETED']
    return dict(completed_jobs=len(receipts)-len(recovered), recovered_outputs_from_uncompleted_jobs=recovered,
                completed_gpu_seconds=sum(r['gpu_seconds'] for r in receipts.values() if r['state']=='COMPLETED'),
                total_verified_allocation_gpu_seconds=known, gpu_hours=known/3600,
                upper_bound_including_uncollected_gpu_seconds=known+sum(j['maximum_gpu_seconds'] for j in pending.values()),
                completed=receipts, failed_without_outputs=failures, pending_collection=pending)


if __name__=='__main__':
    result=verify();atomic_json(OUT/'verified-job-ledger.json',result)
    print('verified jobs',result['completed_jobs'],'allocated GPU-seconds',result['total_verified_allocation_gpu_seconds'],
          'upper bound',result['upper_bound_including_uncollected_gpu_seconds'])
