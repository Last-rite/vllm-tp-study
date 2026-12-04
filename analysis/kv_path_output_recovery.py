"""Validate the complete hardware output from a Slurm timeout during job teardown."""
import shlex
from shutil import copyfile
from zipfile import ZipFile
import numpy as np
from analysis.kv_cache_residency import digest, read
from analysis.kv_onpolicy_reveal import SEAL
from analysis.kv_overnight_device import stage_dir, ssh, scp
from analysis.kv_overnight_screen import OUT, atomic_json, private_rows


def recover():
    phase='path-eval-device-reveal'
    p=stage_dir('reveal','path-eval')
    failed=read(OUT/'path-eval-timeout.json')
    job=(p/'job').read_text().strip()
    assert job==failed['job'] and failed['inputs']==digest(p/'checksums')
    fields=failed['sacct'].split('|')
    assert fields[:3]==[job,'TIMEOUT','0:0']
    rawlog=OUT/f'path-eval-timeout-{job}.txt'
    assert digest(rawlog)==failed['log']
    packet=private_rows(p/'probe.json.gz')
    assert packet['decision_sha256']==digest(SEAL)
    keys={r['id']+'/'+w:r['length'] for r in packet['cases'] for w in 'AB'}
    assert rawlog.read_text().splitlines()[-1]==f"job {job} reveal cases {len(packet['cases'])} vectors {len(keys)}"
    remote=(p/'remote').read_text().strip()
    src=p/'scores.npz'
    sha=ssh('cd '+shlex.quote(remote)+' && sha256sum scores.npz').split()[0]
    scp(['nano5:'+remote+'/scores.npz',src])
    assert digest(src)==sha
    with ZipFile(src) as z:assert z.testzip() is None
    with np.load(src) as f:
        assert len(f.files)==len(keys) and f.files==list(keys)
        for r in packet['cases']:
            a,b=(f[r['id']+'/'+w] for w in 'AB')
            assert (r['length'],)==a.shape and np.isfinite(a).all() and np.array_equal(a,b)
    copyfile(src,OUT/(phase+'-scores.npz'))
    atomic_json(OUT/(phase+'-accounting.json'),dict(job=job,state='TIMEOUT',gpu_seconds=int(fields[3]),tres=fields[5],
                preserved_complete=True,verified_vectors=len(keys),scores_sha256=sha,inputs=failed['inputs'],log=failed['log']))
    print(job,'verified',len(keys),'vectors from timeout, charged seconds',fields[3])


if __name__=='__main__':recover()
