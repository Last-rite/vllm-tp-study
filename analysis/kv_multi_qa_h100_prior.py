"""Prepare and seal genuine two-passage decisions on the QA-wrapped inputs."""
import argparse
import gzip
import json
import numpy as np

from analysis.kv_cache_residency import digest, read
from analysis.kv_multiple_policy import FIT, lock
from analysis.kv_overnight_device import prepare_inputs, stage_dir
from analysis.kv_overnight_screen import OUT, PRIVATE, atomic_json, private_rows

QA=OUT/'multi-qa-feasibility-results.json'
SEAL=OUT/'multi-qa-h100-choice-lock.json'


def inputs(name):
    path=PRIVATE/'multi-qa'/(name+'.json.gz')
    assert digest(path)==read(QA)['private'][name]
    return private_rows(path)


def stage():
    rows=inputs('history')
    assert len(rows)==48 and all(set(r['views'])=={'A','A2','B','B2'} for r in rows)
    prepare_inputs('history',rows,'multi-qa')


def choices():
    qa=read(QA);source=OUT/'multi-qa-device-history-scores.npz'
    acct=read(OUT/'multi-qa-device-history-accounting.json');root=stage_dir('history','multi-qa')
    assert acct['state']=='COMPLETED' and digest(source)==acct['scores_sha256'] and acct['inputs']==digest(root/'checksums')
    with gzip.open(root/'probe.json.gz','rt') as f:envelope=json.load(f)
    assert envelope==dict(stage='history',cases=inputs('history'),layout='row-history')
    tasks=inputs('dispatch');program=read(FIT);assert qa['fit']==digest(FIT)
    with np.load(source) as arrays:locks=lock(tasks,arrays,program)
    for t,rows in locks.items():
        for i,(r,task) in enumerate(zip(rows,tasks,strict=True)):
            ref=qa['metadata'][t][i//2]
            assert r['id']==task['id'] and task['request']==ref['id']
            pred=ref['variants'][i%2]
            for arm,field in (('signed_metadata','signed_gap'),('row_metadata','row_gap')):
                assert r['decision']['choices'][arm]==pred[arm] and abs(r['decision']['gaps'][arm]-pred[field])<1e-8
    out=dict(protocol=digest(OUT/'multi-qa-h100-protocol.md'),qa=digest(QA),fit=digest(FIT),actual_history=digest(source),
             job=acct['job'],arms=locks)
    if SEAL.exists():assert read(SEAL)==out
    else:atomic_json(SEAL,out)
    print('locked',len(tasks),'QA decisions per threshold before decoding')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('stage','lock'));a=p.parse_args()
    stage() if a.mode=='stage' else choices()
