"""Quantify CPU/H100 replication before interpreting the independent changed-prompt sample."""
from pathlib import Path
import numpy as np
import torch

from analysis.kv_overnight_probe import historical_measure
from analysis.kv_overnight_screen import OUT,atomic_json,private_rows
from analysis.kv_cache_residency import FINAL,WORK,digest,read
from analysis.kv_e1_probe import Probe,measure
from analysis.kv_natural_ambiguity import train_data


def main():
    torch.set_num_threads(3)
    rows=private_rows(WORK/'episodes.json.gz')
    prior=read(FINAL/'lock.json')
    assert digest(WORK/'episodes.json.gz')==read(FINAL/'cohort.json')['episodes']
    tau=prior['tau']
    picks=[]
    # Work with explicitly changed targets because the production helper enforces this condition.
    # The control uses only the origin and prior views; replace its unused target by a sentinel.
    with np.load(FINAL/'h100-priors.npz') as recorded:
        probe=Probe(Path('../kv-e1-inputs'))
        for e in sorted(rows,key=lambda e:e['task'])[:2]:
            sample=dict(e,views=dict(e['views'],Z={'tokens':[-1]*1024,'start':e['views']['Z']['start']}))
            values,actual=historical_measure(sample,probe)
            for w in 'AB':
                ref=recorded[e['task']+'/prior'+w]
                dif=np.abs(actual[w]-ref)
                picks.append(dict(task=e['task'],worker=w,eligible=len(ref),cpu_failed=int((actual[w]>tau).sum()),
                      h100_failed=int((ref>tau).sum()),changed_flags=int(((actual[w]>tau)!=(ref>tau)).sum()),
                      max_abs_score_difference=float(dif.max()),mean_abs_score_difference=float(dif.mean())))
            v=values['A']
            assert not measure(v,v,torch.ones((v.shape[0],v.shape[1]*4))).any()
    atomic_json(OUT/'cpu-portability.json',dict(model='Qwen3-8B BF16 blocks 0–4',threshold=tau,rows=picks,
                h100_scores=digest(FINAL/'h100-priors.npz'),torch=str(torch.__version__),threads=torch.get_num_threads()))
    print(picks,flush=True)


if __name__=='__main__':main()
