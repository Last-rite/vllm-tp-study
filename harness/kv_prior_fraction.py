"""Measure completed prior observations without loading any focal target prompt."""
import gzip,json,os
from pathlib import Path
import torch
from kv_long_context_labels import load_model,score

@torch.inference_mode()
def main():
    with gzip.open('probe.json.gz','rt') as f: spec=json.load(f)
    assert 'H100' in torch.cuda.get_device_name()
    model=load_model()
    result=dict(job=os.environ['SLURM_JOB_ID'],design=spec['design'],rows=[])
    for e in spec['cases']:
        n=e['length'];o=e['origin'];p=e['target']
        assert o['tokens'][o['start']:o['start']+n]==p['tokens'][p['start']:p['start']+n]
        v=score(model,dict(length=n,views=dict(A=o,B=o,Z=p)),512)
        result['rows'].append(dict(id=e['id'],n=n,failed=int((v>spec['tau']).sum())))
    Path('prior.json').write_text(json.dumps(result,allow_nan=False))
    print('completed prior pairs',len(result['rows']))
if __name__=='__main__':main()
