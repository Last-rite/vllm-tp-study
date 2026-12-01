"""Record pre-dispatch cutoffs and slice membership separately from target measurements."""
import argparse
import json
from pathlib import Path

import numpy as np

from analysis.kv_history_sweep import jsonlines


def covariates(ep, prior, tau):
    frac=(prior[:,:,0]<=tau).mean(1)
    return {"matched_length":ep["length"],"prior_pass_gap":abs(float(frac[1]-frac[0]))}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("assets","fresh","raw","output"):
        parser.add_argument(name,type=Path)
    a=parser.parse_args()
    tau=json.loads((a.assets/"paired"/"freeze.json").read_text())["fit"]["tau"]
    def extract(eps,directory):
        values={}
        for ep in eps:
            with np.load(directory/(ep["request"]+".prepare.npz")) as data:
                values[ep["family"]]=covariates(ep,data["prior"],tau)
        return values
    train=extract([e for e in jsonlines(a.assets/"episodes.jsonl") if e["split"]=="train"],a.assets/"paired")
    result={"thresholds":{key:float(np.median([r[key] for r in train.values()])) for key in next(iter(train.values()))},
            "fresh":extract(jsonlines(a.fresh),a.raw)}
    a.output.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
