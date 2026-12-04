"""Materialize pinned local token inputs, historical policy coefficients and control costs."""
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer

from analysis.kv_chronological_history import OUT, WORK, TOKENIZER, N44, ROLES, digest
from analysis.kv_context_overlap import write

NAMES = ("A","B","A1","B1","A2","B2","Z")


def main():
    tok=Tokenizer.from_file(str(TOKENIZER))
    def seg(m):
        return tok.encode(f"\n\n[{ROLES.get(m['role'],m['role'])}]\n"+(m['text'] or '').strip(),add_special_tokens=False).ids
    screen=json.loads((OUT/"report.json").read_text())
    per_shard=defaultdict(dict)
    for r in screen["roster"]:
        per_shard[r["shard"]].setdefault(r["row"],[]).append(r)
    episodes=[]
    for index, lookup in per_shard.items():
        offset=0
        for batch in pq.ParquetFile(WORK/f"shard{index}.parquet").iter_batches(batch_size=32,columns=["instance_id","trajectory"]):
            for i in range(len(batch)):
                if offset+i not in lookup:
                    continue
                row=batch.slice(i,1).to_pylist()[0]
                tr=row["trajectory"]
                for r in lookup[offset+i]:
                    assert row["instance_id"]==r["task"]
                    views={}
                    for n,pos in zip(NAMES,r["positions"],strict=True):
                        assert hashlib.sha256(tr[pos]["text"].strip().encode()).hexdigest()==r["unit"]
                        ctx=[]
                        for j in range(pos-1,0,-1):
                            ctx=seg(tr[j])[-(6144-len(ctx)):]+ctx
                            if len(ctx)==6144:
                                break
                        unit=seg(tr[pos]); start=len(ctx)
                        anchor=[] if n in ("A","B") else seg(tr[pos+1])[:32]
                        ids=ctx+unit+anchor
                        views[n]=dict(tokens=ids,start=start,question=list(range(start+len(unit),len(ids))))
                    assert len({tuple(p["tokens"][:p["start"]]) for p in views.values()})==7
                    episodes.append(dict(task=r["task"],length=len(unit),views=views))
            offset+=len(batch)
    episodes.sort(key=lambda e:e["task"])
    with gzip.open(N44,"rt") as f:
        original=[json.loads(next(f)) for _ in range(4)]
    controls=[dict(task=e["request"],length=e["length"],views=dict(zip(("A","B","A2","B2","Z"),
                          [*e["donors"],*e["primes"],e["target"]],strict=True))) for e in original]
    raw=WORK/"pilot-inputs.json.gz"
    with raw.open("wb") as stream, gzip.GzipFile(filename="",fileobj=stream,mode="wb",mtime=0) as f:
        f.write(json.dumps(dict(controls=controls,episodes=episodes),separators=(",",":")).encode())
    base=json.loads(open("results/kv/verifier_margin/N44-lock.json").read())
    fit=dict(tau=base["tau"],cut=base["cut"],metadata=base["fits"]["metadata"],failed=base["fits"]["failed"])
    import numpy as np
    with np.load("../kv-hengliao-evidence/results/raw/kvroute_swe_h100_qwen3-8b.npz") as d:
        controls=[]
        for i,e in enumerate(original):
            for p in range(4):
                mask=(d["episode"]==i)&(d["pair"]==p)
                ids=np.argsort(d["row"][mask])
                assert np.array_equal(d["row"][mask][ids],np.arange(e["length"]))
                controls.append((d["s"][mask][ids]>fit["tau"]).astype(int).tolist())
    write(WORK/"pilot-config.json",dict(fit=fit,expected=controls,inputs=digest(raw)))
    write(OUT/"pilot-manifest.json",dict(tasks=[e["task"] for e in episodes],controls=[e["request"] for e in original],
           inputs=digest(raw),config=digest(WORK/"pilot-config.json"),roster=digest(OUT/"report.json"),
           source_fit=digest(Path("results/kv/verifier_margin/N44-lock.json"))))


if __name__=="__main__":
    main()
