"""Find a deployment-visible natural slice on untouched SWE shards and lock its routers."""
import argparse
from collections import Counter, defaultdict, deque
from functools import lru_cache
import gzip
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from analysis.kv_absolute_rows import active_counts, forecasts, make_entries
from analysis.kv_causal_tools import LATEST, features, read_gzip, save_gzip, view_at
from analysis.kv_context_overlap import write
from analysis.kv_fresh_policy import calibration, digest, time_choice
from analysis.kv_matched_tool_state import EARLY, FRESH, N44, OUT as MATCHED, PILOT, ROLES, SOURCE, TOKENIZER, h, read
from analysis.kv_nano5_history_gate import context_features

OUT = Path("results/kv/natural_ambiguity")
WORK = Path("../kv-natural-ambiguity-work")
ROLES5 = ("A","B","A2","B2","Z")
STAGES = ("arrivals","five_occurrences","length_band","five_full","distinct_origins",
          "nonexact","suffix_close","metadata_close")


def train_data():
    info=read(EARLY/"input-manifest.json")
    assert digest(EARLY/"scores.npz")==info["scores"]
    assert digest(SOURCE/"roster.json.gz")==read(EARLY/"cohort.json")["roster_sha"]
    with np.load(EARLY/"scores.npz") as scores:
        train=make_entries(read_gzip(SOURCE/"roster.json.gz")["train"],"train",scores,info["fit"]["tau"])
    return train,info["fit"]


def entries(e, prior):
    # Metadata consumes columns 0..6 only. Historical fractions occupy column 7.
    for w,fraction in zip("AB",prior,strict=True):
        v=e["views"]
        n=len(v["Z"]["tokens"])
        eligible=e["length"]-32
        x=context_features(v["Z"],v[w])+context_features(v["Z"],v[w+"2"])
        yield dict(task=e["task"],w=w,n=n,eligible=eligible,feats=x+[eligible/n,fraction])


def predictions(train,rows,table,only_metadata=False):
    if not rows:
        return []
    dev=np.asarray([table[k] for k in range(min(table),1025)])
    out=[{} for _ in rows[::2]]
    for arm, centers, residuals in forecasts(train,rows):
        for j,(r,center) in enumerate(zip(rows,centers,strict=True)):
            counts=active_counts(r,center,residuals)
            assert min(counts)>=min(table) and max(counts)<=1024 and r["n"]==1024
            out[j//2].setdefault(arm,[]).append(float(dev[counts-min(table)].mean()))
        if only_metadata:
            assert arm=="metadata"
            break
    return out


def representatives(shard_dir=WORK, first=3, excluded_records=(), on_ambiguous=None):
    old=read(EARLY/"cohort.json")
    prev=old["train"]+old["test"]+read(FRESH/"cohort.json")["roster"]+read(PILOT/"report.json")["roster"]+read(MATCHED/"cohort.json")["families"]
    prev=prev+list(excluded_records)
    excluded={r["task"] for r in prev}
    with gzip.open(N44,"rt") as f:
        excluded.update(json.loads(line)["family"] for line in f)
    units={r["unit"] for r in prev}
    assert digest(TOKENIZER)=="aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
    tok=Tokenizer.from_file(str(TOKENIZER))
    @lru_cache(maxsize=512)
    def encode(role,text):
        return tok.encode(f"\n\n[{ROLES.get(role,role)}]\n"+text.strip(),add_special_tokens=False).ids
    train,_=train_data()
    table,cal=calibration()
    assert cal["accepted"]
    counts=Counter()
    tasks={k:set() for k in STAGES}
    scanned=set()
    reps={}
    pending=[]
    def mark(stage,task,n=1):
        counts[stage]+=n
        tasks[stage].add(task)
    def flush():
        rows=[r for e in pending for r in entries(e,[0.,0.])]
        for e,p in zip(pending,predictions(train,rows,table,True),strict=True):
            delta=p["metadata"][0]-p["metadata"][1]
            if abs(delta)<=.50:
                t=e["task"]
                mark("metadata_close",t)
                if on_ambiguous is not None:
                    on_ambiguous(e)
                if t not in reps:
                    reps[t]=dict(e,metadata_ms=p["metadata"])
        pending.clear()
    shards=read(PILOT/"shards.json")[first:first+3]
    for si,spec in enumerate(shards,first):
        path=shard_dir/f"shard{si}.parquet"
        assert digest(path)==spec["sha256"]
        idx=-1
        for batch in pq.ParquetFile(path).iter_batches(batch_size=16,columns=["instance_id","trajectory"]):
            for rec in batch.to_pylist():
                idx+=1
                task=rec["instance_id"]
                scanned.add(task)
                if task in excluded:
                    continue
                tr=rec["trajectory"]
                if isinstance(tr,str):
                    tr=json.loads(tr)
                arrivals=[(i,m["text"].strip()) for i,m in enumerate(tr) if i>=2 and m["role"]=="user" and m["text"] and m["text"].strip()]
                if arrivals:
                    mark("arrivals",task,len(arrivals))
                instances=Counter(s for _,s in arrivals)
                windows=defaultdict(lambda:deque(maxlen=5))
                seen=Counter()
                for i,s in arrivals:
                    seen[s]+=1
                    if seen[s]>=5:
                        mark("five_occurrences",task)
                    if instances[s]<5:
                        continue
                    size=len(encode("user",s))
                    if not 288<=size<=452 or h(s) in units:
                        continue
                    if seen[s]>=5:
                        mark("length_band",task)
                    view=view_at(tr,i,encode)
                    if len(view["tokens"])!=1024:
                        continue
                    window=windows[s]
                    window.append((i,view))
                    if len(window)<5:
                        continue
                    mark("five_full",task)
                    pp,vv=zip(*window)
                    a,b,_,_,z=vv
                    if a["tokens"]==b["tokens"]:
                        continue
                    mark("distinct_origins",task)
                    if z["tokens"]==a["tokens"] or z["tokens"]==b["tokens"]:
                        continue
                    mark("nonexact",task)
                    suffix=[round(512*context_features(z,o)[2]) for o in (a,b)]
                    if abs(suffix[0]-suffix[1])>16:
                        continue
                    mark("suffix_close",task)
                    pending.append(dict(task=task,repo=task.rsplit("-",1)[0],unit=h(s),shard=si,row=idx,
                                        positions=list(pp),length=size,suffix=suffix,views=dict(zip(ROLES5,vv,strict=True))))
                    if len(pending)>=64:
                        flush()
            encode.cache_clear()
        flush()
        print("Scanned shard",si,flush=True)
    return [reps[t] for t in sorted(reps,key=h)],dict(shards=shards,scanned_tasks=len(scanned),
                eligible_task_ids=len(scanned-excluded),funnel={k:dict(events=counts[k],tasks=len(tasks[k])) for k in STAGES})


def save_inputs(work,out,chosen,inventory):
    save_gzip(work/"episodes.json.gz",chosen)
    save_gzip(work/"probe.json.gz",[dict(task=e["task"],length=e["length"]-32,split="test",
                                        views={k:e["views"][k] for k in LATEST}) for e in chosen])
    return dict(protocol=digest(out/"protocol.md"),**inventory,
                episodes=digest(work/"episodes.json.gz"),probe=digest(work/"probe.json.gz"),
                roster=[{k:v for k,v in e.items() if k!="views"} for e in chosen])


def scan():
    rows,inventory=representatives()
    return save_inputs(WORK,OUT,rows[:48],inventory)


def lock_history(scores_path,source,out=OUT,work=WORK):
    cohort=read(out/"cohort.json")
    assert cohort["protocol"]==digest(out/"protocol.md") and cohort["episodes"]==digest(work/"episodes.json.gz")
    es=read_gzip(work/"episodes.json.gz")
    train,fit=train_data()
    table,_=calibration()
    entries_all=[]
    info=[]
    with np.load(scores_path) as scores:
        assert set(scores.files)=={e["task"]+"/prior"+w for e in es for w in "AB"}
        for e in es:
            arrays=[scores[e["task"]+"/prior"+w] for w in "AB"]
            n=e["length"]-32
            assert all(x.shape==(n,) and np.isfinite(x).all() for x in arrays)
            k=[int((x>fit["tau"]).sum()) for x in arrays]
            entries_all.extend(entries(e,[v/n for v in k]))
            info.append(dict(task=e["task"],repo=e["repo"],unit=e["unit"],eligible=n,failed=k,
                             joint=10*abs(k[0]-k[1])>=n,suffix=e["suffix"]))
    pred=predictions(train,entries_all,table)
    for e,r,p in zip(es,info,pred,strict=True):
        assert np.allclose(e["metadata_ms"],p["metadata"],rtol=0,atol=1e-10)
        ref=int(features(e)@fit["metadata"]>0)
        choices={k:time_choice(ms,ref,True,True) for k,ms in p.items()}
        a,b=e["suffix"]
        choices["suffix"]=int(a<b) if a!=b else choices["metadata"]
        r.update(forecasts=p,choices=choices)
    selected=[]
    repos,units=set(),set()
    for r in info:
        if r["joint"] and r["repo"] not in repos and r["unit"] not in units and len(selected)<12:
            selected.append(r)
            repos.add(r["repo"])
            units.add(r["unit"])
    overrides=sum(r["choices"]["carry"]!=r["choices"]["metadata"] for r in selected)
    return dict(cohort=digest(out/"cohort.json"),score_source=source,scores=digest(scores_path),rows=info,
                selected=[r["task"] for r in selected],overrides=overrides,qualifies=len(selected)>=6 and overrides>=4)


def save_check(path,d):
    if path.exists():
        assert read(path)==d
    else:
        write(path,d)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=["scan","cpu","h100"])
    stage=p.parse_args().stage
    if stage=="scan":
        cohort=scan()
        save_check(OUT/"cohort.json",cohort)
        print(cohort["funnel"])
    else:
        result=lock_history(OUT/f"{stage}-priors.npz",stage)
        save_check(OUT/f"{stage}-lock.json",result)
        print("joint",sum(r["joint"] for r in result["rows"]),"roster",len(result["selected"]),"switches",result["overrides"])
