"""Build chronological source-matched interventions and freeze their pre-dispatch routes."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import random

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from analysis.kv_absolute_rows import active_counts, forecasts, make_entries
from analysis.kv_causal_tools import (OLD as PILOT, OUT as EARLY, WORK as SOURCE, LATEST,
                                      features, read_gzip, save_gzip, view_at)
from analysis.kv_chronological_history import N44, ROLES, TOKENIZER
from analysis.kv_context_overlap import write
from analysis.kv_fresh_policy import calibration, digest, time_choice
from analysis.kv_fresh_inputs import OUT as FRESH, timed_case

OUT = Path("results/kv/matched_tool_state")
WORK = Path("../kv-matched-tool-work")
MODES = ("changed_B","changed_A","stable","exact","short")


def read(p):
    return json.loads(p.read_text())


def h(text):
    return hashlib.sha256(text.encode()).hexdigest()


def tail(v):
    return v["tokens"][v["start"]-128:v["start"]]


def candidate(views):
    """First lexicographic quadruple satisfying only observable token conditions."""
    for a, va in enumerate(views):
        for b in range(a+1,len(views)-2):
            vb = views[b]
            if tail(va) == tail(vb):
                continue
            for c in range(b+1,len(views)-1):
                fb, fc = vb["tokens"][:64], views[c]["tokens"][:64]
                if fb == fc:
                    continue
                for d in range(c+1,len(views)):
                    fd = views[d]["tokens"][:64]
                    if fd != fb and fd != fc:
                        return (a,b,c,d)
    return None


def transformed(base, index):
    va, vb, vc, vd = base["source"]
    start = vb["start"]
    stable = vb["tokens"]
    assert all(len(v["tokens"])==1024 and v["start"]==start and v["tokens"][start:]==stable[start:]
               for v in base["source"])
    changed = stable[:start-128]+tail(va)+stable[start:]
    past = vc["tokens"][:64]+stable[64:]
    current = vd["tokens"][:64]+stable[64:]
    assert changed != stable and len({tuple(x[:64]) for x in (past,current,stable)})==3
    order = list(MODES)
    random.Random(int(h(base["task"])[:16],16)).shuffle(order)
    for mode in order:
        changed_w = {"changed_A":"A","changed_B":"B","short":"AB"[index%2]}.get(mode)
        offset = 1024-32-64 if mode=="short" else start
        def view(tokens):
            return dict(tokens=tokens,start=offset)
        views = {"Z":view(stable if mode=="exact" else current)}
        gens = {}
        for w in "AB":
            tokens = changed if w==changed_w else stable
            views[w] = view(tokens)
            views[w+"2"] = view(past)
            # Copy identity follows the donor through the mirror.
            copy = "changed" if w==changed_w else ("stable2" if not changed_w and w=="B" else "stable")
            gens[w] = base["task"]+"/"+copy+"/"+h(json.dumps(tokens))[:16]
        yield dict(task=base["task"]+"/"+mode,family=base["task"],condition=mode,changed=changed_w,
                   length=1024-offset,views=views,generations=gens)


def roster():
    tok = Tokenizer.from_file(str(TOKENIZER))
    assert digest(TOKENIZER)=="aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
    @lru_cache(maxsize=1024)
    def encode(role,text):
        return tok.encode(f"\n\n[{ROLES.get(role,role)}]\n"+text.strip(),add_special_tokens=False).ids
    old = read(EARLY/"cohort.json")
    previous = old["train"]+old["test"]+read(FRESH/"cohort.json")["roster"]+read(PILOT/"report.json")["roster"]
    excluded = {r["task"] for r in previous}
    with gzip.open(N44,"rt") as stream:
        excluded.update(json.loads(line)["family"] for line in stream)
    used = {r["unit"] for r in previous}
    opts, natural, scanned, eligible_tasks = defaultdict(list), {}, set(), set()
    source = read(PILOT/"shards.json")[:3]
    for shard, spec in enumerate(source):
        p = SOURCE/f"shard{shard}.parquet" if shard else Path("../kv-history-reliability-work/shard0.parquet")
        assert digest(p)==spec["sha256"]
        rownum=0
        for batch in pq.ParquetFile(p).iter_batches(batch_size=16,columns=["instance_id","trajectory"]):
            for item in batch.to_pylist():
                task=item["instance_id"]
                row=rownum
                rownum+=1
                scanned.add(task)
                if task in excluded:
                    continue
                eligible_tasks.add(task)
                tr=item["trajectory"]
                if isinstance(tr,str):
                    tr=json.loads(tr)
                positions=defaultdict(list)
                for i,m in enumerate(tr):
                    if i>=2 and m["role"]=="user" and m["text"]:
                        positions[m["text"].strip()].append(i)
                for unit, inds in positions.items():
                    if len(inds)<4 or h(unit) in used or not 288<=len(encode("user",unit))<=452:
                        continue
                    views=[(i,view_at(tr,i,encode)) for i in inds]
                    views=[(i,v) for i,v in views if len(v["tokens"])==1024]
                    if len(views)<4:
                        continue
                    pos, vv=zip(*views)
                    if task not in natural:
                        target=tail(vv[3])
                        natural[task]=dict(equal=sum(tail(v)==target for v in vv[:2]),
                                           exact=sum(v["tokens"]==vv[3]["tokens"] for v in vv[:2]))
                    pick=candidate(vv)
                    if pick:
                        opts[task].append(dict(task=task,unit=h(unit),shard=shard,row=row,
                                               positions=[pos[i] for i in pick],source=[vv[i] for i in pick]))
            encode.cache_clear()
    chosen, repos=[],set()
    for task in sorted(opts,key=h):
        repo=task.rsplit("-",1)[0]
        if repo in repos:
            continue
        for opt in sorted(opts[task],key=lambda o:(o["shard"],o["row"],o["positions"][0])):
            if opt["unit"] not in used:
                chosen.append(opt)
                used.add(opt["unit"])
                repos.add(repo)
                break
        if len(chosen)==6:
            break
    rows=[e for i,src in enumerate(chosen) for e in transformed(src,i)]
    WORK.mkdir(exist_ok=True)
    save_gzip(WORK/"episodes.json.gz",rows)
    save_gzip(WORK/"probe.json.gz",[dict(task=r["task"],split="test",length=r["length"]-32,
               views={k:r["views"][k] for k in LATEST}) for r in rows])
    return dict(protocol=digest(OUT/"protocol.md"),episodes=digest(WORK/"episodes.json.gz"),
                probe=digest(WORK/"probe.json.gz"),shards=source,scanned_tasks=len(scanned),unexcluded_tasks=len(eligible_tasks),
                natural=dict(tasks=len(natural),equal_128=dict(Counter(r["equal"] for r in natural.values())),
                             any_exact=sum(r["exact"]>0 for r in natural.values())),
                qualifying_tasks=len(opts),families=[{k:v for k,v in src.items() if k!="source"} for src in chosen])


def freeze():
    cohort=read(OUT/"cohort.json")
    assert digest(WORK/"episodes.json.gz")==cohort["episodes"] and len(cohort["families"])>=4
    episodes=read_gzip(WORK/"episodes.json.gz")
    rows=read_gzip(SOURCE/"roster.json.gz")
    prior=read(EARLY/"input-manifest.json")
    assert digest(SOURCE/"roster.json.gz")==read(EARLY/"cohort.json")["roster_sha"] and digest(EARLY/"scores.npz")==prior["scores"]
    tau=prior["fit"]["tau"]
    with np.load(EARLY/"scores.npz") as labels:
        train=make_entries(rows["train"],"train",labels,tau)
    with np.load(OUT/"priors.npz") as scores:
        assert set(scores.files)=={e["task"]+"/prior"+w for e in episodes for w in "AB"}
        test=make_entries(episodes,"test",scores,tau)
        priors={k:scores[k].tolist() for k in scores}
    dev,cal=calibration()
    assert cal["accepted"]
    preds=defaultdict(lambda:defaultdict(list))
    for arm, centers, offsets in forecasts(train,test):
        for r,c in zip(test,centers,strict=True):
            counts=active_counts(r,c,offsets)
            assert r["n"]==1024 and min(counts)>=min(dev) and max(counts)<=max(dev)
            preds[r["task"]][arm].append(float(np.mean([dev[k] for k in counts])))
    batches, policies=[],[]
    for b,i in enumerate(range(0,len(episodes),15),1):
        cases,controls=[],[]
        for e in episodes[i:i+15]:
            t=e["task"]
            case=timed_case(e)
            case["group"]=e["condition"]
            for w in "AB":
                case["donors"][w]["generation"]=e["generations"][w]
            # Recompute a historical mask for both donors of each family at full model precision.
            if e["condition"]=="changed_B":
                for w in "AB":
                    controls.append(dict(task=t,worker=w,**e["views"][w+"2"],donor=case["donors"][w],
                                         scores=priors[t+"/prior"+w]))
            p=preds[t]
            f=features(e)
            ref=int(float(f@prior["fit"]["metadata"])>0)
            choices={k:time_choice(ms,ref,True,True) for k,ms in p.items()}
            choices["suffix"]=int(f[2]<0) if f[2] else choices["metadata"]
            policies.append(dict(task=t,family=e["family"],condition=e["condition"],changed=e["changed"],
                                 choices=choices,forecast=p,eligible=e["length"]-32,
                                 prior_fraction=[float(np.mean(np.asarray(priors[t+"/prior"+w])>tau)) for w in "AB"]))
            cases.append(case)
        fname=f"batch{b}.json.gz"
        save_gzip(WORK/fname,dict(tau=tau,cases=cases,prior_controls=controls))
        batches.append(dict(name=fname,sha=digest(WORK/fname),tasks=[c["request"] for c in cases]))
    return dict(protocol=cohort["protocol"],cohort=digest(OUT/"cohort.json"),priors=digest(OUT/"priors.npz"),
                curve=digest(FRESH/"grid-samples.json"),fit=digest(EARLY/"input-manifest.json"),tau=tau,
                batches=batches,rows=policies)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("roster","freeze"))
    stage=p.parse_args().stage
    result=roster() if stage=="roster" else freeze()
    dest=OUT/("cohort.json" if stage=="roster" else "lock.json")
    # JSON stringifies integer histogram keys.
    if dest.exists():
        assert read(dest)==json.loads(json.dumps(result))
    else:
        write(dest,result)
    print({k:v for k,v in result.items() if k in ("natural","qualifying_tasks","scanned_tasks","unexcluded_tasks")})
