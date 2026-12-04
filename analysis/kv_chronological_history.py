"""Screen ordered tool-output repetitions without running a language model."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
from tokenizers import Tokenizer

from analysis.kv_context_overlap import write
from analysis.kv_history_sweep import digest

OUT = Path("results/kv/chronological_history")
WORK = Path("../kv-history-reliability-work")
TOKENIZER = Path("../kv-e1-inputs/tokenizer.json")
N44 = Path("../kv-hengliao-evidence/results/kv/swe_h100/episodes.jsonl.gz")
ROLES = {"user":"observation", "ai":"assistant"}


def occurrences(messages):
    by_unit = defaultdict(list)
    for i in range(2,len(messages)-1):
        m = messages[i]
        if m["role"] == "user" and m["text"] and messages[i+1]["role"] == "ai":
            unit = m["text"].strip()
            by_unit[unit].append(i)
    return by_unit


def episode_positions(messages, inds, encode):
    chosen, contexts = [], set()
    for i in inds:
        parts = []
        remaining = 6144
        for j in range(i-1,0,-1):
            m = messages[j]
            ids = encode(m["role"],m["text"] or "")
            parts.append(ids[-remaining:])
            remaining -= len(parts[-1])
            if remaining == 0:
                break
        context = tuple(x for part in reversed(parts) for x in part)
        if context in contexts:
            continue
        contexts.add(context)
        chosen.append(i)
        if len(chosen)==7:
            return chosen
    return []


def scan(index):
    path = WORK/f"shard{index}.parquet"
    manifest = json.loads((OUT/"shards.json").read_text())
    assert digest(path)==manifest[index]["sha256"]
    assert digest(TOKENIZER)=="aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
    tok = Tokenizer.from_file(str(TOKENIZER))
    @lru_cache(maxsize=512)
    def encode(role,text):
        return tok.encode(f"\n\n[{ROLES.get(role,role)}]\n"+text.strip(),add_special_tokens=False).ids
    tasks, candidates, counts = set(), [], Counter()
    groups = pq.ParquetFile(path).iter_batches(batch_size=16,columns=["instance_id","trajectory"])
    for group in groups:
        for record in group.to_pylist():
            tr = record["trajectory"]
            if isinstance(tr,str):
                tr=json.loads(tr)
            task=record["instance_id"]
            tasks.add(task)
            row=counts["trajectories"]
            counts["trajectories"]+=1
            for unit,inds in occurrences(tr).items():
                if len(inds)<2:
                    continue
                if not 48<=len(encode("user",unit))<=512:
                    continue
                counts["at_least_two"]+=1
                counts["at_least_four"]+=int(len(inds)>=4)
                if len(inds)<7:
                    continue
                counts["at_least_seven"]+=1
                chosen=episode_positions(tr,inds,encode)
                if chosen:
                    candidates.append(dict(shard=index,row=row,task=task,positions=chosen,
                                           unit=hashlib.sha256(unit.encode()).hexdigest()))
        encode.cache_clear()
    out=dict(shard=index,tasks=sorted(tasks),counts=dict(counts),episodes=candidates)
    write(WORK/f"candidates-{index}.json",out)
    print(index,dict(counts),len(candidates),len({r["task"] for r in candidates}),flush=True)


def roster(candidates):
    # Maximum bipartite matching gives each selected task its own tool output.
    edges=defaultdict(dict)
    for r in candidates:
        edges[r["task"]].setdefault(r["unit"],r)
    seen_unit={}
    def assign(task,seen):
        for unit in sorted(edges[task]):
            if unit in seen:
                continue
            seen.add(unit)
            if unit not in seen_unit or assign(seen_unit[unit],seen):
                seen_unit[unit]=task
                return True
        return False
    for task in sorted(edges):
        assign(task,set())
    return sorted((edges[t][u] for u,t in seen_unit.items()),key=lambda r:r["task"])


def report():
    with gzip.open(N44,"rt") as f:
        known={json.loads(line)["family"] for line in f}
    all_episodes, tasks, counts=[],set(),Counter()
    shards=sorted(WORK.glob("candidates-*.json"),key=lambda p:int(p.stem.split("-")[-1]))
    for i,path in enumerate(shards):
        blob=json.loads(path.read_text())
        assert blob["shard"]==i
        all_episodes.extend(blob["episodes"])
        tasks.update(blob["tasks"])
        counts.update(blob["counts"])
    unseen=[r for r in all_episodes if r["task"] not in known]
    picked=roster(unseen)
    feasible={r["task"] for r in all_episodes}
    return dict(shards_scanned=len(shards),counts=dict(counts),tasks=len(tasks),episodes=len(all_episodes),
                qualifying_tasks=len(feasible),known_qualifying_tasks=len(feasible & known),
                unseen_qualifying_tasks=len(feasible-known),unseen_distinct_units=len({r["unit"] for r in unseen}),
                roster_size=len(picked),roster=picked)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("index",type=int)
    args=p.parse_args()
    scan(args.index)
    result=report()
    write(OUT/"report.json",result)
    print("new-task unique-output roster",result["roster_size"],flush=True)
