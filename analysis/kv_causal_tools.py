"""Build a dispatch-causal trajectory split and lock predictions from historical measurements."""
import argparse
from collections import defaultdict
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from analysis.kv_chronological_history import N44, ROLES, TOKENIZER, occurrences
from analysis.kv_context_overlap import write
from analysis.kv_history_sweep import digest
from analysis.kv_nano5_history_gate import context_features, ridge

OUT = Path("results/kv/causal_tool_timing")
WORK = Path("../kv-tool-timing-work")
OLD = Path("results/kv/chronological_history")
ROLES_USED = ("A", "B", "A1", "B1", "A2", "B2", "Z")
LATEST = ("A", "B", "A2", "B2")


def save_gzip(path, obj):
    with path.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as stream:
        stream.write(json.dumps(obj, separators=(",", ":")).encode())


def read_gzip(path):
    with gzip.open(path, "rt") as stream:
        return json.load(stream)


def view_at(tr, pos, encode):
    unit = list(encode(tr[pos]["role"], tr[pos]["text"]))
    remaining = 1024 - len(unit)
    pieces = []
    for i in range(pos - 1, 0, -1):
        m = tr[i]
        p = encode(m["role"], m["text"] or "")[-remaining:]
        pieces.append(p)
        remaining -= len(p)
        if not remaining:
            break
    prefix = [t for p in reversed(pieces) for t in p]
    return dict(tokens=prefix + unit, start=len(prefix))


def select(index, quota, excluded_tasks, used_units):
    manifest = json.loads((OLD/"shards.json").read_text())
    path = Path("../kv-history-reliability-work/shard0.parquet") if index == 0 else WORK/f"shard{index}.parquet"
    assert digest(path) == manifest[index]["sha256"]
    assert digest(TOKENIZER) == "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
    tok = Tokenizer.from_file(str(TOKENIZER))

    @lru_cache(maxsize=512)
    def encode(role, text):
        return tok.encode(f"\n\n[{ROLES.get(role, role)}]\n"+text.strip(), add_special_tokens=False).ids

    options = defaultdict(list)
    rownum = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=16, columns=["instance_id", "trajectory"]):
        for record in batch.to_pylist():
            task, tr = record["instance_id"], record["trajectory"]
            row = rownum
            rownum += 1
            if task in excluded_tasks:
                continue
            if isinstance(tr, str):
                tr = json.loads(tr)
            for unit, inds in occurrences(tr).items():
                if len(inds) < 7:
                    continue
                fingerprint = hashlib.sha256(unit.encode()).hexdigest()
                if fingerprint in used_units or any(x["unit"] == fingerprint for x in options[task]):
                    continue
                length = len(encode("user", unit))
                if not 48 <= length <= 512:
                    continue
                views, positions, seen = {}, [], set()
                for p in inds:
                    v = view_at(tr, p, encode)
                    prefix = tuple(v["tokens"][:v["start"]])
                    if prefix in seen:
                        continue
                    views[ROLES_USED[len(views)]] = v
                    seen.add(prefix)
                    positions.append(p)
                    if len(views) == 7:
                        options[task].append(dict(task=task, unit=fingerprint, shard=index, row=row,
                                                  positions=positions, length=length, views=views))
                        break
        encode.cache_clear()
    selected = []
    for task in sorted(options, key=lambda t: hashlib.sha256(t.encode()).digest()):
        for opt in options[task]:
            if opt["unit"] not in used_units:
                used_units.add(opt["unit"])
                selected.append(opt)
                break
        if len(selected) == quota:
            break
    return selected


def inputs():
    with gzip.open(N44, "rt") as f:
        prior = {json.loads(line)["family"] for line in f}
    prior.update(r["task"] for r in json.loads((OLD/"report.json").read_text())["roster"])
    used_units = set()
    train = select(0, 96, set(), used_units)
    blocked = prior | {r["task"] for r in train}
    test = select(1, 24, blocked, used_units)
    if len(test) < 12:
        test.extend(select(2, 24-len(test), blocked | {r["task"] for r in test}, used_units))
    assert len(train) >= 12 and len(test) >= 12
    assert len({e["unit"] for e in train + test}) == len(train) + len(test)
    assert not {e["task"] for e in test} & blocked
    probe = []
    for split, rows in (("train", train), ("test", test)):
        for e in rows:
            u = e["views"]["A"]["tokens"][e["views"]["A"]["start"]:]
            assert e["positions"] == sorted(set(e["positions"])) and len(e["positions"]) == 7
            assert all(v["tokens"][v["start"]:] == u and len(v["tokens"]) <= 1024 for v in e["views"].values())
            names = (*LATEST, "Z") if split == "train" else LATEST
            probe.append(dict(task=e["task"], split=split, length=e["length"]-32,
                              views={n:e["views"][n] for n in names}))
    save_gzip(WORK/"probe.json.gz", probe)
    save_gzip(WORK/"roster.json.gz", dict(train=train, test=test))
    write(OUT/"cohort.json", dict(roster_sha=digest(WORK/"roster.json.gz"), probe_sha=digest(WORK/"probe.json.gz"),
          shards=json.loads((OLD/"shards.json").read_text())[:1+max(e["shard"] for e in test)],
          **{s:[{k:v for k,v in e.items() if k!="views"} for e in rows] for s,rows in (("train",train),("test",test))}))
    print("Frozen train/test", len(train), len(test), flush=True)


def features(e):
    v = e["views"]
    return np.concatenate([np.subtract(context_features(v["Z"], v[a]), context_features(v["Z"], v[b]))
                           for a,b in (("A","B"),("A2","B2"))])


def freeze():
    cohort = json.loads((OUT/"cohort.json").read_text())
    assert digest(WORK/"roster.json.gz") == cohort["roster_sha"]
    data = read_gzip(WORK/"roster.json.gz")
    train, test = data["train"], data["test"]
    with np.load(OUT/"scores.npz") as scores:
        def pair(e, moment):
            return np.stack([scores[e["task"]+"/"+moment+w] for w in "AB"])
        expected = {e["task"]+"/"+m+w for split,rows in data.items() for e in rows
                    for m in (("prior","target") if split=="train" else ("prior",)) for w in "AB"}
        assert set(scores.files) == expected
        raw = np.concatenate([pair(e,"target").ravel() for e in train])
        assert np.all(np.isfinite(raw))
        tau = float(np.median(raw[raw>0]))
        def observation(e):
            s = pair(e,"prior")
            assert s.shape==(2,e["length"]-32) and np.isfinite(s).all()
            a,b = (s > tau).mean(axis=1)
            return np.r_[features(e), a-b]
        x = np.stack([observation(e) for e in train])
        y = np.array([np.subtract(*(pair(e,"target") > tau).sum(axis=1)) for e in train])
        weights = np.ones(len(x))
        meta, hist = ridge(x[:,:-1],y,weights), ridge(x,y,weights)
        cut = float(np.median(abs(x[:,:-1] @ meta)))
        cases, roster, controls = [], [], []
        for e in test:
            z = e["views"]["Z"]
            row = observation(e)
            m, h = float(row[:-1]@meta), float(row@hist)
            close = abs(m) <= cut
            request = e["task"]
            anchors = list(range(len(z["tokens"])-32,len(z["tokens"])))
            matched = list(range(z["start"],anchors[0]))
            donors = {w:dict(e["views"][w], generation=request+"-"+w) for w in "AB"}
            if len(cases) < 2:
                for w in "AB":
                    past = e["views"][w+"2"]
                    controls.append(dict(task=request, worker=w, tokens=past["tokens"], start=past["start"],
                                         donor=donors[w], scores=scores[request+"/prior"+w].tolist()))
            cases.append(dict(request=request,group="chronological",tokens=z["tokens"],matched=matched,
                              anchors=anchors,mandatory=anchors,donors=donors))
            roster.append(dict(request=request,family=request,group="chronological",metadata=int(m>0),
                               history=int((h if close else m)>0),metadata_gap=m,history_gap=h,close=close,
                               prior_fraction_gap=float(row[-1]),eligible=len(matched)))
    save_gzip(WORK/"cases.json.gz",dict(tau=tau,cases=cases,prior_controls=controls))
    write(OUT/"input-manifest.json",dict(inputs=digest(WORK/"cases.json.gz"),scores=digest(OUT/"scores.npz"),
          cohort=digest(OUT/"cohort.json"),fit=dict(tau=tau,cut=cut,metadata=meta.tolist(),history=hist.tolist()),
          roster=roster))
    print("Frozen placements",len(roster),"close",sum(r["close"] for r in roster),
          "changed",sum(r["metadata"]!=r["history"] for r in roster))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["inputs","freeze"])
    {"inputs":inputs,"freeze":freeze}[p.parse_args().stage]()
