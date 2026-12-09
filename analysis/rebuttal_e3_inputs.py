"""Rebuttal E3 inputs: question-first ContractNLI requests and frozen-scorer tables for the live runner.

Traffic
- Measured stream: all 1,037 SCROLLS ContractNLI validation requests (61 contracts), in native
  question-first rendering (`kv_scrolls_input_screen.prepare`, pinned revision).
- Calibration stream (disjoint): every request of the 61 training contracts with the lowest
  fingerprint("rebuttal-v1/e3-calibration", contract).
- A request is a 2,048-token span candidate when start + 2,048 + 32 <= length. Its donor key is
  the SHA-256 of the 2,048 span tokens.

Frozen scorer (no refit)
The live executor keeps no exact-prefix cache: question-first requests share at most one 16-token
block, so prefix = 0 on both workers and the ordinary gap is 0. The text model
(`kv_local_mode_transfer.LOCK`, `models["text"]`) then gives each donor's predicted verification
saving from
  x = inputs(2048, origin[:start+2048], last, target, 0.0)["previous"] ++ [0, n, last.prefix, len(last) - last.prefix],
where `last` is either the origin itself with prefix 0 or the latest request that verified with
that donor on that worker, as in `kv_scale_lock.score_snapshot`.

The table holds this prediction for every ordered (origin, last, target) triple of one contract.
It also holds the origin/target similarity used by the frozen tie rule. The runner reads these
values instead of shipping the analysis package.

  python3 -m analysis.rebuttal_e3_inputs        # writes ../kv-rebuttal-work/e3/inputs.json.gz
"""
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

WORK = Path("../kv-rebuttal-work/e3")
PUB = Path("results/rebuttal/e3")
N, TAIL = 2048, 32


def requests(split):
    from analysis.kv_scrolls_input_screen import prepare
    from analysis.kv_overnight_screen import fingerprint

    rows, excluded, ndocs = prepare("contract_nli", split)
    if split == "validation":
        assert (len(rows), ndocs, len(excluded)) == (1037, 61, 0)
    else:
        docs = sorted({r["doc"] for r in rows}, key=lambda d: fingerprint("rebuttal-v1/e3-calibration", d))[:61]
        keep = set(docs)
        rows = [r for r in rows if r["doc"] in keep]
    out = []
    for r in rows:
        ids, start = r["original"]
        t = list(ids)
        span = start + N + TAIL <= len(t)
        out.append(dict(id=r["id"], doc=r["doc"], start=start, tokens=t,
                        key=hashlib.sha256(np.asarray(t[start:start + N], dtype="<u4").tobytes()).hexdigest()
                        if span else None))
    return out


def doc_table(job):
    from analysis.kv_cache_residency import read
    from analysis.kv_local_mode_transfer import LOCK, predict
    from analysis.kv_openhands_history_ablation import inputs
    from analysis.kv_trust_inputs import similarity

    rows = job
    model = read(LOCK)["models"]["text"]
    m = len(rows)
    gain = np.full((m, m + 1, m), np.nan)       # [origin, last + 1 (0 = origin itself), target]
    sim = np.full((m, m), np.nan)
    for o, ro in enumerate(rows):
        if ro["key"] is None:
            continue
        orig = dict(tokens=ro["tokens"][: ro["start"] + N], start=ro["start"])
        for k, rk in enumerate(rows):
            if k == o or rk["key"] != ro["key"]:
                continue
            z = dict(tokens=rk["tokens"], start=rk["start"])
            sim[o, k] = similarity(orig, z)
            for p in range(-1, m):
                if p in (o, k):
                    continue
                if p >= 0 and rows[p]["key"] != ro["key"]:
                    continue
                last = dict(**orig, prefix=0) if p < 0 else dict(tokens=rows[p]["tokens"],
                                                                 start=rows[p]["start"], prefix=0)
                x = inputs(N, orig, last, z, 0.0)["previous"]
                feat = np.r_[x, 0, len(rk["tokens"]), last["prefix"], len(last["tokens"]) - last["prefix"]]
                gain[o, p + 1, k] = predict(model, feat)
    return dict(gain=np.where(np.isnan(gain), None, np.round(gain, 6)).tolist(),
                sim=np.where(np.isnan(sim), None, sim).tolist())


def build(name, reqs):
    docs = {}
    for i, r in enumerate(reqs):
        docs.setdefault(r["doc"], []).append(i)
    order = list(docs)
    with ProcessPoolExecutor(max_workers=6) as pool:
        tables = list(pool.map(doc_table, [[reqs[i] for i in docs[d]] for d in order], chunksize=2))
    return dict(requests=reqs, docs={d: dict(members=docs[d], **t) for d, t in zip(order, tables)})


def main():
    from analysis.kv_cache_residency import digest
    from analysis.kv_local_mode_transfer import LOCK
    from analysis.kv_overnight_screen import atomic_json

    WORK.mkdir(parents=True, exist_ok=True)
    val, cal = requests("validation"), requests("train")
    assert not {r["doc"] for r in val} & {r["doc"] for r in cal}
    out = dict(measure=build("measure", val), calibrate=build("calibrate", cal), span=N, tail=TAIL)
    path = WORK / "inputs.json.gz"
    with gzip.open(path, "wt") as f:
        json.dump(out, f)
    PUB.mkdir(parents=True, exist_ok=True)
    summary = {k: dict(requests=len(v["requests"]), contracts=len(v["docs"]),
                       span_candidates=sum(r["key"] is not None for r in v["requests"]),
                       tokens_median=float(np.median([len(r["tokens"]) for r in v["requests"]])),
                       tokens_max=max(len(r["tokens"]) for r in v["requests"]))
               for k, v in out.items() if isinstance(v, dict)}
    atomic_json(PUB / "inputs.json", dict(summary, inputs=digest(path), scorer=digest(LOCK)))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
