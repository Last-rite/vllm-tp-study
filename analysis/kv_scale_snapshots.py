"""Rebuild both workers' actual native-token prefix and interior caches under the frozen replay clock."""

import asyncio
from collections import Counter
import heapq
import json
import numpy as np
from analysis.kv_cache_residency import PrefixCache, Event, read, digest
from analysis.kv_openhands_replay import blocks, Sidecar, key
from analysis.kv_four_arm_dynamo import choose
from analysis.kv_scale_frame import PUB, WORK
from analysis.kv_long_agent_external import keep
from analysis.kv_overnight_screen import private_rows, atomic_json, fingerprint
from analysis.kv_recurrence_inputs import token_hash
from analysis.kv_selective_work import TAU


def render_group(clock):
    loaded = {}
    for rec in {e["record"] for e in clock}:
        with np.load(WORK / "views" / f"{rec}.npz", allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            loaded[rec] = {
                int(t): (m, z[t] if not m["oversize"] else None)
                for t, m in meta.items()
            }
    return loaded


async def main():
    frame = read(PUB / "frame.json")
    want = {(r["source_row"], r["turn"]): r for r in frame["rows"]}
    rowdata = []
    prior = {}
    seal = PUB / "snapshots.json"
    draws = {r["id"]: r for r in read(seal)["rows"]} if seal.exists() else {}
    public = []
    skipped = []
    ct = Counter()
    for clock in private_rows(WORK / "clock.json.gz"):
        sources = render_group(clock)
        caches = [PrefixCache(32768), PrefixCache(32768)]
        bank = Sidecar(2048)
        ends = []
        index = {}
        past = {}
        for ix, e in enumerate(clock):
            w, now = e["w"], e["t"]
            while ends and ends[0][0] <= now:
                _, _, rw, ev, ob = heapq.heappop(ends)
                caches[rw].dense_completion(ev)
                bank.finish(ob, rw)
            k = (e["record"], e["turn"])
            m, ids = sources[k[0]][k[1]]
            assert e["issue"] == m["issue"]
            if m["oversize"]:
                ct["oversize"] += 1
                if k in want:
                    skipped.append(
                        dict(issue=e["issue"], reason="native context >12288")
                    )
                continue
            ct["admitted"] += 1
            bs = blocks(ids.tobytes(), index)
            ev = Event(e["issue"], "native", len(ids), bs, k, None, 0, True)
            pre = [16 * c.match(ev) for c in caches]
            lo = m["start"]
            span = (
                None
                if lo is None
                else (
                    (e["issue"], key(ids[lo : lo + 2048].tobytes())),
                    key(ids[:lo].tobytes()),
                    lo,
                )
            )
            if k in want:
                workers = []
                for j in (0, 1):
                    held = bank.workers[j].get(span[0]) if span else None
                    worker = dict(
                        prefix=pre[j], origin=None, prior=None, history_key=None
                    )
                    if held and held[0] != span[1] and pre[j] <= lo:
                        orig_idx = held[2]
                        orig = past[orig_idx]
                        assert orig["done"] <= now and orig["worker"] == j
                        orig_tokens = orig["tokens"][: orig["start"] + 2048]
                        assert (
                            orig_tokens[orig["start"] :] == ids[lo : lo + 2048].tolist()
                        )
                        worker["origin"] = dict(tokens=orig_tokens, start=orig["start"])
                        if (
                            held[3] is not None
                            and len({span[1], held[0], held[1]}) == 3
                        ):
                            p = past[held[3]]
                            assert (
                                orig_idx < held[3] < ix
                                and orig["done"] <= p["done"] <= now
                                and p["worker"] == j
                                and p["prefix"] <= p["start"]
                            )
                            assert (
                                p["tokens"][p["start"] : p["start"] + 2048]
                                == orig_tokens[orig["start"] :]
                            )
                            worker["prior"] = dict(
                                tokens=p["tokens"], start=p["start"], prefix=p["prefix"]
                            )
                            h = fingerprint(
                                token_hash(orig_tokens),
                                orig["start"],
                                token_hash(p["tokens"]),
                                p["start"],
                                p["prefix"],
                            )
                            rec = dict(
                                id=h,
                                tokens=p["tokens"],
                                start=p["start"],
                                prefix=p["prefix"],
                                origin=worker["origin"],
                                length=2048,
                            )
                            assert h not in prior or prior[h] == rec
                            prior[h] = rec
                            worker["history_key"] = h
                    workers.append(worker)
                t = ids.tolist()
                dest = await choose(t, pre)
                assert dest["observed"] == pre and pre[dest["worker"]] == max(pre)
                worker = dest["worker"]
                if pre[0] == pre[1] and e["issue"] in draws:
                    prior_draw = draws[e["issue"]]
                    assert prior_draw["tie"] and prior_draw["target"] == token_hash(t)
                    worker = prior_draw["native"]
                row = dict(
                    id=e["issue"],
                    tokens=t,
                    start=lo,
                    length=2048,
                    workers=workers,
                    native=worker,
                )
                rowdata.append(row)
                public.append(
                    dict(
                        id=e["issue"],
                        target=token_hash(t),
                        record=k[0],
                        turn=k[1],
                        tokens=len(t),
                        gold=m["gold"],
                        tool=want[k]["tool"],
                        start=lo,
                        native=worker,
                        tie=pre[0] == pre[1],
                        prefixes=pre,
                        origins=[
                            token_hash(a["origin"]["tokens"]) if a["origin"] else None
                            for a in workers
                        ],
                        histories=[a["history_key"] for a in workers],
                    )
                )
            if span:
                past[ix] = dict(
                    tokens=ids.tolist(),
                    start=lo,
                    prefix=pre[w],
                    worker=w,
                    done=e["done"],
                )
            ob = bank.inspect(span, pre, w, ix, k[0])
            heapq.heappush(ends, (e["done"], ix, w, ev, ob))
    assert sorted(x["id"] for x in public) + [] == sorted(
        r["issue"]
        for r in frame["rows"]
        if r["issue"] not in {x["issue"] for x in skipped}
    )
    target_ids = {r["target"] for r in public}
    assert all(token_hash(p["tokens"]) not in target_ids for p in prior.values())
    keep(
        seal,
        dict(
            frame=digest(PUB / "frame.json"),
            clock=digest(WORK / "clock.json.gz"),
            counts=dict(ct),
            excluded=skipped,
            rows=public,
            prior_ids=sorted(prior),
        ),
    )
    atomic_json(
        WORK / "prior-packet.json.gz",
        dict(design=digest(seal), tau=TAU, cases=list(prior.values())),
    )
    atomic_json(
        WORK / "target-packet.json.gz",
        dict(design=digest(seal), tau=TAU, cases=rowdata),
    )
    print("targets", len(public), "priors", len(prior), "skipped", skipped, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
