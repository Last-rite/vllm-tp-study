"""Rebuttal E4: span length and cache capacity sweeps on the 41,148-turn OpenHands cohort (CPU stages).

Everything except the swept quantity is fixed:
- the fresh-CPU clock and views (../kv-four-arm-work/openhands-fresh-cpu);
- completion-visible writes, 16-token prefix blocks and eviction rules;
- the frozen scorers;
- the excluded-issue set.

`bounds` re-extracts, for every admitted turn whose newest message is a tool response, the token
index where the response starts (cstart) and the number of whole tokens inside the response (room).
It asserts that the re-rendered token IDs are identical to the archived views. A turn is a span-S
candidate when room >= S + 32. The original renderer stored a start only when 2,080 tokens fit,
which is the S = 2,048 case.

`screen S P I [slots]` replays the cohort with:
- span S;
- P exact-prefix tokens per worker;
- I interior tokens per worker, giving I // S donor slots (or a fixed slot count when `slots` is
  given).

The frozen scorer is applied with the current length S (transfer for S != 2,048), and the Guard veto
uses S. The setting S = 2,048, P = I = 32,768 must reproduce the archived 310 donor rows and their
decisions exactly; `screen` asserts this.

Tie draws reuse the archived native worker where it exists. Other turns use the same Dynamo 1.6.0
choice the original replay made. Every row stores the options for each tied worker, so the tie
sensitivity can be computed.

  python3 -m analysis.rebuttal_e4_sweep bounds
  python3 -m analysis.rebuttal_e4_sweep screen 2048 32768 32768          # must reproduce
  python3 -m analysis.rebuttal_e4_sweep sweep                             # all predeclared settings
"""
import asyncio
from bisect import bisect_left
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import heapq
import json
from pathlib import Path
import sys

import numpy as np

WORK = Path("../kv-rebuttal-work/e4")
PUB = Path("results/rebuttal/e4")
TAIL = 32
SPANS = (512, 1024, 2048, 4096)
# (span, prefix tokens, interior tokens, fixed slots or None): span sweep at constant budgets, a
# fixed 16-slot supplement, then the 2,048 capacity sweep and the one-pool-at-a-time controls.
SETTINGS = ([(s, 32768, 32768, None) for s in SPANS]
            + [(s, 32768, None, 16) for s in SPANS if s != 2048]
            + [(2048, 192000, 192000, None), (2048, 192000, 32768, None), (2048, 32768, 192000, None)])


# ------------------------------------------------------------------------------------------ bounds
def bounds_file(job):
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer
    import analysis.kv_openhands_fresh_cpu as cpu
    from analysis.kv_openhands_inputs import TOKENIZER
    from analysis.kv_scale_frame import WORK as FRAME
    from analysis.kv_scale_render import normalize

    path, base = job
    tok = AutoTokenizer.from_pretrained(FRAME.parent / "tokenizer", local_files_only=True)
    enc = Tokenizer.from_file(str(TOKENIZER))
    out_dir = WORK / "bounds"
    table = pq.ParquetFile(path)
    done = 0
    for g in range(table.metadata.num_row_groups):
        size = table.metadata.row_group(g).num_rows
        todo = [i for i in range(base, base + size) if not (out_dir / f"{i}.json").exists()]
        if todo:
            chunk = table.read_row_group(g, columns=["instance_id", "tools", "messages"])
            for ix in todo:
                row = chunk.slice(ix - base, 1).to_pylist()[0]
                msgs, schemas = normalize(row)
                steps = [j for j, m in enumerate(msgs) if m["role"] == "assistant"]
                with np.load(cpu.VIEWS / f"{ix}.npz", allow_pickle=False) as z:
                    meta = json.loads(str(z["meta"]))
                    ids_by_turn = {t: z[t] for t, m in meta.items() if not m["oversize"]}
                res = {}
                for t, ids_old in ids_by_turn.items():
                    past = msgs[: steps[int(t)]]
                    if not past or past[-1]["role"] != "tool":
                        continue
                    text = tok.apply_chat_template(past, tools=schemas, tokenize=False,
                                                   add_generation_prompt=True, enable_thinking=False)
                    encoded = enc.encode(text, add_special_tokens=False)
                    assert encoded.ids == ids_old.tolist(), (ix, t)
                    content = past[-1]["content"]
                    marker = "\n<tool_response>\n"
                    lo = text.rfind(marker + content + "\n</tool_response>")
                    if lo < 0:
                        continue
                    lo += len(marker)
                    offs = encoded.offsets
                    cstart = bisect_left([o[0] for o in offs], lo)
                    hi = lo + len(content)
                    room = bisect_left([o[1] for o in offs], hi + 1, lo=cstart) - cstart
                    while room > 0 and offs[cstart + room - 1][1] > hi:
                        room -= 1
                    old = meta[t].get("start")
                    # The archived 2,080-token start must be the same position.
                    assert (old is not None) == (room >= 2080), (ix, t, old, room)
                    assert old is None or old == cstart, (ix, t)
                    res[t] = [cstart, room]
                tmp = out_dir / f"{ix}.tmp"
                tmp.write_text(json.dumps(res))
                tmp.replace(out_dir / f"{ix}.json")
                done += 1
        base += size
    return str(path), done


def bounds():
    import pyarrow.parquet as pq
    from analysis.kv_openhands_inputs import HASHES, WORK as INPUT
    from analysis.kv_cache_residency import digest

    (WORK / "bounds").mkdir(parents=True, exist_ok=True)
    paths = sorted(INPUT.glob("*.parquet"))
    assert tuple(map(digest, paths)) == HASHES
    jobs, base = [], 0
    for p in paths:
        jobs.append((p, base))
        base += pq.ParquetFile(p).metadata.num_rows
    assert base == 6055
    with ProcessPoolExecutor(max_workers=3) as pool:
        for name, n in pool.map(bounds_file, jobs):
            print(name, n, flush=True)
    assert len(list((WORK / "bounds").glob("*.json"))) == 6055


# ------------------------------------------------------------------------------------------ replay
def score_snapshot_s(e, obs, old, models, margin, thresh, S):
    """analysis.kv_scale_lock.score_snapshot with the donor length passed through (2048 -> S)."""
    from analysis.kv_four_arm_pilot import ordinary_features
    from analysis.kv_local_mode_transfer import predict
    from analysis.kv_openhands_history_ablation import inputs
    from analysis.kv_shared_paper_hardware import actions
    from analysis.kv_shared_paper_confirm import ranking
    from analysis.kv_trust_inputs import similarity

    target = dict(tokens=e["tokens"], start=e["start"])
    n = len(e["tokens"])
    native = e["native"]
    estimates, costs, similarities = [], [], []
    for w in e["workers"]:
        costs.append(float(np.dot(old["ordinary_beta"], ordinary_features(n, w["prefix"]))))
        o, p = w["origin"], w["prior"]
        if o is None:
            estimates.append(None)
            similarities.append(0.0)
            continue
        hist = obs.get(w["history_key"])
        qualified = hist is not None and hist["passed"]
        last = p if p is not None else dict(**o, prefix=0)
        failed = hist["failed"] / S if qualified else 0.0
        vec = inputs(S, o, last, target, failed)["previous"]
        x = np.r_[vec, w["prefix"], n - w["prefix"], last["prefix"], len(last["tokens"]) - last["prefix"]]
        text = predict(models["text"], x)
        feedback = predict(models["feedback"], np.r_[x, failed]) if qualified else text
        assert np.isfinite([text, feedback]).all()
        estimates.append(dict(metadata=text, history=feedback, gate=text, carry=text,
                              past=1 - failed if qualified else 0.0,
                              similarity=similarity(last, target) if qualified else -1.0,
                              measured_prior=qualified))
        similarities.append(similarity(o, target))
    gap = costs[1] - costs[0]
    picks = actions(gap, native, estimates, margin)
    select = ranking(picks, estimates, similarities, gap, thresh)
    selected = estimates[native]
    choices = dict(A_star=2 * native + int(selected is not None),
                   A_plus=2 * native + int(selected is not None and selected["metadata"] > 0),
                   B=select["context_only"], C=select["selective_history"])
    return dict(id=e["id"], native=native, actions=choices, estimates=estimates,
                ordinary_difference_ms=gap, prefixes=[w["prefix"] for w in e["workers"]])


def snapshot_workers_s(bank, span, pre, lo, ids, past, ix, now, S):
    from analysis.kv_overnight_screen import fingerprint
    from analysis.kv_recurrence_inputs import token_hash

    workers = []
    for j in (0, 1):
        held = bank.workers[j].get(span[0]) if span else None
        worker = dict(prefix=pre[j], origin=None, prior=None, history_key=None)
        if held and held[0] != span[1] and pre[j] <= lo:
            orig = past[held[2]]
            assert orig["done"] <= now and orig["worker"] == j
            orig_tokens = orig["tokens"][: orig["start"] + S]
            assert orig_tokens[orig["start"]:] == ids[lo: lo + S].tolist()
            worker["origin"] = dict(tokens=orig_tokens, start=orig["start"])
            if held[3] is not None and len({span[1], held[0], held[1]}) == 3:
                p = past[held[3]]
                assert p["tokens"][p["start"]: p["start"] + S] == orig_tokens[orig["start"]:]
                worker["prior"] = dict(tokens=p["tokens"], start=p["start"], prefix=p["prefix"])
                worker["history_key"] = fingerprint(token_hash(orig_tokens), orig["start"],
                                                    token_hash(p["tokens"]), p["start"], p["prefix"])
        workers.append(worker)
    return workers


async def replay_s(job):
    import analysis.kv_openhands_fresh_cpu as cpu
    from analysis.kv_cache_residency import Event, PrefixCache, digest, read
    from analysis.kv_four_arm_dynamo import choose
    from analysis.kv_local_mode_transfer import LOCK
    from analysis.kv_openhands_replay import Sidecar, blocks, key
    from analysis.kv_scale_frame import PILOT
    from analysis.kv_scale_snapshots import render_group
    from analysis.kv_trust_inputs import GATE
    from analysis.kv_recurrence_inputs import token_hash

    group_number, events, saved_draws, setting, exclude = job[:5]
    want = job[5] if len(job) > 5 else set()
    captured = {}
    S, P, I, slots = setting
    sources = render_group(events, cpu.VIEWS)
    bounds = {}
    for rec in {e["record"] for e in events}:
        bounds[rec] = json.loads((WORK / "bounds" / f"{rec}.json").read_text())
    labels = {r["id"]: r for r in read(cpu.OLD / "prior-raw.json")["cards"][0]["rows"]}
    params = read(PILOT / "decisions.json")
    assert params["fits"] == digest(LOCK)
    models = read(LOCK)["models"]
    margin = params["margin_ms"]
    thresh = read(GATE)["threshold"]
    totals = defaultdict(Counter)
    rows = []
    caches = [PrefixCache(P), PrefixCache(P)]
    bank = Sidecar(S)
    bank.slots = slots if slots is not None else I // S
    past, idx, ends = {}, {}, []
    for ix, e in enumerate(events):
        w, now = e["w"], e["t"]
        while ends and ends[0][0] <= now:
            _, _, dw, ev, ob = heapq.heappop(ends)
            caches[dw].dense_completion(ev)
            bank.finish(ob, dw)
        rec, turn, issue = e["record"], e["turn"], e["issue"]
        counted = issue not in exclude
        ct = totals[issue]
        ct["arrivals"] += 1
        m, ids = sources[rec][turn]
        if m["oversize"]:
            continue
        ct["admitted"] += 1
        blob = ids.tobytes()
        ev = Event(issue, "native", len(ids), blocks(blob, idx), (rec, turn), None, 0, True)
        pre = [16 * c.match(ev) for c in caches]
        b = bounds[rec].get(str(turn))
        lo = b[0] if b and b[1] >= S + TAIL else None
        span = None if lo is None else ((issue, key(blob[4 * lo: 4 * (lo + S)])), key(blob[: 4 * lo]), lo)
        if span:
            ct["span"] += 1
        workers = snapshot_workers_s(bank, span, pre, lo, ids, past, ix, now, S)
        donor = [v["origin"] is not None for v in workers]
        if any(donor) and counted:
            t = ids.tolist()
            possible = [j for j in (0, 1) if pre[j] == max(pre)]
            if (rec, turn) in saved_draws and saved_draws[rec, turn] in possible:
                native = saved_draws[rec, turn]
            else:
                upstream = await choose(t, pre)
                assert upstream["observed"] == pre
                native = upstream["worker"]
            opts = []
            for j in possible:
                target = dict(tokens=t, start=lo, workers=workers, native=j, id=issue)
                d = score_snapshot_s(target, labels, params, models, margin, thresh, S)
                a = d["actions"]
                unknown = cpu.history_unresolved(d, workers, labels, margin)
                other = 1 - j if not donor[j] and donor[1 - j] else j
                opts.append(dict(native=j, A_plus=a["A_plus"], B=a["B"], C=None if unknown else a["C"],
                                 A_star=a["A_star"], fallback=2 * other + int(donor[other])))
            rows.append(dict(issue=issue, record=rec, turn=turn, tool=e["tool"], tokens=len(ids),
                             target=token_hash(t), prefixes=pre, native=native, donors=donor,
                             previous=[x["history_key"] for x in workers], options=opts, start=lo,
                             origins=[None if x["origin"] is None else
                                      [token_hash(x["origin"]["tokens"]), x["origin"]["start"]] for x in workers]))
            if (rec, turn) in want:
                captured[f"{rec}/{turn}"] = dict(
                    tokens=t, start=lo, native=native, issue=issue,
                    workers=[dict(prefix=x["prefix"], origin=x["origin"]) for x in workers])
        if span:
            past[ix] = dict(tokens=ids.tolist(), start=lo, prefix=pre[w], worker=w, done=e["done"])
        ob = bank.inspect(span, pre, w, ix, rec)
        heapq.heappush(ends, (e["done"], ix, w, ev, ob))
    return dict(group=group_number, totals=dict(totals), rows=rows, slots=bank.slots, captured=captured)


def run_group(job):
    return asyncio.run(replay_s(job))


def arms(r, S):
    import analysis.kv_openhands_fresh_cpu as cpu
    o = cpu.chosen(r)
    n, F, pre = r["native"], o["fallback"], r["prefixes"]
    G = 2 * n if F // 2 != n and pre[n] - pre[F // 2] >= S else F
    return dict(D0=2 * n, A_star=o["A_star"], Local=o["A_plus"], Joint=o["B"], C=o["C"], F=F, Guard=G)


def name(setting):
    S, P, I, slots = setting
    return f"S{S}-P{P}-" + (f"slots{slots}" if slots is not None else f"I{I}")


def screen(setting):
    import analysis.kv_openhands_fresh_cpu as cpu
    from analysis.kv_cache_residency import read
    from analysis.kv_overnight_screen import atomic_json, private_rows

    exclude = set(read(cpu.PUB / "coverage.json")["excluded_issues"])
    groups = private_rows(cpu.WORK / "clock.json.gz")
    archived = private_rows(cpu.PUB / "donor-decisions.json.gz")
    prior = {(r["record"], r["turn"]): r["native"] for r in archived}
    jobs = [(i, g, {(e["record"], e["turn"]): prior[e["record"], e["turn"]] for e in g
                    if (e["record"], e["turn"]) in prior}, setting, exclude) for i, g in enumerate(groups)]
    totals, rows, slots = {}, [], set()
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i, res in enumerate(pool.map(run_group, jobs, chunksize=2)):
            assert res["group"] == i
            totals.update(res["totals"])
            rows.extend(res["rows"])
            slots.add(res["slots"])
    admitted = sum(v.get("admitted", 0) for k, v in totals.items() if k not in exclude)
    assert admitted == 41148, admitted
    S = setting[0]
    if setting == (2048, 32768, 32768, None):
        ref = [r for r in archived if r["issue"] not in exclude]
        assert len(rows) == len(ref) == 310, (len(rows), len(ref))
        for a, b in zip(rows, ref):
            assert {k: a[k] for k in b} == b, (a["record"], a["turn"])
    c, iss = Counter(), defaultdict(set)
    for r in rows:
        a = arms(r, S)
        r["arms"] = a
        for k, x, y in (("Joint!=Local", "Joint", "Local"), ("Joint!=Guard", "Joint", "Guard"),
                        ("Guard!=Local", "Guard", "Local"), ("Joint!=F", "Joint", "F")):
            if a[x] != a[y]:
                c[k] += 1
                iss[k].add(r["issue"])
        c["ties"] += len(r["options"]) > 1
    eligible = sum(v.get("span", 0) for k, v in totals.items() if k not in exclude)
    out = dict(setting=dict(span=S, prefix_tokens=setting[1], interior_tokens=setting[2],
                            slots=sorted(slots)[0], interior_bytes_note="slots x span x KV bytes/token"),
               admitted=admitted, span_candidates=eligible, donor_eligible=len(rows), **c,
               issues={k: len(v) for k, v in iss.items()},
               per_1000_admitted={k: round(1000 * v / admitted, 3) for k, v in c.items()})
    PUB.mkdir(parents=True, exist_ok=True)
    atomic_json(WORK / f"rows-{name(setting)}.json.gz", rows)
    atomic_json(PUB / f"screen-{name(setting)}.json", out)
    print(json.dumps(out), flush=True)
    return out


def sweep():
    for s in SETTINGS:
        screen(s)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "bounds":
        bounds()
    elif cmd == "sweep":
        sweep()
    else:
        a = sys.argv[2:]
        screen((int(a[0]), int(a[1]), int(a[2]) if a[2] != "-" else None, int(a[3]) if len(a) > 3 else None))
