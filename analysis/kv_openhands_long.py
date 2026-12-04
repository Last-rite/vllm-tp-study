"""Work item 2 of docs/KV_CROSS_DOMAIN_BENCHMARK.md: long OpenHands coding loops, CPU stages.

The 12,288-token replication reuses the frozen fresh-cohort decisions
(results/kv/openhands_fresh_cpu/donor-decisions.json.gz, rebuilt byte for byte by
analysis/kv_openhands_packet_rebuild.py). The 24,576-token extension changes one thing: the
admission limit of the renderer. The arrival clock, cache budgets (32,768 exact-prefix tokens,
16 x 2,048 interior entries per worker), donor index, Dynamo 1.6.0 native placement, frozen
A*/A+/B/C scorers and history labels are the 12,288 ones. Protocol:
docs/KV_OPENHANDS_LONG_PROTOCOL.md.

  python3 -m analysis.kv_openhands_long render     # all 6,055 trajectories at 24,576 (hours)
  python3 -m analysis.kv_openhands_long check      # 24,576 views equal the 12,288 views where both admit
  python3 -m analysis.kv_openhands_long screen     # donor replay at 24,576 (hours)
"""
from bisect import bisect_left
from concurrent.futures import ProcessPoolExecutor
import asyncio
import json
from pathlib import Path
import sys

import numpy as np

from analysis.kv_cache_residency import digest
from analysis.kv_overnight_screen import atomic_json, private_rows

LIMIT = 24576
WORK = Path("../kv-four-arm-work/openhands-long")
VIEWS = WORK / "views"
PUB = Path("results/kv/openhands_long")
WINDOW = 2080


def render_file(job):
    """analysis.kv_scale_render.one_file with the admission limit as the only change."""
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer
    from analysis.kv_scale_render import normalize
    from analysis.kv_scale_frame import WORK as SCALE
    from analysis.kv_openhands_inputs import TOKENIZER

    path, base = job
    tok = AutoTokenizer.from_pretrained(SCALE.parent / "tokenizer", local_files_only=True)
    enc = Tokenizer.from_file(str(TOKENIZER))
    table = pq.ParquetFile(path)
    for g in range(table.metadata.num_row_groups):
        size = table.metadata.row_group(g).num_rows
        todo = [i for i in range(base, base + size) if not (VIEWS / f"{i}.npz").exists()]
        if todo:
            chunk = table.read_row_group(g, columns=["instance_id", "tools", "messages"])
            for ix in todo:
                row = chunk.slice(ix - base, 1).to_pylist()[0]
                msgs, schemas = normalize(row)
                steps = [j for j, m in enumerate(msgs) if m["role"] == "assistant"]
                arrays, meta, certificate = {}, {}, None
                for turn, stop in enumerate(steps):
                    past = msgs[:stop]
                    text = tok.apply_chat_template(past, tools=schemas, tokenize=False,
                                                   add_generation_prompt=True, enable_thinking=False)
                    item = dict(issue=row["instance_id"], oversize=True)
                    meta[str(turn)] = item
                    if certificate and text.startswith(certificate):
                        continue
                    encoded = enc.encode(text, add_special_tokens=False)
                    ids = encoded.ids
                    if len(ids) > LIMIT:
                        end = text.find("<|im_end|>", encoded.offsets[LIMIT][1])
                        if end >= 0:
                            certificate = text[: end + len("<|im_end|>")]
                        continue
                    pos = None
                    if past and past[-1]["role"] == "tool":
                        content = past[-1]["content"]
                        marker = "\n<tool_response>\n"
                        lo = text.rfind(marker + content + "\n</tool_response>")
                        if lo >= 0:
                            lo += len(marker)
                            offsets = encoded.offsets
                            start = bisect_left([o[0] for o in offsets], lo)
                            if start + WINDOW <= len(ids) and offsets[start + WINDOW - 1][1] <= lo + len(content):
                                pos = start
                    item.update(oversize=False, start=pos)
                    arrays[str(turn)] = np.asarray(ids, dtype="<u4")
                dest = VIEWS / f"{ix}.npz"
                tmp = dest.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.savez_compressed(f, meta=np.asarray(json.dumps(meta)), **arrays)
                tmp.replace(dest)
        base += size
    return str(path)


def render():
    import pyarrow.parquet as pq
    from analysis.kv_openhands_inputs import HASHES, WORK as INPUT

    VIEWS.mkdir(parents=True, exist_ok=True)
    paths = sorted(INPUT.glob("*.parquet"))
    assert tuple(map(digest, paths)) == HASHES
    jobs, base = [], 0
    for p in paths:
        jobs.append((p, base))
        base += pq.ParquetFile(p).metadata.num_rows
    assert base == 6055
    with ProcessPoolExecutor(max_workers=3) as pool:
        for name in pool.map(render_file, jobs):
            print(name, flush=True)
    assert len(list(VIEWS.glob("*.npz"))) == 6055


def check():
    """Where the 12,288 renderer admits a turn, the 24,576 one must produce identical tokens and start."""
    from analysis.kv_openhands_fresh_cpu import VIEWS as SHORT

    same = new = 0
    for i in range(6055):
        with np.load(SHORT / f"{i}.npz") as a, np.load(VIEWS / f"{i}.npz") as b:
            ma, mb = json.loads(str(a["meta"])), json.loads(str(b["meta"]))
            assert ma.keys() == mb.keys(), i
            for t, m in ma.items():
                if not m["oversize"]:
                    assert not mb[t]["oversize"] and mb[t]["start"] == m["start"], (i, t)
                    assert np.array_equal(a[t], b[t]), (i, t)
                    same += 1
                elif not mb[t]["oversize"]:
                    assert len(b[t]) > 12288, (i, t)
                    new += 1
    print(f"identical admitted turns {same}; newly admitted at 24,576: {new}")
    return same, new


def replay_group(job):
    """kv_openhands_fresh_cpu.replay on the 24,576 views. The 36 original focal controls were
    recorded at 12,288 (their cache states differ here), so they are not asserted; every native
    worker comes from the Dynamo 1.6.0 selector because no 24,576 draw was ever sealed."""
    import analysis.kv_openhands_fresh_cpu as cpu

    cpu.VIEWS = VIEWS
    real = cpu.read

    def read(path):
        data = real(path)
        if Path(path) == cpu.OLD / "snapshots.json":
            data = dict(data, rows=[])
        return data

    cpu.read = read
    return asyncio.run(cpu.replay(job))


def screen():
    import analysis.kv_openhands_fresh_cpu as cpu

    assert len(list(VIEWS.glob("*.npz"))) == 6055
    groups = private_rows(cpu.WORK / "clock.json.gz")
    totals, rows = {}, []
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [(i, g, {}) for i, g in enumerate(groups)]
        for i, result in enumerate(pool.map(replay_group, jobs, chunksize=2)):
            assert result["group"] == i and totals.keys().isdisjoint(result["totals"])
            totals.update(result["totals"])
            rows.extend(result["rows"])
            if (i + 1) % 50 == 0:
                print("completed groups", i + 1, flush=True)
    assert sum(v["arrivals"] for v in totals.values()) == 114461 and len(totals) == 2438
    PUB.mkdir(parents=True, exist_ok=True)
    atomic_json(PUB / "issue-denominators-24576.json", totals)
    atomic_json(PUB / "donor-decisions-24576.json.gz", rows)
    print("screened", len(rows), "donor-eligible arrivals at 24,576")


SALT = "cross-domain-v1/openhands-long"
CHANGED_CAP, DISAGREE_CAP, AGREE = 80, 20, 12
BUDGET_CARD_S = 6 * 220          # six 6-minute jobs, both cards run every case


def fresh_ms(n):                 # calibration job 516876: full fresh prefill, about linear
    return 0.052 * n


def verified_ms(n):              # calibration: verified prefill grows about quadratically
    return 5.2e-6 * n * n


def case_cost(n, acts):
    """Card seconds of kv_scale_receiver.focal (service): qualify and setup, then five rounds."""
    verify = sum(a % 2 for a in acts)
    ordinary = len(acts) - verify
    return (4 * fresh_ms(n) + verify * fresh_ms(n) + 5 * (ordinary * 0.5 * fresh_ms(n) + verify * verified_ms(n))) / 1000


def quality_cost(n, acts):
    """kv_scale_receiver quality mode: each action prefilled and decoded up to 256 tokens on one card."""
    return len(acts) * (fresh_ms(n) / 1000 + 256 * 0.025) / 2


def arms(r):
    import analysis.kv_openhands_fresh_cpu as cpu

    o = cpu.chosen(r)
    n, F, pre = r["native"], o["fallback"], r["prefixes"]
    G = 2 * n if F // 2 != n and pre[n] - pre[F // 2] >= 2048 else F
    return dict(D0=2 * n, A_star=o["A_star"], A_plus=o["A_plus"], B=o["B"], C=o["C"], F=F, G=G)


def population():
    from hashlib import sha256
    import analysis.kv_openhands_fresh_cpu as cpu
    from analysis.kv_cache_residency import read

    seen, _ = cpu.exclusion_sets()
    issues = read(cpu.FULL)["issues"]
    dev = set(sorted(issues, key=lambda i: sha256(f"cross-domain-v1/openhands/{i}".encode()).digest())
              [: len(issues) // 5])
    timed = {r["id"] for r in read(Path("results/kv/openhands_final/panel.json"))["rows"]}
    out = {}
    for limit, path in ((12288, cpu.PUB / "donor-decisions.json.gz"), (LIMIT, PUB / "donor-decisions-24576.json.gz")):
        rows = private_rows(path)
        out[limit] = (rows, [r for r in rows if r["issue"] not in dev | seen
                             and f"{r['record']}/{r['turn']}" not in timed])
    return out, dev, seen, timed


def select(pool, shrink=1.0):
    """Protocol classes and quotas (KV_OPENHANDS_LONG_PROTOCOL.md), lowest salted hash first with
    at most one arrival per issue before any second; every quota multiplied by `shrink`."""
    from collections import defaultdict
    import analysis.kv_openhands_fresh_cpu as cpu
    from analysis.kv_overnight_screen import fingerprint

    def order(rs):
        rs = sorted(rs, key=lambda r: fingerprint(SALT, r["record"], r["turn"]))
        first, rest, seen = [], [], set()
        for r in rs:
            (rest if r["issue"] in seen else first).append(r)
            seen.add(r["issue"])
        return first + rest

    classes = defaultdict(list)
    for r in pool:
        a = arms(r)
        row = "common" if r["tokens"] <= 12288 else "new"
        if a["A_plus"] != a["B"]:
            classes["changed", row, cpu.mode_key(a["A_plus"], a["B"])].append(r)
        if a["B"] != a["F"]:
            classes["B!=F", row].append(r)
        if a["B"] != a["G"]:
            classes["B!=G", row].append(r)
        if len({a[k] for k in ("A_star", "A_plus", "B", "F", "G")}) == 1:
            classes["agree", row].append(r)
    changed = {k: v for k, v in classes.items() if k[0] == "changed"}
    total = sum(map(len, changed.values()))
    quota = {}
    for k, v in changed.items():
        quota[k] = len(v) if total <= CHANGED_CAP else max(1, round(CHANGED_CAP * len(v) / total))
    for name, cap in (("B!=F", DISAGREE_CAP), ("B!=G", DISAGREE_CAP), ("agree", AGREE)):
        ks = [k for k in classes if k[0] == name]
        n = sum(len(classes[k]) for k in ks)
        for k in ks:
            quota[k] = len(classes[k]) if n <= cap else max(1, round(cap * len(classes[k]) / n))
    picked, members = {}, []
    for k in sorted(classes):
        take = min(len(classes[k]), max(1, int(quota[k] * shrink)))
        chosen = order(classes[k])[:take]
        members.append(dict(cls="/".join(k), size=len(classes[k]), taken=take, probability=take / len(classes[k])))
        for r in chosen:
            picked.setdefault((r["record"], r["turn"]), (r, []))[1].append("/".join(k))
    return picked, members


def panel():
    import analysis.kv_openhands_fresh_cpu as cpu
    from analysis.kv_long_agent_external import keep
    from analysis.kv_selective_work import TAU
    from analysis.kv_recurrence_inputs import token_hash

    pops, dev, seen, timed = population()
    # Uniform shrink, decided from lengths and action counts only.
    shrink = 1.0
    while True:
        sel = {lim: select(pool, shrink) for lim, (_, pool) in pops.items()}
        cost = 0.0
        for picked, _ in sel.values():
            for r, cls in picked.values():
                acts = set(v for v in arms(r).values() if v is not None)
                cost += case_cost(r["tokens"], acts)
                if any(c.startswith("changed") for c in cls):
                    cost += quality_cost(r["tokens"], acts)
        if cost <= BUDGET_CARD_S or shrink < 0.05:
            break
        shrink *= 0.95
    rows, packets = [], {}
    for lim, (picked, members) in sel.items():
        rows_all, _ = pops[lim]
        draws = {(r["record"], r["turn"]): r["native"] for r in rows_all}
        want = set(picked)
        cases = {}

        def capture(row, tokens, start, workers):
            k = (row["record"], row["turn"])
            if k in want:
                assert picked[k][0] == row, k
                a = {n: v for n, v in arms(row).items() if v is not None}
                cases[k] = dict(id=f"{k[0]}/{k[1]}", native=row["native"], actions=a, tokens=tokens, start=start,
                                length=2048, primary=any(c.startswith("changed") for c in picked[k][1]),
                                workers=[dict(prefix=w["prefix"], origin=w["origin"]) for w in workers])

        groups = private_rows(cpu.WORK / "clock.json.gz")
        cpu.VIEWS = VIEWS if lim == LIMIT else Path("../kv-four-arm-work/openhands-fresh-cpu/views")
        # Every native comes from the sealed draws; the 36 original controls (exact float equality,
        # checked separately by kv_openhands_packet_rebuild) are not re-asserted here.
        real = cpu.read
        cpu.read = lambda p: dict(real(p), rows=[]) if Path(p) == cpu.OLD / "snapshots.json" else real(p)
        for j, events in enumerate(groups):
            if any((e["record"], e["turn"]) in want for e in events):
                asyncio.run(cpu.replay((j, events, draws), capture))
        cpu.read = real
        assert set(cases) == want, (lim, len(cases), len(want))
        packets[lim] = [cases[k] for k in sorted(want, key=lambda k: picked[k][0]["tokens"])]
        for k in sorted(want):
            r, cls = picked[k]
            c = cases[k]
            rows.append(dict(limit=lim, id=c["id"], issue=r["issue"], tool=r["tool"], tokens=r["tokens"],
                             row="common" if r["tokens"] <= 12288 else "new", classes=cls, native=r["native"],
                             actions=c["actions"], prefixes=r["prefixes"], target=token_hash(c["tokens"]),
                             cost_card_s=round(case_cost(r["tokens"], set(c["actions"].values())), 2)))
        rows.append(dict(limit=lim, strata=members))
    seal = PUB / "panel.json"
    keep(seal, dict(protocol=digest(Path("docs/KV_OPENHANDS_LONG_PROTOCOL.md")), shrink=round(shrink, 4),
                    predicted_card_s=round(cost, 1), budget_card_s=BUDGET_CARD_S,
                    development_issues=len(dev), excluded_issues=len(seen), previously_timed=len(timed),
                    rows=rows))
    # Jobs: cases in increasing length, cut when a job's predicted card time reaches 220 s.
    jobs, cur, used = [], [], 0.0
    for lim in sorted(packets):
        for c in packets[lim]:
            t = case_cost(len(c["tokens"]), set(c["actions"].values()))
            if cur and (used + t > 220 or cur[0][0] != lim):
                jobs.append(cur)
                cur, used = [], 0.0
            cur.append((lim, c))
            used += t
    jobs.append(cur)
    plan = []
    for k, job in enumerate(jobs):
        f = WORK / "jobs" / f"service-{k}.json.gz"
        atomic_json(f, dict(cases=[c for _, c in job], design=digest(seal), tau=TAU))
        plan.append(dict(job=k, limit=job[0][0], cases=len(job), max_tokens=max(len(c["tokens"]) for _, c in job),
                         predicted_card_s=round(sum(case_cost(len(c["tokens"]), set(c["actions"].values()))
                                                    for _, c in job), 1), packet=digest(f)))
    quality = [c for lim in sorted(packets) for c in packets[lim] if c["primary"]]
    qjobs, cur, used = [], [], 0.0
    for c in quality:
        t = quality_cost(len(c["tokens"]), set(c["actions"].values()))
        if cur and used + t > 220:
            qjobs.append(cur)
            cur, used = [], 0.0
        cur.append(c)
        used += t
    if cur:
        qjobs.append(cur)
    for k, job in enumerate(qjobs):
        f = WORK / "jobs" / f"quality-{k}.json.gz"
        atomic_json(f, dict(cases=job, design=digest(seal), tau=TAU))
        plan.append(dict(job=f"quality-{k}", cases=len(job), packet=digest(f),
                         predicted_card_s=round(sum(quality_cost(len(c["tokens"]), set(c["actions"].values()))
                                                    for c in job), 1)))
    keep(PUB / "jobs.json", dict(panel=digest(seal), jobs=plan))
    print(json.dumps(dict(shrink=shrink, predicted_card_s=cost, jobs=plan), indent=1))



def report():
    """Design-weighted prefill saved per admitted evaluation request, by limit and row, with an
    issue-cluster bootstrap; tool-action agreement from the quality jobs."""
    import random
    import statistics as st
    from collections import defaultdict
    import analysis.kv_openhands_fresh_cpu as cpu
    from analysis.kv_cache_residency import read

    panel = read(PUB / "panel.json")
    cases = {(r["limit"], r["id"]): r for r in panel["rows"] if "id" in r}
    strata = {r["limit"]: {s["cls"]: s for s in r["strata"]} for r in panel["rows"] if "strata" in r}
    raw = PUB / "raw"
    ms = defaultdict(lambda: defaultdict(list))
    controls, accepted = [], []
    for k in range(5):
        lim = read(PUB / "jobs.json")["jobs"][k]["limit"]
        for c in (0, 1):
            for r in read(raw / f"service-{k}-card-{c}.json")["rows"]:
                for a, v in r["ms"].items():
                    ms[lim, r["id"]][int(a)] += v
                if c == 0:
                    controls += [x["passed"] for x in r["controls"].values()]
                    accepted += list(r["accepted"].values())
    assert set(ms) == set(cases)
    pops, dev, seen, timed = population()

    def admitted(lim, row):
        d12 = read(cpu.PUB / "issue-denominators.json")
        d24 = read(PUB / "issue-denominators-24576.json")
        ev = [i for i in d24 if i not in dev | seen]
        a12 = sum(d12[i].get("admitted", 0) for i in ev)
        a24 = sum(d24[i].get("admitted", 0) for i in ev)
        return {(12288, "common"): a12, (LIMIT, "common"): a12, (LIMIT, "new"): a24 - a12}[lim, row]

    def t(key, arm):
        return st.mean(ms[key][cases[key]["actions"][arm]])

    out = {}
    pairs = (("A_plus", "B", "changed"), ("G", "B", "B!=G"), ("F", "B", "B!=F"))
    for lim in (12288, LIMIT):
        for row in ("common", "new"):
            if lim == 12288 and row == "new":
                continue
            res = dict(admitted=admitted(lim, row))
            for a, b, prefix in pairs:
                # Strata of the class that defines the disagreement; all other arrivals differ by 0.
                cls = {c: s for c, s in strata[lim].items() if c.startswith(prefix) and f"/{row}" in c}
                units = []          # (issue, weighted saved ms)
                for c, s in cls.items():
                    keys = [k for k in cases if k[0] == lim and c in cases[k]["classes"]]
                    for k in keys:
                        units.append((cases[k]["issue"], (t(k, a) - t(k, b)) / s["probability"]))
                n = res["admitted"]
                total = sum(u for _, u in units)
                by = defaultdict(float)
                for i, u in units:
                    by[i] += u
                issues = list(by)
                rng = random.Random(f"{lim}/{row}/{a}/{b}")
                boot = sorted(sum(by[rng.choice(issues)] for _ in issues) / n for _ in range(2000)) if issues else [0.0]
                res[f"{a}->{b}"] = dict(arrivals_differing=sum(s["size"] for s in cls.values()),
                                        timed=len(units), issues=len(issues),
                                        saved_ms_per_admitted=total / n,
                                        ci95=[boot[50], boot[1949]] if issues else [0.0, 0.0],
                                        mean_saved_ms_per_timed=st.mean([(t(k, a) - t(k, b)) for k in cases
                                                                          if k[0] == lim and any(c in cases[k]["classes"] for c in cls)])
                                        if units else None)
            out[f"{lim}/{row}"] = res
    agree = defaultdict(lambda: [0, 0, 0])
    import gzip
    order12 = {c["id"] for c in json.load(gzip.open(WORK / "jobs" / "service-0.json.gz", "rt"))["cases"]} | \
        {c["id"] for c in json.load(gzip.open(WORK / "jobs" / "service-1.json.gz", "rt"))["cases"]}
    seen_q = set()
    for k in range(3):
        packet = json.load(gzip.open(WORK / "jobs" / f"quality-{k}.json.gz", "rt"))["cases"]
        for c in (0, 1):
            mine = [e for i, e in enumerate(packet) if i % 2 == c]       # kv_scale_receiver card split
            got = read(raw / f"quality-{k}-card-{c}.json")["rows"]
            assert [e["id"] for e in mine] == [r["id"] for r in got]
            for e, r in zip(mine, got):
                # quality packets list 12,288 cases first; an id seen twice is the 24,576 copy
                lim = 12288 if e["id"] in order12 and (12288, e["id"]) not in seen_q else LIMIT
                seen_q.add((lim, e["id"]))
                key = (lim, r["id"])
                assert cases[key]["actions"] == e["actions"], key
                acts = cases[key]["actions"]
                base = r["outputs"][str(acts["D0"])]
                b = r["outputs"][str(acts["B"])]
                row = f"{key[0]}/{'common' if cases[key]['tokens'] <= 12288 else 'new'}"
                agree[row][0] += 1
                agree[row][1] += b["ids"][:1] == base["ids"][:1]
                agree[row][2] += b["action_hash"] == base["action_hash"]
    out["quality_B_vs_D0"] = {k: dict(cases=v[0], first_token_same=v[1], tool_action_same=v[2]) for k, v in agree.items()}
    out["controls_passed"] = [sum(controls), len(controls)]
    out["accepted_rows"] = dict(median=st.median(accepted), min=min(accepted), max=max(accepted))
    su = sum(read(raw / f"{j}-allocation.json")["su"] for j in
             [f"service-{k}" for k in range(5)] + [f"quality-{k}" for k in range(3)])
    out["su"] = round(su, 3)
    atomic_json(PUB / "results.json", out)
    print(json.dumps(out, indent=1))



def scenario_group(job):
    """kv_openhands_fresh_cpu.clock_group keeping only the first `keep` recorded attempts per issue."""
    from analysis.kv_cache_residency import Event
    from analysis.kv_openhands_inputs import WORK as INPUT
    from analysis.kv_openhands_replay import Turn, simulate
    from analysis.kv_sibling_opportunities import least_requests

    group, keep = job
    streams = []
    for issue in group:
        with np.load(INPUT / "issues" / (issue + ".npz"), allow_pickle=False) as archive:
            meta = json.loads(str(archive["meta"]))
        runs = []
        for m in meta[:keep]:
            turns = []
            for j in range(len(m["tools"])):
                ev = Event(issue, "clock", 1, (), (m["record"], j), None, 0, True)
                turns.append(Turn(ev, ev, (), 0, 0))
            runs.append((m["record"], turns))
        streams.append((issue, runs))
    events = []
    tools = {}

    def capture(record, t, pre, w, free, now, arms, ix):
        events.append(dict(record=record, turn=t.e.prompt[1], issue=t.e.task, w=w, t=now,
                           done=max(free[w], now) + 140, tool="scenario"))

    simulate(streams, 2, observe=capture, specs=(), placement=least_requests)
    return events


def scenario_replay(job):
    import analysis.kv_openhands_fresh_cpu as cpu

    limit, inner = job
    cpu.VIEWS = VIEWS if limit == LIMIT else Path("../kv-four-arm-work/openhands-fresh-cpu/views")
    real = cpu.read
    cpu.read = lambda p: dict(real(p), rows=[]) if Path(p) == cpu.OLD / "snapshots.json" else real(p)
    return asyncio.run(cpu.replay(inner))


def scenarios():
    """CPU coverage rows: first recorded attempt per issue, and up to two attempts, at both limits."""
    from collections import Counter
    import analysis.kv_openhands_fresh_cpu as cpu
    from analysis.kv_cache_residency import read

    issues = read(cpu.FULL)["issues"]
    groups = [issues[j: j + 4] for j in range(0, len(issues), 4)]
    out = {}
    for name, keep in (("first_attempt", 1), ("two_attempts", 2)):
        with ProcessPoolExecutor(max_workers=3) as pool:
            clocks = list(pool.map(scenario_group, [(g, keep) for g in groups]))
        for limit in (12288, LIMIT):
            totals, rows = {}, []
            with ProcessPoolExecutor(max_workers=3) as pool:
                for res in pool.map(scenario_replay, [(limit, (i, c, {})) for i, c in enumerate(clocks)]):
                    totals.update(res["totals"])
                    rows.extend(res["rows"])
            c = Counter()
            for r in rows:
                a = arms(r)
                c["A_plus!=B"] += a["A_plus"] != a["B"]
                c["B!=F"] += a["B"] != a["F"]
                c["B!=G"] += a["B"] != a["G"]
                c["C!=B"] += a["C"] is not None and a["C"] != a["B"]
                c["C_unresolved"] += a["C"] is None
            arrivals = sum(v["arrivals"] for v in totals.values())
            admitted = sum(v.get("admitted", 0) for v in totals.values())
            out[f"{name}/{limit}"] = dict(arrivals=arrivals, admitted=admitted, donor_eligible=len(rows),
                                          issues_with_donor=len({r["issue"] for r in rows}), **c,
                                          per_1000_admitted={k: round(1000 * v / admitted, 3) for k, v in c.items()})
            print(name, limit, json.dumps(out[f"{name}/{limit}"]), flush=True)
    atomic_json(PUB / "scenarios.json", out)


if __name__ == "__main__":
    {"render": render, "check": check, "screen": screen, "panel": panel, "report": report,
     "scenarios": scenarios}[sys.argv[1]]()
