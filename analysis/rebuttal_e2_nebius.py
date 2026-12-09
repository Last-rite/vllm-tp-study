"""Rebuttal E2, stage 1: census of the Nebius SWE-agent release (REBUTTAL_EXPERIMENT_PLAN.md, E2).

Source: nebius/SWE-agent-trajectories (12 parquet shards, 80,036 trajectories), SHA-256 of each
shard recorded in results/rebuttal/e2/census.json. An *agent configuration* is the `model_name`
field. An *attempt* is one trajectory; byte-identical trajectories (same roles and texts) within an
(issue, configuration) are duplicate logs and are kept once.

Exclusions, applied by issue (instance_id) before any rendering or GPU label:
  * the 1,499-session truncation study: random.Random(0).sample(range(len(shard 0)), 1500) of shard 0
    (analysis/kv_truncation_replay.py on origin/hengliao/p1-p3-routing-results), all their issues;
  * every issue of the OpenHands release used by the earlier studies (../kv-openhands-work shards);
  * overlap with the mini-SWE-agent SWE-bench Verified issues is reported (not excluded: no policy
    was fitted or tuned on it).
Development split: lowest 20% of SHA-256 rank of `rebuttal-v1/nebius-swe-agent/<issue>`.

  python3 -m analysis.rebuttal_e2_nebius census
  python3 -m analysis.rebuttal_e2_nebius render     # 600 held-out issue x configuration pairs (protocol)
  python3 -m analysis.rebuttal_e2_nebius clock
  python3 -m analysis.rebuttal_e2_nebius screen first_attempt|two_attempts
"""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import sys

import pyarrow.parquet as pq

SRC = Path("../kv-rebuttal-work/nebius")
WORK = Path("../kv-rebuttal-work/e2")
PUB = Path("results/rebuttal/e2")
SALT = "rebuttal-v1/nebius-swe-agent"


def sha(b):
    return hashlib.sha256(b).hexdigest()


def shards():
    files = sorted(SRC.glob("train-*-of-00012.parquet"))
    assert len(files) == 12, files
    return files


def truncation_issues():
    t = pq.read_table(shards()[0], columns=["instance_id"])
    inst = t.column("instance_id").to_pylist()
    ks = random.Random(0).sample(range(len(inst)), min(1500, len(inst)))
    return {inst[k] for k in ks}


def openhands_issues():
    out = set()
    for f in sorted(Path("../kv-openhands-work").glob("train.raw-*.parquet")):
        out |= set(pq.read_table(f, columns=["instance_id"]).column("instance_id").to_pylist())
    return out


def mini_issues():
    from analysis.kv_cross_domain_frame import verified_mini
    return {json.loads(Path(p).read_bytes())["instance_id"] for p in verified_mini(Path("../cross-domain-inputs"))}


def development(issue):
    return sha(f"{SALT}/{issue}".encode())


def census():
    files = shards()
    rows = []          # (shard, index, issue, config, content hash, ai turns, exit, target)
    for s, f in enumerate(files):
        pf = pq.ParquetFile(f)
        base = 0
        for g in range(pf.metadata.num_row_groups):
            t = pf.read_row_group(g, columns=["instance_id", "model_name", "target", "exit_status", "trajectory"])
            inst = t.column("instance_id").to_pylist()
            model = t.column("model_name").to_pylist()
            target = t.column("target").to_pylist()
            exit_ = t.column("exit_status").to_pylist()
            arr = t.column("trajectory").combine_chunks()
            offs = arr.offsets.to_numpy()
            v = arr.flatten()
            roles, texts, sysp = (v.field(k).to_pylist() for k in ("role", "text", "system_prompt"))
            for k in range(len(inst)):
                h = hashlib.sha256()
                ai = 0
                for i in range(offs[k], offs[k + 1]):
                    body = (sysp[i] if roles[i] == "system" else texts[i]) or ""
                    h.update(roles[i].encode() + b"\0" + body.encode() + b"\1")
                    ai += roles[i] == "ai"
                rows.append((s, base + k, inst[k], model[k], h.hexdigest(), ai, exit_[k], bool(target[k])))
            base += len(inst)
        print(f.name, len(rows), flush=True)
    role_set = Counter()
    t = pq.read_table(files[0], columns=["trajectory"]).slice(0, 200)
    for traj in t.column("trajectory").to_pylist():
        role_set.update(m["role"] for m in traj)

    trunc, oh, mini = truncation_issues(), openhands_issues(), mini_issues()
    seen, kept, dups = set(), [], 0
    for r in rows:
        key = (r[2], r[3], r[4])
        if key in seen:
            dups += 1
            continue
        seen.add(key)
        kept.append(r)
    issues = {r[2] for r in kept}
    excluded = {i for i in issues if i in trunc or i in oh}
    ranks = sorted(issues - excluded, key=development)
    dev = set(ranks[: len(ranks) // 5])
    held = set(ranks) - dev

    by = defaultdict(list)   # (issue, config) -> attempts
    for r in kept:
        if r[2] in held:
            by[(r[2], r[3])].append(r)
    attempts = Counter(len(v) for v in by.values())
    multi = {k: v for k, v in by.items() if len(v) >= 2}
    configs = Counter(r[3] for r in kept)
    out = dict(
        source={f.name: sha(f.read_bytes()) for f in files},
        roles_first_200=dict(role_set),
        trajectories=len(rows), duplicate_logs_removed=dups, distinct_trajectories=len(kept),
        issues=len(issues), configurations=dict(configs.most_common()),
        excluded=dict(truncation_study=len(issues & trunc), openhands=len(issues & oh),
                      either=len(excluded)),
        mini_swe_overlap_reported=len(issues & mini),
        development_issues=len(dev), held_out_issues=len(held),
        held_out=dict(
            issue_configs=len(by), attempts_per_issue_config=dict(sorted(attempts.items())),
            issue_configs_with_2plus=len(multi), issues_with_2plus=len({k[0] for k in multi}),
            trajectories_in_2plus=sum(map(len, multi.values())),
            ai_turns_all=sum(r[5] for v in by.values() for r in v),
            ai_turns_in_2plus=sum(r[5] for v in multi.values() for r in v),
            resolved_share=round(sum(r[7] for v in by.values() for r in v) / max(1, sum(map(len, by.values()))), 4)),
    )
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "attempts.json").write_text(json.dumps(
        dict(dev=sorted(dev), held=sorted(held),
             rows=[dict(shard=r[0], index=r[1], issue=r[2], config=r[3], hash=r[4], ai_turns=r[5],
                        exit=r[6], target=r[7]) for r in kept if r[2] in held or r[2] in dev])))
    PUB.mkdir(parents=True, exist_ok=True)
    (PUB / "census.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k != "source"}, indent=1))


PAIRS = 600
LIMIT = 12288
WINDOW, SHORT = 2080, 544
TOKENIZER_DIR = Path("../cross-domain-tokenizer")
ROLE = {"system": "system", "user": "user", "ai": "assistant"}


def selection():
    from analysis.kv_overnight_screen import fingerprint
    att = json.loads((WORK / "attempts.json").read_text())
    held = set(att["held"])
    pairs = defaultdict(list)
    for r in att["rows"]:
        if r["issue"] in held:
            pairs[(r["issue"], r["config"])].append(r)
    keys = sorted(pairs, key=lambda k: fingerprint("rebuttal-v1/e2-census", k[0], k[1]))[:PAIRS]
    out = []
    for k in keys:
        runs = sorted(pairs[k], key=lambda r: (r["shard"], r["index"]))[:2]
        out.append(dict(key=f"{k[0]}@{k[1]}", issue=k[0], config=k[1], attempts=len(pairs[k]),
                        runs=[dict(shard=r["shard"], index=r["index"], hash=r["hash"]) for r in runs]))
    return out


def load_messages(sel):
    """{(shard, index): [(role, content)]} for the selected trajectories, checking the census hash."""
    want = defaultdict(set)
    hashes = {}
    for p in sel:
        for r in p["runs"]:
            want[r["shard"]].add(r["index"])
            hashes[r["shard"], r["index"]] = r["hash"]
    out = {}
    for s, f in enumerate(shards()):
        if s not in want:
            continue
        pf = pq.ParquetFile(f)
        base = 0
        for g in range(pf.metadata.num_row_groups):
            n = pf.metadata.row_group(g).num_rows
            idx = [i for i in want[s] if base <= i < base + n]
            if idx:
                t = pf.read_row_group(g, columns=["trajectory"])
                for i in idx:
                    traj = t.column("trajectory")[i - base].as_py()
                    h = hashlib.sha256()
                    msgs = []
                    for m in traj:
                        body = (m["system_prompt"] if m["role"] == "system" else m["text"]) or ""
                        h.update(m["role"].encode() + b"\0" + body.encode() + b"\1")
                        msgs.append(dict(role=ROLE[m["role"]], content=body))
                    assert h.hexdigest() == hashes[s, i], (s, i)
                    out[s, i] = msgs
            base += n
    return out


def render_one(job):
    import numpy as np
    from bisect import bisect_left
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer

    record, issue, ms = job
    tok = AutoTokenizer.from_pretrained(TOKENIZER_DIR, local_files_only=True)
    enc = Tokenizer.from_file(str(TOKENIZER_DIR / "tokenizer.json"))
    steps = [i for i, m in enumerate(ms) if m["role"] == "assistant"]
    arrays, meta, certificate = {}, {}, None
    for turn, stop in enumerate(steps):
        past = ms[:stop]
        item = dict(issue=issue, oversize=True, start=None, start512=None)
        meta[str(turn)] = item
        text = tok.apply_chat_template(past, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        if certificate and text.startswith(certificate):
            continue
        encoded = enc.encode(text, add_special_tokens=False)
        ids = encoded.ids
        if len(ids) > LIMIT:
            end = text.find("<|im_end|>", encoded.offsets[LIMIT][1])
            if end >= 0:
                certificate = text[: end + len("<|im_end|>")]
            continue
        if turn > 0 and past[-1]["role"] == "user":
            content = past[-1]["content"]
            lo = text.rfind("<|im_start|>user\n" + content + "<|im_end|>")
            assert lo >= 0, (record, turn)
            lo += len("<|im_start|>user\n")
            offs = encoded.offsets
            start = bisect_left([o[0] for o in offs], lo)
            for name, width in (("start", WINDOW), ("start512", SHORT)):
                if start + width <= len(ids) and offs[start + width - 1][1] <= lo + len(content):
                    item[name] = start
        item["oversize"] = False
        item["tokens"] = len(ids)
        arrays[str(turn)] = np.asarray(ids, dtype="<u4")
    d = WORK / "views"
    tmp = d / f"{record}.tmp"
    with tmp.open("wb") as f:
        np.savez_compressed(f, meta=np.asarray(json.dumps(meta)), **arrays)
    tmp.replace(d / f"{record}.npz")
    return record, len(meta)


def render():
    from concurrent.futures import ProcessPoolExecutor
    from analysis.kv_cache_residency import digest
    from analysis.kv_overnight_screen import atomic_json

    sel = selection()
    msgs = load_messages(sel)
    (WORK / "views").mkdir(parents=True, exist_ok=True)
    jobs, record = [], 0
    for p in sel:
        for r in p["runs"]:
            r["record"] = record
            if not (WORK / "views" / f"{record}.npz").exists():
                jobs.append((record, p["key"], msgs[r["shard"], r["index"]]))
            record += 1
    del msgs
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i, _ in enumerate(pool.map(render_one, jobs, chunksize=2)):
            if i % 100 == 0:
                print("rendered", i, "/", len(jobs), flush=True)
    index = []
    import numpy as np
    for p in sel:
        for r in p["runs"]:
            with np.load(WORK / "views" / f"{r['record']}.npz", allow_pickle=False) as z:
                meta = json.loads(str(z["meta"]))
            r["turns"] = len(meta)
            r["tokens"] = [m.get("tokens") for m in meta.values()]
            r["start"] = [m["start"] for m in meta.values()]
            r["start512"] = [m["start512"] for m in meta.values()]
        index.append(p)
    atomic_json(WORK / "index.json", index)
    runs = [r for p in index for r in p["runs"]]
    adm = [(r, t) for r in runs for t, n in enumerate(r["tokens"]) if n is not None]
    summary = dict(pairs=len(index), issues=len({p["issue"] for p in index}), trajectories=len(runs),
                   assistant_turns=sum(r["turns"] for r in runs), admitted_12288=len(adm),
                   candidates_2048=sum(r["start"][t] is not None for r, t in adm),
                   candidates_512_discovery=sum(r["start512"][t] is not None for r, t in adm),
                   index=digest(WORK / "index.json"))
    atomic_json(PUB / "inputs.json", summary)
    print(json.dumps(summary, indent=1))


def clock():
    from analysis.kv_cache_residency import Event
    from analysis.kv_openhands_replay import Turn, simulate
    from analysis.kv_overnight_screen import atomic_json
    from analysis.kv_sibling_opportunities import least_requests

    index = json.loads((WORK / "index.json").read_text())
    out = {}
    for name, keep in (("first_attempt", 1), ("two_attempts", 2)):
        groups = []
        for g in range(0, len(index), 4):
            streams = []
            for p in index[g: g + 4]:
                runs = []
                for r in p["runs"][:keep]:
                    turns = []
                    for j in range(r["turns"]):
                        ev = Event(p["key"], "clock", 1, (), (r["record"], j), None, 0, True)
                        turns.append(Turn(ev, ev, (), 0, 0))
                    runs.append((r["record"], turns))
                streams.append((p["key"], runs))
            events = []

            def capture(record, t, pre, w, free, now, arms, ix, events=events):
                events.append(dict(record=record, turn=t.e.prompt[1], issue=t.e.task, w=w, t=now,
                                   done=max(free[w], now) + 140, tool="shell"))

            simulate(streams, 2, observe=capture, specs=(), placement=least_requests)
            groups.append(events)
        out[name] = groups
        print(name, len(groups), "groups,", sum(map(len, groups)), "arrivals", flush=True)
    atomic_json(WORK / "clock.json.gz", out)


def replay_group(job):
    import asyncio
    import analysis.kv_openhands_fresh_cpu as cpu

    cpu.VIEWS = WORK / "views"
    real = cpu.read
    cpu.read = lambda p: dict(real(p), rows=[]) if Path(p) == cpu.OLD / "snapshots.json" else real(p)
    return asyncio.run(cpu.replay(job))


def screen(name):
    from concurrent.futures import ProcessPoolExecutor
    from analysis.kv_overnight_screen import atomic_json, private_rows
    from analysis.kv_openhands_long import arms

    groups = private_rows(WORK / "clock.json.gz")[name]
    totals, rows = {}, []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for i, res in enumerate(pool.map(replay_group, [(i, g, {}) for i, g in enumerate(groups)])):
            assert res["group"] == i and totals.keys().isdisjoint(res["totals"])
            totals.update(res["totals"])
            rows.extend(res["rows"])
    c, issues = Counter(), defaultdict(set)
    for r in rows:
        a = arms(r)
        r["arms"] = a
        r["remote_only"] = r["donors"][1 - r["native"]] and not r["donors"][r["native"]]
        for k, x, y in (("Joint!=Local", "B", "A_plus"), ("Joint!=Guard", "B", "G"), ("Guard!=Local", "G", "A_plus")):
            if a[x] != a[y]:
                c[k] += 1
                issues[k].add(r["issue"].split("@")[0])
        c["remote_only"] += r["remote_only"]
        c["C_unresolved"] += a["C"] is None
    admitted = sum(v.get("admitted", 0) for v in totals.values())
    out = dict(scenario=name, limit=LIMIT, arrivals=sum(v["arrivals"] for v in totals.values()), admitted=admitted,
               donor_eligible=len(rows), issues_with_donor=len({r["issue"].split("@")[0] for r in rows}),
               **c, issues_by_disagreement={k: len(v) for k, v in issues.items()},
               per_1000_admitted={k: round(1000 * v / max(1, admitted), 3) for k, v in c.items()})
    atomic_json(PUB / f"screen-{name}.json", dict(out, denominators=totals))
    atomic_json(WORK / f"donor-decisions-{name}.json.gz", rows)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"census": census, "render": render, "clock": clock}.get(cmd, lambda: screen(sys.argv[2]))()
