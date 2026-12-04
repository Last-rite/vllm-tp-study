"""Run from research checkout 844c5ae using the existing local OpenHands replay inputs."""

import gzip
import hashlib
import heapq
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from analysis.kv_cache_residency import Event, PrefixCache
from analysis.kv_openhands_replay import Sidecar, blocks, key

BASE = Path("../kv-four-arm-work")
VIEWS = BASE / "openhands-fresh-cpu/views"
DATA = Path("results/kv")
N = 2048


def read(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as s:
        return json.load(s)


def token_sha(tokens):
    return hashlib.sha256(np.asarray(tokens, dtype="<u4").tobytes()).hexdigest()


def replay(arg):
    events, wanted = arg
    cache = [PrefixCache(32768), PrefixCache(32768)]
    bank = Sidecar(N)
    source = {}
    match = []
    pending, index = [], {}
    for i, event in enumerate(events):
        record, turn, now, worker = (event[k] for k in ("record", "turn", "t", "w"))
        while pending and pending[0][0] <= now:
            _, _, w, ev, obs = heapq.heappop(pending)
            cache[w].dense_completion(ev)
            bank.finish(obs, w)
        if record not in source:
            with np.load(VIEWS / f"{record}.npz", allow_pickle=False) as z:
                meta = json.loads(str(z["meta"]))
                source[record] = {
                    int(t): (m, None if m["oversize"] else z[t]) for t, m in meta.items()
                }
        m, ids = source[record][turn]
        if m["oversize"]:
            continue
        blob = ids.tobytes()
        span_start = m["start"]
        span = (
            None
            if span_start is None
            else (
                (event["issue"], key(blob[4 * span_start : 4 * (span_start + N)])),
                key(blob[: 4 * span_start]),
                span_start,
            )
        )
        ev = Event(
            event["issue"], "native", len(ids), blocks(blob, index), (record, turn), None, 0, True
        )
        pre = [16 * c.match(ev) for c in cache]
        if (record, turn) in wanted:
            ref = wanted[record, turn]
            assert pre == [v["prefix"] for v in ref["workers"]] and np.array_equal(
                ids, ref["tokens"]
            )
            assert span_start == ref["start"]
            origins = []
            for w in (0, 1):
                held = bank.workers[w].get(span[0])
                eligible = bool(held and held[0] != span[1] and pre[w] <= span_start)
                stored = ref["workers"][w]["origin"]
                assert eligible == (stored is not None)
                if not eligible:
                    continue
                donor = events[held[2]]
                sr, st = donor["record"], donor["turn"]
                dm, dt = source[sr][st]
                pos = dm["start"]
                assert donor["done"] <= now and donor["w"] == w and donor["issue"] == event["issue"]
                assert stored["start"] == pos and np.array_equal(dt[: pos + N], stored["tokens"])
                assert np.array_equal(ids[span_start : span_start + N], dt[pos : pos + N])
                origins.append(dict(worker=w, record=sr, turn=st, cross_attempt=sr != record))
            match.append(
                dict(
                    issue=event["issue"],
                    record=record,
                    turn=turn,
                    donors=origins,
                    joint=ref["chosen"]["B"],
                )
            )
        obs = bank.inspect(span, pre, worker, i, record)
        heapq.heappush(pending, (event["done"], i, worker, ev, obs))
    return match


def main():
    packet = read(BASE / "openhands-final/dispatch.json.gz")
    sealed = read(DATA / "openhands_fresh_cpu/donor-decisions.json.gz")
    coverage = read(DATA / "openhands_fresh_cpu/coverage.json")
    excluded = set(coverage["excluded_issues"])
    by_id = {tuple(map(int, r["id"].split("/"))): r for r in packet}
    assert set(by_id) == {(r["record"], r["turn"]) for r in sealed if r["issue"] not in excluded}
    clocks = read(BASE / "openhands-fresh-cpu/clock.json.gz")
    jobs = []
    for group in clocks:
        wanted = {
            (e["record"], e["turn"]): by_id[e["record"], e["turn"]]
            for e in group
            if (e["record"], e["turn"]) in by_id
        }
        if wanted:
            jobs.append((group, wanted))
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = sorted(
            [r for group in pool.map(replay, jobs) for r in group],
            key=lambda r: (r["record"], r["turn"]),
        )
    assert len(rows) == len(by_id) == 310
    raw = []
    for path in sorted(Path("../kv-openhands-work").glob("*.parquet")):
        raw.extend(pq.read_table(path, columns=["instance_id", "run_id"]).to_pylist())
    assert len(raw) == 6055
    denoms = read(DATA / "openhands_fresh_cpu/issue-denominators.json")
    cohort = {i for i, v in denoms.items() if v.get("admitted", 0) and i not in excluded}
    records = Counter()
    admitted = Counter()
    for rec, r in enumerate(raw):
        issue = r["instance_id"]
        if issue not in cohort:
            continue
        records[issue] += 1
        with np.load(VIEWS / f"{rec}.npz", allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
        assert all(m["issue"] == issue for m in meta.values())
        if any(not m["oversize"] for m in meta.values()):
            admitted[issue] += 1
    assert len(cohort) == len(records) == len(admitted) == 2309
    categories = Counter()
    by_attempts = defaultdict(Counter)
    for issue in cohort:
        group = by_attempts[records[issue]]
        group["issues"] += 1
        group["admitted_turns"] += denoms[issue]["admitted"]
    changed_issues = defaultdict(set)
    switches_by_origin = Counter()
    slots = Counter()
    verified = Counter()
    for r in rows:
        kinds = {d["cross_attempt"] for d in r["donors"]}
        assert kinds
        origin_kind = {
            frozenset({True}): "sibling_only",
            frozenset({False}): "same_only",
            frozenset({True, False}): "mixed",
        }[frozenset(kinds)]
        categories[origin_kind] += 1
        group = by_attempts[records[r["issue"]]]
        group["eligible_turns"] += 1
        chosen = by_id[r["record"], r["turn"]]["chosen"]
        if chosen["B"] // 2 != chosen["A_plus"] // 2:
            group["changed_placements"] += 1
            changed_issues[records[r["issue"]]].add(r["issue"])
            switches_by_origin[origin_kind] += 1
        for d in r["donors"]:
            assert raw[r["record"]]["instance_id"] == raw[d["record"]]["instance_id"] == r["issue"]
            slots["sibling" if d["cross_attempt"] else "same"] += 1
            if r["joint"] == 2 * d["worker"] + 1:
                verified["sibling" if d["cross_attempt"] else "same"] += 1
    design = read(DATA / "openhands_loops/worker-local-opportunities.json")
    py = next(r for r in design["selected"] if r["issue"] == "pydantic__pydantic-6283")
    pilot = next(r for r in read(BASE / "pilot/inputs.json.gz")["cases"] if r["id"] == py["issue"])
    decision = next(
        r for r in read(DATA / "four_arm/decisions.json")["rows"] if r["issue"] == py["issue"]
    )
    assert (
        token_sha(pilot["tokens"]) == decision["hash"]
        and token_sha(pilot["origin"]["tokens"]) == decision["donor_hash"]
    )
    with np.load(
        Path("../kv-openhands-work/issues") / (py["issue"] + ".npz"), allow_pickle=False
    ) as z:
        ms = json.loads(str(z["meta"]))
        for record, turn, seq, is_origin in [
            (py["source_row"], py["turn"], pilot["tokens"], False),
            (py["origin"]["record"], py["origin"]["turn"], pilot["origin"]["tokens"], True),
        ]:
            slot, m = next((j, m) for j, m in enumerate(ms) if m["record"] == record)
            end, _, lo, hi = m["turns"][turn]
            assert np.array_equal(z[f"r{slot}"][: lo + N if is_origin else end], seq)
    fresh = coverage["populations"]["fresh"]
    for metric, expected in [
        ("admitted_turns", fresh["admitted"]),
        ("eligible_turns", fresh["donor"]["turns"]),
        ("changed_placements", fresh["changed"]["turns"]),
    ]:
        assert sum(group[metric] for group in by_attempts.values()) == expected
        for group in by_attempts.values():
            group.setdefault(metric, 0)
    for n, group in by_attempts.items():
        group["issues_with_changed_placement"] = len(changed_issues[n])
    assert sum(len(issues) for issues in changed_issues.values()) == fresh["changed"]["issues"]
    assert records == admitted
    result = dict(
        by_attempts=dict(sorted(by_attempts.items())),
        changed_by_origin=switches_by_origin,
        same_attempt_turns=[r for r in rows if any(not d["cross_attempt"] for d in r["donors"])],
        eligible=len(rows),
        eligible_issues=len({r["issue"] for r in rows}),
        categories=categories,
        slots=slots,
        joint_verified=verified,
        cohort_issues=len(cohort),
        recorded_attempts=sum(records.values()),
        recorded_distribution=dict(sorted(Counter(records.values()).items())),
        admitted_attempts=sum(admitted.values()),
        admitted_distribution=dict(sorted(Counter(admitted.values()).items())),
        dvc=next(r for r in rows if (r["record"], r["turn"]) == (1293, 4)),
        pydantic=dict(
            target=[py["source_row"], py["turn"]],
            donor=[py["origin"]["record"], py["origin"]["turn"]],
        ),
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
