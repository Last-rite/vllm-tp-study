"""Decision-only OpenHands replay against the pinned upstream Rust transfer planner."""

import argparse
from collections import Counter, OrderedDict, defaultdict
from concurrent.futures import ProcessPoolExecutor
import ctypes as C
from functools import lru_cache
import gzip
import heapq
import json
from pathlib import Path

import numpy as np
from analysis.kv_cache_residency import PrefixCache, read, digest
from analysis.kv_local_mode_transfer import LOCK
from analysis.kv_scale_lock import score_snapshot
from analysis.kv_trust_inputs import GATE
from analysis.kv_openhands_replay import key
from trace_input import groups, requests, TRACE

N = 2048
KV_BYTES = 2 * 36 * 8 * 128 * 2
ROOT = Path("results/kv/openhands_fresh_cpu")
EXCLUDED = set(read(ROOT / "coverage.json")["excluded_issues"])
EXPECTED = {
    k: v["admitted"]
    for k, v in read(ROOT / "issue-denominators.json").items()
    if k not in EXCLUDED and v.get("admitted")
}
with gzip.open(ROOT / "donor-decisions.json.gz", "rt") as f:
    ARCHIVE = {(r["record"], r["turn"]): r for r in json.load(f)}
OLD = read(Path("results/kv/four_arm/decisions.json"))
assert OLD["fits"] == digest(LOCK)
MODEL = read(LOCK)["models"]
THRESH = read(GATE)["threshold"]
ARMS = (
    "joint",
    "nebula_matched",
    "nebula_pic",
    "joint_publish_all",
    "matched_publish_all",
    "matched_hits_only",
)
FIELDS = "record turn native home first_prefix second_prefix marked eligible_mask directory_mask reused source transfer_tokens prefix_forgone selected_prefix tick done limited".split()


def init(lib, views):
    global rust, view_dir
    rust = C.CDLL(str(lib.resolve()))
    view_dir = views
    ptr, u = C.c_void_p, C.c_uint64
    rust.state_new.argtypes, rust.state_new.restype = [], ptr
    for name, args in dict(
        assign=[ptr, u, u, u, C.POINTER(u)], close_ids=[ptr, u, u], state_end=[ptr]
    ).items():
        fn = getattr(rust, name)
        fn.argtypes, fn.restype = args, None


def assign(state, mask, homes, global_tokens):
    assert 0 <= mask <= 3 and 1 <= homes <= 3 and global_tokens >= 0
    out = (C.c_uint64 * 4)()
    rust.assign(state, mask, homes, global_tokens, out)
    home, src, res, cold = out
    assert homes & (1 << home) and bool(cold) == (mask == 0)
    assert (mask & (1 << src)) if mask else (home == src)
    return home, src, res, cold


@lru_cache(128)
def tokens(rid, length, span):
    rec, turn = rid
    with np.load(view_dir / f"{rec}.npz", allow_pickle=False) as z:
        ids = z[str(turn)].astype("<u4", copy=False)
    raw = ids.tobytes()
    (issue, h), ctx, start = span
    assert len(ids) == length and key(raw[4 * start : 4 * (start + N)]).hex() == h
    assert key(raw[: 4 * start]).hex() == ctx
    return ids.tolist()


def joint(ev, span, rid, eligible, banks, prefixes, native, past, states, now):
    if not eligible:
        return native, False
    target = tokens(rid, ev.length, span)
    workers = []
    for w, p in enumerate(prefixes):
        info = dict(prefix=p, origin=None, prior=None, history_key=None)
        if eligible & (1 << w):
            original, previous = banks[w][span[0]]

            def lookup(ref, truncate=False):
                prev, saved_prefix, t, rank = past[ref]
                pe, ps = states[prev]
                assert t <= now and rank == w and ps[0] == span[0]
                ids = tokens(prev, pe.length, ps)
                assert ids[ps[2] : ps[2] + N] == target[span[2] : span[2] + N]
                if truncate:
                    return dict(tokens=ids[: ps[2] + N], start=ps[2])
                return dict(tokens=ids, start=ps[2], prefix=saved_prefix)

            info["origin"] = lookup(original, True)
            if previous is not None and states[past[previous][0]][1][1] not in (
                span[1],
                states[past[original][0]][1][1],
            ):
                info["prior"] = lookup(previous)
        workers.append(info)
    e = dict(id=rid, tokens=target, start=span[2], workers=workers, native=native)
    action = score_snapshot(e, {}, OLD, MODEL, OLD["margin_ms"], THRESH)["actions"]["B"]
    return action // 2, bool(action % 2)


def simulate(group, states, arm, ticks, reverse_ties):
    rows = group["clock"]
    slot = {
        r: (issue, j % 2)
        for issue, runs in group["runs"]
        for j, (r, _) in enumerate(runs)
    }
    first, latest, follower = {}, {}, {}
    for i, e in enumerate(rows):
        if (e["record"], e["turn"]) not in states:
            continue
        stream = slot[e["record"]]
        if stream in latest:
            follower[latest[stream]] = i
        else:
            first[stream] = i
        latest[stream] = i
    queue = [(rows[i]["t"], 1, i) for i in first.values()]
    heapq.heapify(queue)
    caches = [PrefixCache(32768), PrefixCache(32768)]
    banks = [OrderedDict(), OrderedDict()]
    pic_inflight, free = [0, 0], [0, 0]
    active, past, output = {}, {}, {}
    rs = rust.state_new()
    while queue:
        now, arrival, i = heapq.heappop(queue)
        row = rows[i]
        rid = row["record"], row["turn"]
        ev, span = states[rid]
        if not arrival:
            w, reuse, origin, res, cold = active.pop(i)
            if res:
                rust.close_ids(rs, res, cold)
                pic_inflight[w] -= 1
            if not reuse or arm.endswith("publish_all"):
                caches[w].dense_completion(ev)
            if span:
                bank = banks[w]
                entry = bank.get(span[0])
                if entry is None:
                    bank[span[0]] = [i, None]
                    if len(bank) > 16:
                        bank.popitem(last=False)
                elif reuse and entry[0] == origin:
                    entry[1] = i
                bank.move_to_end(span[0])
            if i in follower:
                nxt = follower[i]
                heapq.heappush(queue, (max(now, rows[nxt]["t"]), 1, nxt))
            continue
        p = [16 * c.match(ev) for c in caches]
        # A common, reproducible native draw on exact-prefix ties, independent of outcomes.
        tie = row["w"] ^ reverse_ties
        native = tie if p[0] == p[1] else int(p[1] > p[0])
        seen = eligible = 0
        if span:
            for w, bank in enumerate(banks):
                if span[0] in bank:
                    seen |= 1 << w
                    origin = bank[span[0]][0]
                    if states[past[origin][0]][1][1] != span[1] and p[w] <= span[2]:
                        eligible |= 1 << w
        mask = seen if arm == "nebula_pic" else eligible
        res = cold = transfer = 0
        limited = False
        source = -1
        if arm.startswith("joint"):
            w, reuse = joint(
                ev, span, rid, eligible, banks, p, native, past, states, now
            )
            if reuse:
                assert eligible & (1 << w)
                source = w
        elif span and (arm != "matched_hits_only" or mask):
            homes = sum((pic_inflight[w] < 8) << w for w in (0, 1))
            # At most eight concurrent closed-loop slots per group.
            assert homes
            limited = homes != 3
            w, src, res, cold = assign(rs, mask, homes, ev.length - N)
            pic_inflight[w] += 1
            reuse = bool(mask)
            source = src if reuse else -1
            transfer = N if reuse and src != w else 0
        else:
            w, reuse = native, False
        done = max(now, free[w]) + ticks
        free[w] = done
        assert done > now
        prev = banks[w].get(span[0]) if span else None
        active[i] = w, reuse, prev[0] if prev else None, res, cold
        past[i] = rid, p[w], done, w
        heapq.heappush(queue, (done, 0, i))
        if ev.task not in EXCLUDED:
            output[rid] = (
                rid[0],
                rid[1],
                native,
                w,
                *p,
                int(span is not None),
                eligible,
                mask,
                int(reuse),
                source,
                transfer,
                max(p) - p[w],
                p[w],
                now,
                done,
                int(limited),
            )
    rust.state_end(rs)
    assert not active and pic_inflight == [0, 0] and len(past) == len(states)
    return output


def frozen(group, states):
    count = Counter()
    rs = rust.state_new()
    for rid, (ev, span) in states.items():
        if rid not in ARCHIVE or ev.task in EXCLUDED:
            continue
        r = ARCHIVE[rid]
        n, p, holders = r["native"], r["prefixes"], r["donors"]
        mask = sum(v << w for w, v in enumerate(holders))
        B = next(v["B"] for v in r["options"] if v["native"] == n)
        w, src, res, cold = assign(rs, mask, 3, ev.length - N)
        rust.close_ids(rs, res, cold)
        fixed, fsrc, res, cold = assign(rs, mask, 1 << n, ev.length - N)
        rust.close_ids(rs, res, cold)
        assert not cold and fixed == n and p[n] == max(p)
        count.update(
            dict(
                donor_turns=1,
                sole_donor=int(sum(holders) == 1),
                joint_moves=int(B // 2 != n),
                nebula_moves=int(w != n),
                joint_verified=B % 2,
                nebula_planned_remote=int(src != w),
                different_home=int(w != B // 2),
                joint_prefix_forgone=p[n] - p[B // 2],
                nebula_prefix_forgone=p[n] - p[w],
                fixed_native_remote=int(fsrc != n),
                fixed_native_whole_uncovered=int(fsrc != n and p[n] <= span[2]),
            )
        )
        if sum(holders) == 1 and not holders[n]:
            count["remote_sole"] += 1
            if B // 2 == n:
                count["joint_stays_remote_sole"] += 1
                count["joint_stays_remote_sole_whole_uncovered"] += int(p[n] <= span[2])
                count["joint_stays_protected_tokens"] += p[n] - p[w]
    rust.state_end(rs)
    return count


def run(job):
    gid, group, ticks, reverse, arms = job
    states = requests(group)
    result = {arm: simulate(group, states, arm, ticks, reverse) for arm in arms}
    ids = sorted(result["joint"])
    assert all(sorted(x) == ids for x in result.values())
    issues = Counter(states[r][0].task for r in ids)
    totals, pairs = {}, {}
    for arm, data in result.items():
        c = Counter()
        for r in data.values():
            (
                rec,
                turn,
                n,
                w,
                p0,
                p1,
                marked,
                eligible,
                mask,
                reuse,
                src,
                x,
                lost,
                p,
                now,
                done,
                limited,
            ) = r
            c.update(
                dict(
                    turns=1,
                    marked=marked,
                    eligible_turns=int(bool(eligible)),
                    directory_hits=int(bool(mask)),
                    reuse=reuse,
                    moves=int(w != n),
                    moves_on_miss=int(w != n and not mask),
                    positive_loss=int(lost > 0),
                    prefix_forgone=lost,
                    selected_prefix=p,
                    loss_on_directory_miss=lost if not mask else 0,
                    loss_on_directory_hit=lost if mask else 0,
                    transfer_tokens=x,
                    transfer_events=int(bool(x)),
                    limited=limited,
                    prompt_tokens=states[rec, turn][0].length,
                )
            )
        totals[arm] = c
        base = (
            result["joint_publish_all"]
            if arm == "matched_publish_all"
            else result["joint"]
        )
        pairs[arm] = Counter(
            dict(
                different_home=sum(data[r][3] != base[r][3] for r in ids),
                different_selected_prefix=sum(data[r][13] != base[r][13] for r in ids),
                different_reuse=sum(data[r][9] != base[r][9] for r in ids),
            )
        )
    audit = [dict(group=gid, arm=a, rows=[result[a][r] for r in ids]) for a in arms]
    return totals, pairs, issues, frozen(group, states), audit


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lib", required=True, type=Path)
    ap.add_argument("--views", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--ticks", type=int, default=140)
    ap.add_argument("--reverse-ties", action="store_true")
    ap.add_argument("--primary-only", action="store_true")
    args = ap.parse_args()
    assert args.ticks > 0 and args.jobs > 0
    args.out.mkdir(parents=True, exist_ok=True)
    sums, pairs, issues, fixed = (
        defaultdict(Counter),
        defaultdict(Counter),
        Counter(),
        Counter(),
    )
    arms = ARMS[:3] if args.primary_only else ARMS
    jobs = (
        (i, g, args.ticks, int(args.reverse_ties), arms) for i, g in enumerate(groups())
    )
    audit_file = args.out / "decisions.jsonl.gz"
    with (
        gzip.GzipFile(str(audit_file), "wb", mtime=0) as f,
        ProcessPoolExecutor(
            args.jobs, initializer=init, initargs=(args.lib, args.views)
        ) as pool,
    ):
        for k, (tot, paired, coverage, shared, audit) in enumerate(
            pool.map(run, jobs, chunksize=3), 1
        ):
            issues.update(coverage)
            fixed.update(shared)
            for a in arms:
                sums[a].update(tot[a])
                pairs[a].update(paired[a])
            for g in audit:
                f.write((json.dumps(g, separators=(",", ":")) + "\n").encode())
            if k % 100 == 0:
                print(f"{k} groups", flush=True)
    assert issues == EXPECTED and sum(issues.values()) == 41148 and k == 610
    assert (fixed["donor_turns"], fixed["joint_moves"]) == (310, 147)
    for c in sums.values():
        c["planned_dense_kv_bytes"] = c["transfer_tokens"] * KV_BYTES
    fixed["fixed_native_planned_dense_kv_bytes"] = (
        fixed["fixed_native_remote"] * N * KV_BYTES
    )
    summary = dict(
        groups=k,
        issues=len(issues),
        ticks=args.ticks,
        reverse_ties=args.reverse_ties,
        trace_sha256=digest(TRACE),
        audit_fields=FIELDS,
        audit_sha256=digest(audit_file),
        arms=sums,
        paired=pairs,
        frozen=fixed,
    )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
