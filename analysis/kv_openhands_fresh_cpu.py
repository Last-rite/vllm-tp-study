"""CPU-only coverage of frozen OpenHands routing decisions across the full release."""

from concurrent.futures import ProcessPoolExecutor
from collections import Counter, defaultdict
import asyncio
import heapq
import json
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq

from analysis.kv_cache_residency import Event, PrefixCache, digest, read
from analysis.kv_openhands_inputs import HASHES, WORK as INPUT
from analysis.kv_openhands_replay import Turn, simulate, Sidecar, blocks, key
from analysis.kv_sibling_opportunities import FULL, least_requests
from analysis.kv_overnight_screen import atomic_json, private_rows, fingerprint
from analysis.kv_scale_frame import WORK as OLD_WORK, PUB as OLD, PILOT
from analysis.kv_scale_render import one_file
from analysis.kv_scale_snapshots import render_group, snapshot_workers
from analysis.kv_scale_lock import score_snapshot
from analysis.kv_four_arm_dynamo import choose
from analysis.kv_local_mode_transfer import LOCK
from analysis.kv_recurrence_inputs import token_hash
from analysis.kv_shared_paper_hardware import actions
from analysis.kv_trust_inputs import GATE
from analysis.kv_long_agent_external import keep
from analysis.kv_worker_local_opportunities import PANELS, DEST, OUT as LOOPS

WORK = Path("../kv-four-arm-work/openhands-fresh-cpu")
PUB = Path("results/kv/openhands_fresh_cpu")
VIEWS = WORK / "views"


def render_file(job):
    return one_file(job, views=VIEWS)


def render():
    VIEWS.mkdir(parents=True, exist_ok=True)
    paths = sorted(INPUT.glob("*.parquet"))
    assert tuple(map(digest, paths)) == HASHES
    jobs = []
    base = 0
    for path in paths:
        jobs.append((path, base, None, set()))
        base += pq.ParquetFile(path).metadata.num_rows
    assert base == 6055
    with ProcessPoolExecutor(max_workers=3) as pool:
        for name in pool.map(render_file, jobs):
            print(name, flush=True)
    assert len(list(VIEWS.glob("*.npz"))) == base


def clock_group(group):
    streams, tools = [], {}
    for issue in group:
        with np.load(
            INPUT / "issues" / (issue + ".npz"), allow_pickle=False
        ) as archive:
            meta = json.loads(str(archive["meta"]))
        runs = []
        for m in meta:
            turns = []
            for j, tool in enumerate(m["tools"]):
                # The neutral request-count clock is independent of prompt length and cache content.
                ev = Event(issue, "clock", 1, (), (m["record"], j), None, 0, True)
                turns.append(Turn(ev, ev, (), 0, 0))
                tools[m["record"], j] = tool
            assert len(turns) == len(m["turns"])
            runs.append((m["record"], turns))
        streams.append((issue, runs))
    events = []

    def capture(record, t, pre, w, free, now, arms, ix):
        turn = t.e.prompt[1]
        events.append(
            dict(
                record=record,
                turn=turn,
                issue=t.e.task,
                w=w,
                t=now,
                done=max(free[w], now) + 140,
                tool=tools[record, turn],
            )
        )

    simulate(streams, 2, observe=capture, specs=(), placement=least_requests)
    return events


def clock():
    all_issues = read(FULL)["issues"]
    groups = [clock_group(all_issues[j : j + 4]) for j in range(0, len(all_issues), 4)]
    by_first = {g[0]["record"]: g for g in groups}
    for old in private_rows(OLD_WORK / "clock.json.gz"):
        new = by_first[old[0]["record"]]
        assert all(
            {k: e[k] for k in v} == v for e, v in zip(new[: len(old)], old, strict=True)
        )
    assert sum(map(len, groups)) == 114461
    atomic_json(WORK / "clock.json.gz", groups)
    print("Clock matches original snapshots;", len(groups), "complete groups")


def exclusion_sets():
    # The published frame excluded these earlier design/development panels, including
    # a few requests that were reserved or stopped before a complete device timing.
    earlier = {
        r.get("issue", r.get("tag")) for f in PANELS for r in read(LOOPS / f)["rows"]
    }
    earlier.update(r["issue"] for r in read(DEST)["selected"])
    assert len(earlier) == read(PILOT / "context-census.json")["excluded_issues"] == 91
    scaled = {r["issue"] for r in read(OLD / "frame.json")["rows"]}
    assert len(scaled) == 36 and scaled.isdisjoint(earlier)
    excluded = earlier | scaled
    verified = set()
    for file, field in (
        ("measured.json", "rows"),
        ("natural-measured.json", "rows"),
        ("replication-results.json", "rows"),
        ("prior-crossover-results.json", "issues_detail"),
        ("openhands-stock-decode-repeat-results.json", "controls"),
        ("openhands-cumulative-prefix-stopped-results.json", "observations"),
        ("local-mode-train-design.json", "rows"),
        ("local-mode-test-design.json", "rows"),
    ):
        verified.update(r["issue"] for r in read(LOOPS / file)[field])
    cal = read(LOOPS / "calibration-packet.json")["rows"]
    observed = read(LOOPS / "openhands-reread-calibration-raw.json")["rows"]
    assert {r["id"] for r in cal} == {r["id"] for r in observed}
    verified.update(r["tag"] for r in cal)
    verified.update(r["issue"] for r in read(PILOT / "decisions.json")["rows"])
    verified.update(r["id"] for r in read(OLD / "service-results.json")["rows"])
    assert verified <= excluded and None not in excluded
    return excluded, verified


def history_unresolved(decision, workers, labels, margin):
    ds = decision["estimates"]
    gap = decision["ordinary_difference_ms"]
    native = decision["native"]
    raw = actions(gap, native, ds, margin)["metadata"]
    if not raw % 2:
        return False
    debts = [max(-gap, 0), max(gap, 0)]
    net = [e["metadata"] - p if e else None for e, p in zip(ds, debts)]
    missing = [
        w["history_key"] is not None and w["history_key"] not in labels for w in workers
    ]
    j = raw // 2
    marginal = 0 < net[j] <= margin and missing[j]
    two_prior = all(w["history_key"] is not None for w in workers)
    tie = all(v is not None and v > 0 for v in net) and abs(net[0] - net[1]) <= 1e-9
    return bool(marginal or (two_prior and tie and any(missing)))


def mode_key(a, b):
    if a == b:
        return "same"
    return (
        ("verify" if a % 2 else "ordinary")
        + "-to-"
        + ("verify" if b % 2 else "ordinary")
    )


async def replay(job, observe_donor=None):
    group_number, events, saved_draws = job
    sources = render_group(events, VIEWS)
    old_snap = read(OLD / "snapshots.json")
    controls = {(r["record"], r["turn"]): r for r in old_snap["rows"]}
    old_dec = {r["id"]: r for r in read(OLD / "decisions.json")["rows"]}
    archive = read(OLD / "prior-raw.json")
    labels = {r["id"]: r for r in archive["cards"][0]["rows"]}
    assert set(labels) == set(old_snap["prior_ids"])
    params = read(PILOT / "decisions.json")
    assert params["fits"] == digest(LOCK)
    assert min(params["ordinary_beta"][1:]) > 0
    models = read(LOCK)["models"]
    margin = params["margin_ms"]
    thresh = read(GATE)["threshold"]
    totals = defaultdict(Counter)
    rows = []
    caches = [PrefixCache(32768), PrefixCache(32768)]
    bank = Sidecar(2048)
    past, idx, ends = {}, {}, []
    for ix, e in enumerate(events):
        w, now = e["w"], e["t"]
        while ends and ends[0][0] <= now:
            _, _, dw, ev, ob = heapq.heappop(ends)
            caches[dw].dense_completion(ev)
            bank.finish(ob, dw)
        rec, turn, issue = e["record"], e["turn"], e["issue"]
        ct = totals[issue]
        ct["arrivals"] += 1
        m, ids = sources[rec][turn]
        ctrl = controls.get((rec, turn))
        assert m["issue"] == issue
        if m["oversize"]:
            assert ctrl is None
            continue
        ct["admitted"] += 1
        blob = ids.tobytes()
        ev = Event(
            issue, "native", len(ids), blocks(blob, idx), (rec, turn), None, 0, True
        )
        pre = [16 * c.match(ev) for c in caches]
        lo = m["start"]
        span = (
            None
            if lo is None
            else ((issue, key(blob[4 * lo : 4 * (lo + 2048)])), key(blob[: 4 * lo]), lo)
        )
        if span:
            ct["span"] += 1
        workers = snapshot_workers(bank, span, pre, lo, ids, past, ix, now, {})
        donor = [v["origin"] is not None for v in workers]
        if any(donor) or ctrl:
            t = ids.tolist()
            possible = [j for j in (0, 1) if pre[j] == max(pre)]
            if ctrl:
                assert ctrl["target"] == token_hash(t) and ctrl["prefixes"] == pre
                assert ctrl["origins"] == [
                    token_hash(x["origin"]["tokens"]) if x["origin"] else None
                    for x in workers
                ]
                assert ctrl["histories"] == [x["history_key"] for x in workers]
                native = ctrl["native"]
                ct["original_targets_reproduced"] += 1
            elif (rec, turn) in saved_draws:
                native = saved_draws[rec, turn]
            else:
                upstream = await choose(t, pre)
                assert upstream["observed"] == pre
                native = upstream["worker"]
            assert native in possible
            opts = []
            for j in possible:
                target = dict(tokens=t, start=lo, workers=workers, native=j, id=issue)
                d = score_snapshot(target, labels, params, models, margin, thresh)
                if ctrl and j == native:
                    assert d == old_dec[issue]
                a = d["actions"]
                b = a["B"]
                unknown = history_unresolved(d, workers, labels, margin)
                other = 1 - j if not donor[j] and donor[1 - j] else j
                opts.append(
                    dict(
                        native=j,
                        A_plus=a["A_plus"],
                        B=b,
                        C=None if unknown else a["C"],
                        A_star=a["A_star"],
                        fallback=2 * other + int(donor[other]),
                    )
                )
            if any(donor):
                rows.append(
                    dict(
                        issue=issue,
                        record=rec,
                        turn=turn,
                        tool=e["tool"],
                        tokens=len(ids),
                        target=token_hash(t),
                        prefixes=pre,
                        native=native,
                        donors=donor,
                        previous=[x["history_key"] for x in workers],
                        options=opts,
                    )
                )
                if observe_donor is not None:
                    observe_donor(rows[-1], t, lo, workers)
        # With no eligible donor, the frozen fresh cost decreases with prefix length.
        # Both routers therefore use the same longest-prefix worker, including ties.
        if span:
            past[ix] = dict(
                tokens=ids.tolist(), start=lo, prefix=pre[w], worker=w, done=e["done"]
            )
        ob = bank.inspect(span, pre, w, ix, rec)
        heapq.heappush(ends, (e["done"], ix, w, ev, ob))
    return dict(group=group_number, totals=dict(totals), rows=rows)


def run_group(job):
    return asyncio.run(replay(job))


def screen():
    assert len(list(VIEWS.glob("*.npz"))) == 6055
    groups = private_rows(WORK / "clock.json.gz")
    prior = {}
    if (PUB / "donor-decisions.json.gz").exists():
        prior = {
            (r["record"], r["turn"]): r["native"]
            for r in private_rows(PUB / "donor-decisions.json.gz")
        }
    jobs = [
        (
            i,
            g,
            {
                (e["record"], e["turn"]): prior[e["record"], e["turn"]]
                for e in g
                if (e["record"], e["turn"]) in prior
            },
        )
        for i, g in enumerate(groups)
    ]
    totals, rows = {}, []
    with ProcessPoolExecutor(max_workers=3) as pool:
        for i, result in enumerate(pool.map(run_group, jobs, chunksize=2)):
            assert result["group"] == i and totals.keys().isdisjoint(result["totals"])
            totals.update(result["totals"])
            rows.extend(result["rows"])
            if (i + 1) % 100 == 0:
                print("completed groups", i + 1, flush=True)
    assert sum(v.get("original_targets_reproduced", 0) for v in totals.values()) == 36
    assert sum(v["arrivals"] for v in totals.values()) == 114461 and len(totals) == 2438
    PUB.mkdir(exist_ok=True)
    keep(PUB / "issue-denominators.json", totals)
    if prior:
        assert rows == private_rows(PUB / "donor-decisions.json.gz")
    else:
        atomic_json(PUB / "donor-decisions.json.gz", rows)
    print("screened", len(rows), "donor-eligible arrivals")


def repo(issue):
    return issue.rsplit("-", 1)[0]


def chosen(row):
    return next(o for o in row["options"] if o["native"] == row["native"])


def changed(o):
    return o["A_plus"] != o["B"]


def coverage(issues, rows, totals):
    pool = [r for r in rows if r["issue"] in issues]
    decisions = [chosen(r) for r in pool]
    switches = [r for r, d in zip(pool, decisions, strict=True) if changed(d)]
    fallback = [
        r for r, d in zip(pool, decisions, strict=True) if d["fallback"] != d["B"]
    ]
    known_history = [
        r
        for r, d in zip(pool, decisions, strict=True)
        if d["C"] is not None and d["C"] != d["B"]
    ]
    unknown_history = [
        r for r, d in zip(pool, decisions, strict=True) if d["C"] is None
    ]

    def count(rs):
        return dict(
            turns=len(rs),
            issues=len({r["issue"] for r in rs}),
            repos=len({repo(r["issue"]) for r in rs}),
        )

    ct = Counter()
    for i in issues:
        ct.update(totals[i])
    types = defaultdict(list)
    tools = defaultdict(list)
    for r in switches:
        d = chosen(r)
        assert d["A_plus"] // 2 != d["B"] // 2
        types[mode_key(d["A_plus"], d["B"])].append(r)
        tools[r["tool"]].append(r)
    by_detector = {k: count(rs) for k, rs in types.items()}
    any_change = [r for r in pool if any(map(changed, r["options"]))]
    always_change = [r for r in pool if all(map(changed, r["options"]))]
    return dict(
        issues=len(issues),
        repos=len({repo(i) for i in issues}),
        arrivals=ct["arrivals"],
        admitted=ct["admitted"],
        admitted_issues=sum(totals[i].get("admitted", 0) > 0 for i in issues),
        geometry=ct["span"],
        donor=count(pool),
        changed=count(switches),
        changed_by_mode=by_detector,
        changed_by_tool={t: count(v) for t, v in tools.items()},
        beyond_fallback=count(fallback),
        fallback_changes=count(
            [
                r
                for r, d in zip(pool, decisions, strict=True)
                if d["A_plus"] != d["fallback"]
            ]
        ),
        tie_bounds=dict(lower=count(always_change), upper=count(any_change)),
        eligible_priors=count([r for r in pool if any(r["previous"])]),
        history_changes_identified=count(known_history),
        history_changes_unresolved=count(unknown_history),
        same_worker_mode_changes=count(
            [
                r
                for r, d in zip(pool, decisions, strict=True)
                if d["A_star"] != d["A_plus"]
            ]
        ),
    )


def report():
    rows = private_rows(PUB / "donor-decisions.json.gz")
    totals = read(PUB / "issue-denominators.json")
    seen, measured = exclusion_sets()
    fresh = set(totals) - seen
    assert seen <= totals.keys()
    old_frame = read(OLD / "frame.json")
    original = {r["issue"] for r in old_frame["rows"]}
    qualified = [
        r
        for r in read(PILOT / "context-census.json")["native_rows"]
        if r["decode_needed"] <= 12288
    ]
    assert {r["issue"] for r in qualified} == original
    assert len({(r["record"], r["turn"]) for r in rows}) == len(rows)
    result = {
        k: coverage(v, rows, totals)
        for k, v in (("all", set(totals)), ("fresh", fresh), ("excluded", seen))
    }
    switches = [r for r in rows if r["issue"] in fresh and changed(chosen(r))]
    groups = defaultdict(list)
    for r in switches:
        groups[r["issue"]].append(r)
    by_repo = {}
    for name in sorted({repo(i) for i in fresh}):
        v = coverage({i for i in fresh if repo(i) == name}, rows, totals)
        by_repo[name] = dict(
            fresh_issues=v["issues"],
            arrivals=v["arrivals"],
            admitted=v["admitted"],
            donor_eligible=v["donor"]["turns"],
            switches=v["changed"]["turns"],
            switch_issues=v["changed"]["issues"],
            beyond_fallback=v["beyond_fallback"]["turns"],
        )
    roster = []
    # Prespecified issue-level sampling within the conditional switch cohort, independent of outcomes.
    for issue, pool in sorted(groups.items()):
        r = min(
            pool,
            key=lambda v: fingerprint(
                "openhands-fresh-switch-v1", v["record"], v["turn"]
            ),
        )
        o = chosen(r)
        roster.append(
            dict(
                issue=issue,
                repo=repo(issue),
                record=r["record"],
                turn=r["turn"],
                tool=r["tool"],
                tokens=r["tokens"],
                target=r["target"],
                prefixes=r["prefixes"],
                actions=o,
                change=mode_key(o["A_plus"], o["B"]),
            )
        )
    assert len({r["target"] for r in roster}) == len(roster)
    assert not {r["target"] for r in roster} & {
        r["target"] for r in read(OLD / "snapshots.json")["rows"]
    }
    keep(
        PUB / "conditional-roster.json",
        dict(
            selection="minimum openhands-fresh-switch-v1 hash per fresh issue among changed placements",
            rows=roster,
        ),
    )
    keep(
        PUB / "coverage.json",
        dict(
            populations=result,
            fresh_by_repo=by_repo,
            old_prefilter=dict(
                turns=len(qualified),
                issues=len(original),
                remaining_issues=len(original & fresh),
            ),
            excluded_issues=sorted(seen),
            documented_gpu_rosters=sorted(measured),
            selected_by_mode=dict(Counter(r["change"] for r in roster)),
            shared_repos_with_previous=sorted(
                {repo(i) for i in groups} & {repo(i) for i in seen}
            ),
            max_single_issue_switches=max(map(len, groups.values()), default=0),
            protocol=digest(Path("docs/KV_OPENHANDS_FRESH_CPU_PROTOCOL.md")),
            sources={
                str(f): digest(f)
                for f in (
                    FULL,
                    LOCK,
                    GATE,
                    OLD / "decisions.json",
                    OLD / "snapshots.json",
                    OLD / "prior-raw.json",
                    PILOT / "decisions.json",
                )
            },
            decisions_sha256=digest(PUB / "donor-decisions.json.gz"),
            totals_sha256=digest(PUB / "issue-denominators.json"),
            roster_sha256=digest(PUB / "conditional-roster.json"),
        ),
    )
    print(json.dumps(result["fresh"], indent=2))


def audit():
    """Independent joins on sealed decisions and the original native prompt archives."""
    summary = read(PUB / "coverage.json")
    totals = read(PUB / "issue-denominators.json")
    records = private_rows(PUB / "donor-decisions.json.gz")
    assert digest(PUB / "donor-decisions.json.gz") == summary["decisions_sha256"]
    assert digest(PUB / "issue-denominators.json") == summary["totals_sha256"]
    assert digest(PUB / "conditional-roster.json") == summary["roster_sha256"]
    excluded = set(summary["excluded_issues"])
    fresh = [r for r in records if r["issue"] not in excluded]
    table = defaultdict(list)
    for row in fresh:
        opts = {v["native"]: v for v in row["options"]}
        assert all(v["B"] == v["C"] for v in opts.values())
        d = opts[row["native"]]
        a, b, f = d["A_plus"], d["B"], d["fallback"]
        assert d["A_star"] == a
        if a == b == f:
            label = "all_agree"
        elif b == f:
            assert a % 2 == 0 and b % 2 == 1 and sum(row["donors"]) == 1
            label = "both_move_to_only_donor"
        elif a == b:
            assert b % 2 == 0 and f % 2 == 1 and sum(row["donors"]) == 1
            label = "joint_declines_fallback_move"
        else:
            assert a == f and a % 2 == b % 2 == 1 and all(row["donors"])
            label = "joint_picks_other_donor"
        table[label].append(row)
    triggered = [r for k, rs in table.items() if k != "all_agree" for r in rs]
    observed = summary["populations"]["fresh"]
    assert len(fresh) == observed["donor"]["turns"]
    assert (
        sum(totals[i].get("admitted", 0) for i in totals if i not in excluded)
        == observed["admitted"]
    )
    assert (
        len(table["both_move_to_only_donor"]) + len(table["joint_picks_other_donor"])
        == observed["changed"]["turns"]
    )
    assert (
        len(table["joint_declines_fallback_move"])
        + len(table["joint_picks_other_donor"])
        == observed["beyond_fallback"]["turns"]
    )

    archive_counts = Counter()
    for path in sorted((OLD_WORK / "views").glob("*.npz")):
        with (
            np.load(path, allow_pickle=False) as old,
            np.load(VIEWS / path.name, allow_pickle=False) as new,
        ):
            current = json.loads(str(new["meta"]))
            for turn, meta in json.loads(str(old["meta"])).items():
                assert {k: v for k, v in meta.items() if k != "gold"} == current[turn]
                if not meta["oversize"]:
                    assert np.array_equal(old[turn], new[turn])
                    archive_counts["admitted_token_arrays"] += 1
                archive_counts["turns"] += 1
            archive_counts["trajectories"] += 1
    assert archive_counts == dict(
        turns=9140, admitted_token_arrays=4304, trajectories=551
    )
    keep(
        PUB / "audit.json",
        dict(
            archive_counts=dict(archive_counts),
            fresh_decisions={
                k: dict(turns=len(rs), issues=len({r["issue"] for r in rs}))
                for k, rs in table.items()
            },
            any_three_policy_disagreement=dict(
                turns=len(triggered), issues=len({r["issue"] for r in triggered})
            ),
            history_disagreements_or_unresolved_across_all_tie_choices=0,
            baseline="A_plus",
            joint="B",
            comparator="only-donor fallback",
        ),
    )


if __name__ == "__main__":
    {
        "render": render,
        "clock": clock,
        "screen": screen,
        "report": report,
        "audit": audit,
    }[sys.argv[1]]()
