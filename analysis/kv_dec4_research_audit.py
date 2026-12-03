"""Reconcile available OpenHands opportunities, unpriced mode choices and queue break-evens."""

from collections import Counter, defaultdict

from analysis.kv_cache_residency import digest, read
from analysis.kv_long_agent_external import keep
from analysis.kv_openhands_cumulative_prefix import CENSUS, FRAMES, LIMIT, N, OUT, SEAL
from analysis.kv_openhands_fresh_comparators import compare
from analysis.kv_openhands_history_ablation import CHOICES, ORIGINAL, archived_bank
from analysis.kv_openhands_inputs import load
from analysis.kv_openhands_missing_routes import SEAL as FILL, STAGE as FILL_STAGE
from analysis.kv_openhands_replication import checked_packet
from analysis.kv_stock_decode_repeat import SEAL as PANEL, STAGE


def inventory():
    groups = [g for g in read(CENSUS)["rows"] if g["layout"] == "append"]
    counts = Counter()
    for g in groups:
        counts.update(g["candidates"]["2048-first"]["counts"])
    dual = [a for g in groups for a in g["dual_rows"]]
    assert len(dual) == counts["dual"]
    used = {r["tag"] for f in FRAMES for r in read(f)["rows"]}
    used.update(r["issue"] for f in (SEAL, PANEL) for r in read(f)["rows"])
    by_issue = defaultdict(list)
    for r in dual:
        if (
            r["issue"] not in used
            and r["N"] <= LIMIT
            and abs(r["worker_prefix"][0] - r["worker_prefix"][1]) <= 512
        ):
            by_issue[r["issue"]].append(r)
    opportunities = []
    for issue, rows in sorted(by_issue.items()):
        turns = {m["record"]: m["turns"] for m, _ in load(issue)}
        for r in rows:
            origins = [worker[0] for worker in r["origin_and_prior_by_worker"]]
            if any(turns[src][turn][2] + N > LIMIT for src, turn in origins):
                continue
            opportunities.append(
                dict(
                    issue=issue,
                    repo=issue.rsplit("-", 1)[0],
                    source_row=r["source_row"],
                    turn=r["turn"],
                    prefix_gap=abs(r["worker_prefix"][0] - r["worker_prefix"][1]),
                    wait_gap_ms=r["gap_ms"],
                    tool=r["tool"],
                )
            )
    assert len({(r["source_row"], r["turn"]) for r in opportunities}) == len(
        opportunities
    )
    screens = []
    for p in (256, 512):
        for q in (4, 20, None):
            kept = [
                r
                for r in opportunities
                if r["prefix_gap"] <= p and (q is None or abs(r["wait_gap_ms"]) <= q)
            ]
            screens.append(
                dict(
                    max_prefix_gap=p,
                    max_abs_wait_ms=q,
                    arrivals=len(kept),
                    issues=len({r["issue"] for r in kept}),
                    arrivals_by_repo=dict(
                        sorted(Counter(r["repo"] for r in kept).items())
                    ),
                )
            )
    expected = {
        (r["issue"], r["source_row"], r["turn"])
        for r in read(SEAL)["roster"]
        if r["eligible"]
        and r["issue"] not in used
        and abs(r["workers"][0]["prefix"] - r["workers"][1]["prefix"]) <= 512
    }
    assert expected == {
        (r["issue"], r["source_row"], r["turn"])
        for r in opportunities
        if abs(r["wait_gap_ms"]) <= 4
    }
    return dict(
        original_arrivals=sum(g["counts"]["arrivals"] for g in groups),
        candidate_span=N,
        any_ready=counts["ready"],
        distinct_dual=counts["dual"],
        ready_without_distinct_dual=counts["ready"] - counts["dual"],
        historical_length_limit=LIMIT,
        screens=screens,
        development_roster=opportunities,
    )


def missing_mode_routes():
    bank = archived_bank()
    bank.update(checked_packet(FILL_STAGE, FILL, with_timings=True))
    pending = []
    for r, old in zip(read(CHOICES)["rows"], read(ORIGINAL)["rows"], strict=True):
        assert r["issue"] == old["tag"]
        action = old["choices"]["replay"]["selective_history"]
        worker = action // 2
        if action % 2 == 0 and r["ids"][worker] not in bank:
            pending.append(
                dict(issue=r["issue"], worker=worker, route_id=r["ids"][worker])
            )
    comparison = compare()["selective_over_always_verify_same_worker"]
    assert len(pending) == comparison["missing"] and comparison["savings_ms"] is None
    return dict(
        **comparison,
        missing_mean_saving_for_full_mean_zero_ms=-comparison["observed_sum_ms"]
        / len(pending),
        unpriced=pending,
    )


def wait_breakpoints():
    timed = read(OUT / (STAGE + "-results.json"))["timed"]
    by_issue = defaultdict(list)
    for w in timed:
        by_issue[w["issue"]].append(w)
    result = []
    for issue, rs in by_issue.items():
        longer, shorter = sorted(rs, key=lambda r: -r["prefix"])
        assert len(rs) == 2 and longer["prefix"] > shorter["prefix"]
        # W_long - W_short above the service advantage favors the shorter-prefix worker.
        advantage = {
            m: shorter["median_ms"][m] - longer["median_ms"][m]
            for m in ("prefix", "verified")
        }
        result.append(
            dict(
                issue=issue,
                longer_prefix_worker=longer["worker"],
                shorter_prefix_worker=shorter["worker"],
                prefix_gap=longer["prefix"] - shorter["prefix"],
                break_even_extra_wait_on_longer_prefix_worker_ms=advantage,
            )
        )
    return result


if __name__ == "__main__":
    result = dict(
        inputs={
            f.name: digest(f)
            for f in (
                CENSUS,
                *FRAMES,
                SEAL,
                PANEL,
                CHOICES,
                ORIGINAL,
                FILL,
                OUT / (STAGE + "-results.json"),
            )
        },
        inventory=inventory(),
        fixed_placement_mode=missing_mode_routes(),
        retrospective_wait_breakpoints=wait_breakpoints(),
    )
    keep(OUT / "dec3-4-policy-audit.json", result)
    for r in result["inventory"]["screens"]:
        print(
            r["max_prefix_gap"],
            r["max_abs_wait_ms"],
            r["arrivals"],
            r["issues"],
            r["arrivals_by_repo"],
        )
    print(
        "Unpriced same-worker routes", len(result["fixed_placement_mode"]["unpriced"])
    )
    for row in result["retrospective_wait_breakpoints"]:
        print(row["issue"], row["break_even_extra_wait_on_longer_prefix_worker_ms"])
