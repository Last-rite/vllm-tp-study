"""Apply the prefix-aware hardware eligibility gate to genuine two-donor OpenHands arrivals."""

from collections import Counter, defaultdict
from itertools import zip_longest
from functools import lru_cache
from analysis.kv_cache_residency import digest, read
from analysis.kv_long_agent_external import keep
from analysis.kv_openhands_inputs import OUT, WORK, load
from analysis.kv_openhands_hardware import FRAME
from analysis.kv_overnight_screen import atomic_json, fingerprint
from analysis.kv_recurrence_inputs import token_hash

GATE = OUT / "natural-eligibility.json"
VIEWS = WORK / "natural-views"


@lru_cache(maxsize=4)
def lookup(issue):
    return {m["record"]: (m, ids) for m, ids in load(issue)}


def actual_view(issue, ref):
    record, turn = ref
    m, ids = lookup(issue)[record]
    end, _, lo, hi = m["turns"][turn]
    off = max(0, end - 4096)
    assert lo >= off and hi - lo >= 2080
    n = ids[off:end].tolist()
    return dict(tokens=n, start=lo - off, unit=token_hash(ids[lo : lo + 2048]))


def main():
    cen = read(OUT / "full-census.json")
    sampled = next(
        r for r in cen["rows"] if r["layout"] == "tail4k" and r["cohort"] == "extension"
    )
    excluded = {r["tag"] for r in read(FRAME)["rows"]}
    rows = defaultdict(list)
    counts = Counter()
    by = defaultdict(set)
    for r in sampled["dual_rows"]:
        issue = r["issue"]
        counts["dual"] += 1
        by["dual"].add(issue)
        if issue in excluded:
            continue
        counts["unexposed_issue"] += 1
        by["unexposed_issue"].add(issue)
        if max(r["worker_prefix"]):
            continue
        counts["zero_ordinary"] += 1
        by["zero_ordinary"].add(issue)
        target = actual_view(issue, (r["source_row"], r["turn"]))
        ds = [
            [actual_view(issue, v) for v in pair]
            for pair in r["origin_and_prior_by_worker"]
        ]
        vs = [target] + [v for pair in ds for v in pair]
        assert len({v["unit"] for v in vs}) == 1
        if any(len(v["tokens"]) != 4096 for v in vs):
            continue
        hashes = [token_hash(v["tokens"]) for v in vs]
        if hashes[0] in hashes[1:] or hashes[1] == hashes[3]:
            continue
        counts["hardware_eligible"] += 1
        by["hardware_eligible"].add(issue)
        k = fingerprint("openhands-natural-v1", issue, r["source_row"], r["turn"])
        pairs = [
            dict(
                origin=hashes[i],
                last=hashes[i + 1],
                prior=fingerprint(issue, hashes[i], hashes[i + 1]),
                length=2048,
            )
            for i in (1, 3)
        ]
        rows[issue].append(
            (
                k,
                dict(
                    tag=issue,
                    repo=issue.rsplit("-", 1)[0],
                    target=hashes[0],
                    ds=pairs,
                    source_row=r["source_row"],
                    turn=r["turn"],
                    gap=r["gap_ms"],
                    tool=r["tool"],
                ),
                dict(zip(hashes, vs)),
            )
        )
    grouped = defaultdict(list)
    for tag, x in rows.items():
        grouped[tag.rsplit("-", 1)[0]].append(min(x, key=lambda a: a[0]))
    for items in grouped.values():
        items.sort(key=lambda x: fingerprint("natural-issue-order", x[1]["tag"]))
    repos = sorted(grouped, key=lambda r: fingerprint("natural-repo-order", r))
    cases = [v for a in zip_longest(*(grouped[t] for t in repos)) for v in a if v]
    for _, r, vs in cases:
        atomic_json(VIEWS / (r["tag"] + ".json.gz"), dict(views=vs))
    keep(
        OUT / "natural-ordered-frame.json",
        dict(
            protocol=digest(OUT / "replication-protocol.md"),
            rows=[r for _, r, _ in cases],
        ),
    )
    roster = [r for _, r, _ in cases[:8]]
    assert {r["target"] for r in roster}.isdisjoint(
        d[k] for r in roster for d in r["ds"] for k in ("origin", "last")
    )
    keep(
        GATE,
        dict(
            census=digest(OUT / "full-census.json"),
            protocol=digest(OUT / "natural-gate.md"),
            arrivals=dict(counts),
            issues={a: len(v) for a, v in by.items()},
            eligible_repos=len(repos),
            proceed=len(roster) >= 6 and len(repos) >= 2,
            rows=roster,
        ),
    )
    print(
        "Natural hardware gate",
        len(rows),
        "issues",
        len(repos),
        "repositories",
        flush=True,
    )


if __name__ == "__main__":
    main()
