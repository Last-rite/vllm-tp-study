"""Check repository separation, timing provenance, and the relationship of the two numerical verifiers."""

from collections import defaultdict
from analysis.kv_cache_residency import read, digest
from analysis.kv_overnight_screen import OUT as OLD, atomic_json, private_rows
from analysis.kv_recurrence_inputs import token_hash
from analysis.kv_trust_inputs import (
    OUT,
    SOURCES,
    GATE,
    STREAM,
    PREVIOUS,
    exclusions_full,
)
from analysis.kv_trust_screen import read_measurements, FRAME, PRIOR, COUNT, TARGET
from analysis.kv_trust_choices import LOCK
from analysis.kv_trust_results import timing_bank


def main():
    frame = private_rows(FRAME)
    locked = private_rows(LOCK)
    repos, hashes, units = exclusions_full()
    earlier = {
        p.stem.removeprefix("natural-tool-segment-")
        for p in OLD.glob("natural-tool-segment-*.json")
    }
    earlier.update(j["tag"] for j in read(PREVIOUS / "natural-roster.json")["rows"])
    tags = {r["tag"] for r in read(SOURCES)["rows"]}
    assert len(tags) == 24 and not (earlier & tags)
    development = set(read(GATE)["repositories"])
    test = {r["repo"] for r in locked["rows"]}
    assert not (test & repos) and not (test & development)
    needed = defaultdict(set)
    owners = {}
    n = 0
    for r in locked["rows"]:
        assert r["unit"] not in units and r["target"] not in hashes
        for d in r["ds"]:
            if not d:
                continue
            assert not {d["origin"], d["last"]} & hashes
            assert d["origin_ix"] < d["prior_ix"] < r["ordinal"]
            assert d["state"] not in owners or owners[d["state"]] == r["repo"]
            owners[d["state"]] = r["repo"]
            needed[r["tag"]].update([d["origin"], d["last"], r["target"]])
            n += 1
    count = 0
    for tag, ids in needed.items():
        f = STREAM / (tag + ".json.gz")
        assert frame["packets"][tag] == digest(f)
        packet = private_rows(f)
        for h in ids:
            assert token_hash(packet["views"][h]["tokens"]) == h
        count += len(ids)
    sample = read(PRIOR)["random_states"]
    assert len(sample) == len({owners[k] for k in sample}) == 48
    ct = read_measurements(TARGET, COUNT)
    b = timing_bank()
    diffs = []
    for k in sorted(set(b) & set(ct)):
        v = b[k]
        diffs.append(
            dict(
                id=k,
                reference_accepted=ct[k],
                upper_accepted=v["n"] - v["failed"]["upper"],
                optimized_accepted=v["n"] - v["failed"]["anchor"],
            )
        )
    atomic_json(
        OUT / "audit.json",
        dict(
            eligible_repositories=len(test),
            gate_fit_repositories=len(development),
            overlap=sorted(test & repos),
            new_segments=len(tags),
            unique_checked_prompt_hashes_per_segment=count,
            completed_history_checks=n,
            eligible_unique_states=len(owners),
            random_independent_repos=len(sample),
            ceiling_reference_vs_optimized_count_difference=max(
                (abs(r["reference_accepted"] - r["optimized_accepted"]) for r in diffs),
                default=0,
            ),
            count_and_service_overlap=diffs,
            primary_results=digest(OUT / "service-results.json"),
        ),
    )
    print(
        "Verified split, chronology and",
        count,
        "prompt hashes;",
        len(diffs),
        "cross-harness controls.",
    )


if __name__ == "__main__":
    main()
