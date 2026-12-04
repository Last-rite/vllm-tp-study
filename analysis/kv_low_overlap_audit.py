"""Cross-check the prior-only device inputs against the original dispatch chronology."""

from collections import Counter, defaultdict
import numpy as np
from analysis.kv_cache_residency import digest, read
from analysis.kv_overnight_screen import PRIVATE, atomic_json, fingerprint, private_rows
from analysis.kv_recurrence_inputs import token_hash
from analysis.kv_trust_inputs import GATE
from analysis.kv_low_overlap_sources import PROTOCOL, SOURCE, STREAM, OUT
from analysis.kv_low_overlap_screen import FRAME, PRIOR, PAST, setup


def main():
    source = read(SOURCE)
    jobs = source["rows"]
    tags = {j["tag"] for j in jobs}
    assert source["protocol"] == digest(PROTOCOL) and len(tags) == len(jobs) == 48
    assert set(Counter(j["shard"] for j in jobs).values()) == {4}
    assert not tags.intersection(source["excluded_segments"])
    banned, hashes, units, returning, _, cal, _, _ = setup()
    assert all(np.all(np.diff(a) >= 0) for a in cal["history"])
    f = private_rows(FRAME)
    segments = {s["tag"]: s for s in f["segments"]}
    all_repos = {
        r
        for s in segments.values()
        for vs in s["eligible_families"].values()
        for r in vs
    }
    fit_repos = set(read(GATE)["repositories"])
    assert not all_repos.intersection(banned | fit_repos) and set(segments) == tags
    group = defaultdict(list)
    for r in f["rows"]:
        group[r["tag"]].append(r)
    plan = read(PRIOR)
    assert plan["frame"] == digest(FRAME)
    staged = (
        private_rows(PRIVATE / PAST / "probe.json.gz")
        if plan["rows"]
        else {"design": digest(PRIOR), "cases": []}
    )
    assert staged["design"] == digest(PRIOR)
    staged_by_id = {}
    for x, y in zip(plan["rows"], staged["cases"], strict=True):
        assert set(y) == {"id", "length", "origin", "target"}
        assert y["id"] == x["prior"] and y["length"] == x["length"]
        assert (
            token_hash(y["origin"]["tokens"]) == x["origin"]
            and token_hash(y["target"]["tokens"]) == x["last"]
        )
        staged_by_id[y["id"]] = x
    enrolled = set(staged_by_id) | plan["archived"].keys()
    n = 0
    views_checked = set()
    for tag, rs in group.items():
        path = STREAM / (tag + ".json.gz")
        assert digest(path) == segments[tag]["packet"]
        p = private_rows(path)
        for r in rs:
            assert r["repo"] in all_repos and r["unit"] not in units
            assert r["cohort"] == ("returning" if r["repo"] in returning else "new")
            for d in r["ds"]:
                if not d:
                    continue
                assert d["origin_ix"] < d["prior_ix"] < r["ordinal"]
                fields = [
                    (d["origin_ix"], d["origin"]),
                    (d["prior_ix"], d["last"]),
                    (r["ordinal"], r["target"]),
                ]
                assert len({h for _, h in fields}) == 3
                for ix, h in fields:
                    rec = p["records"][p["orders"]["8"][ix]]
                    assert (
                        rec[3] == h
                        and rec[4] == r["unit"]
                        and rec[0].rsplit("-", 1)[0] == r["repo"]
                    )
                    assert h not in hashes
                    if (tag, h) not in views_checked:
                        assert token_hash(p["views"][h]["tokens"]) == h
                        views_checked.add((tag, h))
                assert d["prior"] == fingerprint(d["origin"], d["last"], r["size"] - 32)
                n += 1
    actual = {d["prior"] for r in f["rows"] for d in r["ds"] if d}
    assert enrolled <= actual and plan["all_priors"] == len(actual)
    atomic_json(
        OUT / "audit.json",
        dict(
            frame=digest(FRAME),
            sealed_priors=digest(PRIOR),
            source_segments=len(tags),
            earlier_segments_excluded=len(set(source["excluded_segments"])),
            eligible_families_across_loads=len(all_repos),
            forbidden_repositories=len(banned),
            gate_training_repository_overlap=len(all_repos & fit_repos),
            excluded_prompt_hashes=len(hashes),
            potential_donor_chronologies_checked=n,
            origin_prior_target_hashes_checked_within_segment=len(views_checked),
            staged_prior_pairs=len(staged_by_id),
            potential_pairs_without_history=len(actual - enrolled),
        ),
    )
    print(
        "Checked",
        n,
        "donor chronologies and",
        len(staged_by_id),
        "prior-only device inputs.",
    )


if __name__ == "__main__":
    main()
