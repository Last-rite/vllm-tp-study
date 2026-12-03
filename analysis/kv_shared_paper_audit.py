"""Independently check study splits, device packet boundaries and measured artifacts."""

from analysis.kv_cache_residency import digest, read
from analysis.kv_overnight_screen import PRIVATE, atomic_json, private_rows
from analysis.kv_recurrence_inputs import token_hash
from analysis.kv_shared_papers import OUT, FRAME, DESIGN, STAGE, PANELS
from analysis.kv_shared_paper_hardware import stage_for
from analysis.kv_shared_paper_sample import SAMPLE, STAGES as REPLAY
from analysis.kv_shared_paper_confirm import CASES, STAGES as CONF


def main():
    dev, real, conf = (read(f)["rows"] for f in (FRAME, SAMPLE, CASES))
    cohorts = [{r["tag"] for r in rows} for rows in (dev, real, conf)]
    assert list(map(len, cohorts)) == [24, 96, 32] and sum(map(len, cohorts)) == len(
        set.union(*cohorts)
    )
    stages = (
        [(STAGE, DESIGN, "prior.json")]
        + [(*stage_for(p), "anchor.json") for p in PANELS]
        + list(REPLAY.values())
        + list(CONF.values())
    )
    jobs = set()
    seconds = timed_routes = prior_routes = 0
    prompt_pairs = {}
    for name, seal, out in stages:
        proof = read(OUT / (name + "-accounting.json"))
        data = read(OUT / (name + "-raw.json"))
        sub = read(OUT / (name + "-submission.json"))
        assert (
            data["design"] == digest(seal)
            and proof["state"] == "COMPLETED"
            and proof["exit"] == "0:0"
        )
        assert data["job"] == proof["job"] == sub["job"] and data["job"] not in jobs
        assert proof["files"]["raw.json"] == digest(OUT / (name + "-raw.json"))
        assert (
            proof["files"]["inputs.sha256"]
            == sub["checksums"]
            == digest(OUT / (name + "-inputs.sha256"))
        )
        root = PRIVATE / name
        assert digest(root / "checksums") == sub["checksums"]
        for entry in (root / "checksums").read_text().splitlines():
            sha, path = entry.split("  ", 1)
            if not path.startswith("model/"):
                assert digest(root / path) == sha
        packet = private_rows(root / "probe.json.gz")
        assert packet["design"] == digest(seal)
        hashes = set()
        for s, x, y in zip(
            read(seal)["rows"], packet["cases"], data["rows"], strict=True
        ):
            assert x["id"] == y["id"] == s.get("id", s.get("prior"))
            assert y["n"] == x["length"] == s["length"]
            n = y["n"]
            a, b = x["origin"], x["target"]
            assert (
                a["tokens"][a["start"] : a["start"] + n]
                == b["tokens"][b["start"] : b["start"] + n]
            )
            assert token_hash(a["tokens"]) == s["origin"] and token_hash(
                b["tokens"]
            ) == s.get("target", s.get("last"))
            hashes.update((token_hash(a["tokens"]), token_hash(b["tokens"])))
        prompt_pairs[name] = hashes
        if out == "anchor.json":
            timed_routes += len(data["rows"])
        else:
            prior_routes += len(data["rows"])
        seconds += proof["gpu_seconds"]
        jobs.add(data["job"])
    for name, rs in [
        (STAGE, dev),
        (REPLAY["prior"][0], real),
        (CONF["prior"][0], conf),
    ]:
        assert prompt_pairs[name].isdisjoint(r["target"] for r in rs)
    from analysis.kv_shared_paper_confirm import LOCK

    lock = read(LOCK)["rows"]
    assert len(lock) == 64 and all(
        r["choices"]["0"]["selective_history"] == r["choices"]["0"]["context_only"]
        for r in lock
    )
    assert timed_routes == 189 and len(jobs) == 12
    atomic_json(
        OUT / "audit.json",
        dict(
            disjoint_training_mechanism_training_replay_validation_families=list(
                map(len, cohorts)
            ),
            hardware_jobs=sorted(jobs),
            allocated_single_H100_seconds=seconds,
            verified_timed_donor_routes=timed_routes,
            paired_timing_repetitions=8 * timed_routes,
            count_only_device_observations=prior_routes,
            distinct_physical_timing_papers=24 + 12 + 32,
            independent_equal_wait_agreements=32,
            agreement_target_renderings=64,
        ),
    )


if __name__ == "__main__":
    main()
