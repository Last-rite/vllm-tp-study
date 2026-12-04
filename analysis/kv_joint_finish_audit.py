"""Cross-check receipts, provenance and attribution for the paired H100 finish-time experiment."""

from collections import Counter
from analysis.kv_cache_residency import digest, read
from analysis.kv_joint_finish import FIT_MS, OUT, PAST, PRIOR
from analysis.kv_joint_finish_lock import STAGE
from analysis.kv_joint_finish_grid import GRIDLOCK, EXTRA, TIME, SEAL, original_past
from analysis.kv_joint_finish_breakpoints import banks
from analysis.kv_overnight_screen import atomic_json, private_rows, fingerprint


def main():
    specs = [PAST, STAGE, EXTRA, TIME]
    resources = {}
    for name in specs:
        rc = read(OUT / (name + "-accounting.json"))
        sub = read(OUT / (name + "-submission.json"))
        assert (
            rc["state"] == "COMPLETED"
            and rc["exit"] == "0:0"
            and sub["job"] == rc["job"]
            and sub["request_gpus"] == 1
        )
        for filename, key in [
            ("raw.json", "raw.json"),
            ("inputs.sha256", "inputs.sha256"),
        ]:
            assert digest(OUT / (name + "-" + filename)) == rc["files"][key]
        resources[name] = dict(job=rc["job"], gpu_seconds=rc["gpu_seconds"])
    bank = banks()
    flags = sum(x["n"] for x in bank.values())
    past = original_past()
    design = read(SEAL)
    raw = read(OUT / (EXTRA + "-raw.json"))
    assert digest(SEAL) == raw["design"]
    for r in raw["rows"]:
        past[r["id"]] = r["failed"]
    allrows = private_rows(GRIDLOCK)["rows"]
    bp = read(OUT / "breakpoints.json")
    fit = read(FIT_MS)
    examples = []
    for r in allrows:
        if not any(a != b for a, b, _ in r["grid"]):
            continue
        rec = dict(
            repo=r["repo"],
            id=r["id"],
            target=r["target"],
            gap_ms=r["waits"][1] - r["waits"][0],
            donors=[],
        )
        for i, d in enumerate(r["ds"]):
            if not d:
                continue
            raw = bank[fingerprint(d["origin"], r["target"])]
            n = r["size"] - 32
            rec["donors"].append(
                dict(
                    worker=i,
                    origin=d["origin"],
                    previous=d["last"],
                    prior_share=(n - past[d["prior"]]) / 4096,
                    meta_share=(r["m"][i] - fit["offset"]) / fit["slope"],
                    history_share=(r["h"][i] - fit["offset"]) / fit["slope"],
                    actual_anchor_share=(n - raw["failed"]["anchor"]) / 4096,
                )
            )
        examples.append(rec)
    for panel, values in bp["panels"].items():
        for g, cell in values.items():
            for k in (
                "history_over_metadata",
                "metadata_over_fresh",
                "history_over_fresh",
            ):
                assert cell["counts"].get(k + "_missing", 0) == 0, (g, panel, k)
        if panel == "natural":
            verify = sum(r["actual"][1] % 2 for r in allrows)
            assert verify == 3
    visits = len(allrows)
    n = read(OUT / "exposure.json")["source"]["arrivals"]
    quality = dict(
        pairs=len(bank),
        flags=flags,
        changed_flags=sum(r["flip"] for r in bank.values()),
        anchor_top1=sum(r["quality"]["anchor"]["same_top"] for r in bank.values()),
        forced_fresh_top1=sum(
            r["quality"]["anchor_fresh"]["same_top"] for r in bank.values()
        ),
    )
    group = {}
    for g, cell in bp["panels"]["natural"].items():
        by = Counter()
        for x in cell["decision_changes"]:
            by[x["repo"]] += x["ms"]
        total = cell["measured_sum_ms"]["history_over_metadata"]
        group[g] = dict(
            by_family_ms=dict(by),
            leave_one_contributing_family_out_ms={k: total - v for k, v in by.items()},
            per_original_arrival_microseconds=1000 * total / n,
        )
    out = dict(
        prior_measurements=len(read(PRIOR)["rows"]) + len(design["rows"]),
        resources=resources,
        gpu_seconds=sum(x["gpu_seconds"] for x in resources.values()),
        quality=quality,
        original=n,
        eligible=visits,
        grid_unique_disagreement_arrivals=len(examples),
        grid_independent_repositories=len({x["repo"] for x in examples}),
        decisions=examples,
        attribution=group,
        promotion=False,
        promotion_reason="No natural primary worker changes, and the controlled primary changes come from one repository.",
    )
    atomic_json(OUT / "audit.json", out)
    print("audited", out["gpu_seconds"], "H100-seconds;", quality, "; eligible", visits)


if __name__ == "__main__":
    main()
