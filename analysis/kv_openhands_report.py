"""Join two disjoint census partitions, check device receipts and reconstruct report numbers."""

from collections import Counter
import numpy as np
from analysis.kv_cache_residency import read, digest
from analysis.kv_openhands_hardware import STAGES as MOCK, FRAME, measured, OUT, LOCK
from analysis.kv_openhands_natural_measure import (
    STAGES as REAL,
    evidence,
    LOCK as REAL_LOCK,
)
from analysis.kv_openhands_natural import GATE
from analysis.kv_overnight_screen import PRIVATE, atomic_json, private_rows
from analysis.kv_recurrence_inputs import token_hash
from analysis.kv_openhands_replication import (
    STAGES as CONFIRM,
    LOCK as CONFIRM_LOCK,
    checked,
)


def main():
    data = read(OUT / "full-census.json")
    table = {}
    for lay in ("append", "tail4k"):
        parts = [r for r in data["rows"] if r["layout"] == lay]
        main = sum((Counter(r["counts"]) for r in parts), Counter())
        cs = [r["candidates"]["2048-first"] for r in parts]
        c = sum((Counter(e["counts"]) for e in cs), Counter())
        rows = [t for r in parts for t in r["dual_rows"]]
        gap = np.array([abs(t["gap_ms"]) for t in rows])
        p = np.array([abs(t["worker_prefix"][0] - t["worker_prefix"][1]) for t in rows])
        pool = sum((r["dual_rows"] for r in parts), [])
        near = [r for r, x, y in zip(pool, gap, p) if x <= 4 and y <= 2048]
        assert c["dual"] == len(rows) and main["arrivals"] == 114461
        table[lay] = dict(
            counts=dict(main),
            stage_counts=dict(c),
            ready_issues=sum(t["ready_issues"] for t in cs),
            dual_issues=len({r["issue"] for r in rows}),
            dual_repos=len({r["issue"].rsplit("-", 1)[0] for r in rows}),
            dual_by_tool=Counter(t["tool"] for t in rows),
            dual_cross_rollout_origins=sum(
                t["origin_and_prior_by_worker"][0][0][0]
                != t["origin_and_prior_by_worker"][1][0][0]
                for t in rows
            ),
            median_prefix_gap_tokens=float(np.median(p)),
            zero_prefix_dual=sum(max(r["worker_prefix"]) == 0 for r in rows),
            near_wait_and_prefix=len(near),
            near_issues=len({r["issue"] for r in near}),
            near_repos=len({r["issue"].rsplit("-", 1)[0] for r in near}),
        )
    seconds = 0
    proofs = {}
    routes = 0
    for stages, reader, cohort in [
        (MOCK, measured, read(FRAME)["rows"]),
        (REAL, evidence, read(GATE)["rows"]),
    ]:
        targets = {r["target"] for r in cohort}
        for name, (stage, seal, _) in stages.items():
            rows = reader(name)
            receipt = read(OUT / (stage + "-accounting.json"))
            assert receipt["state"] == "COMPLETED" and receipt["exit"] == "0:0"
            assert (
                receipt["files"]["inputs.sha256"]
                == digest(OUT / (stage + "-inputs.sha256"))
                == digest(PRIVATE / stage / "checksums")
            )
            packet = private_rows(PRIVATE / stage / "probe.json.gz")
            for x, y in zip(packet["cases"], read(seal)["rows"], strict=True):
                assert x["id"] == y["id"] and x["id"] in rows
                assert (
                    token_hash(x["origin"]["tokens"]) == y["origin"]
                    and token_hash(x["target"]["tokens"]) == y["target"]
                )
                assert (
                    x["origin"]["tokens"][
                        x["origin"]["start"] : x["origin"]["start"] + 2048
                    ]
                    == x["target"]["tokens"][
                        x["target"]["start"] : x["target"]["start"] + 2048
                    ]
                )
                if name != "focal":
                    assert not targets & {y["origin"], y["target"]}
            seconds += receipt["gpu_seconds"]
            routes += len(rows)
            proofs[stage] = dict(
                job=receipt["job"], elapsed=receipt["gpu_seconds"], pairs=len(rows)
            )
    assert read(MOCK["focal"][1])["parent"] == digest(LOCK) and read(REAL["focal"][1])[
        "selection"
    ] == digest(REAL_LOCK)
    confirm_rows = read(CONFIRM_LOCK)["rows"]
    early_targets = {r["target"] for r in confirm_rows}
    assert len(confirm_rows) == 26 and not {r["tag"] for r in confirm_rows} & {
        r["tag"] for r in read(REAL_LOCK)["rows"]
    }
    for key, (stage, seal, _) in CONFIRM.items():
        plan = read(seal)
        if not plan["rows"]:
            continue
        returned = checked(key)
        rec = read(OUT / (stage + "-accounting.json"))
        assert rec["state"] == "COMPLETED" and rec["exit"] == "0:0"
        if key == "prior":
            assert not early_targets & {
                r[k] for r in plan["rows"] for k in ("origin", "target")
            }
        else:
            assert plan["choices"] == digest(CONFIRM_LOCK)
        seconds += rec["gpu_seconds"]
        routes += len(returned)
        proofs[stage] = dict(
            job=rec["job"], elapsed=rec["gpu_seconds"], pairs=len(returned)
        )
    assert len({v["job"] for v in proofs.values()}) == len(proofs)
    atomic_json(
        OUT / "audit.json",
        dict(
            workload=table,
            receipts=proofs,
            allocated_H100_seconds=seconds,
            prior_and_focal_donor_pairs=routes,
            controlled_choice=digest(LOCK),
            recorded_choice=digest(REAL_LOCK),
            issue_replication_choice=digest(CONFIRM_LOCK),
        ),
    )


if __name__ == "__main__":
    main()
