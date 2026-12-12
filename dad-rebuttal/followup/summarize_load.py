"""Audit paired schedules and outcomes. Positive deltas mean lower latency under Joint."""

import argparse
import hashlib
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import numpy as np


def metrics(rows, oh):
    def t(a, b):
        return np.array([(r[a] - r[b]) / 1e6 for r in rows])

    ttft = t("received", "ready" if oh else "scheduled")
    begin, end = ("begin", "end") if oh else ("worker_start", "worker_end")
    answer = dict(
        n=len(rows),
        mean_ms=mean(ttft),
        p50_ms=np.percentile(ttft, 50),
        p95_ms=np.percentile(ttft, 95),
        p99_ms=np.percentile(ttft, 99),
        queue_ms=t(begin, "sent").mean(),
        service_ms=t(end, begin).mean(),
        verified=sum(bool(r["verified"]) for r in rows),
        eligible=sum(
            any(x is not None for x in r["donors"]) if oh else any(r["donors"])
            for r in rows
        ),
    )
    release = "ready" if oh else "scheduled"
    for label, stamp in (("ready_rps", release), ("dispatched_rps", "sent")):
        duration = max(r[stamp] for r in rows) - min(r[stamp] for r in rows)
        answer[label] = (len(rows) - 1) * 1e9 / duration if duration > 0 else None
    answer["completed_rps"] = (
        len(rows)
        * 1e9
        / (max(r["received"] for r in rows) - min(r["sent"] for r in rows))
    )
    if oh:
        answer.update(
            schedule_to_token_ms=t("received", "scheduled").mean(),
            dependency_ms=t("ready", "scheduled").mean(),
            router_and_release_ms=t("sent", "ready").mean(),
            moves=sum(r["worker"] != r["native"] for r in rows),
            evicted_before_run=sum(
                bool(r["action"] % 2) and not r["verified"] for r in rows
            ),
            remote_eligible=sum(r["donors"][1 - r["native"]] is not None for r in rows),
            combined_worker_busy_fraction=sum(r[end] - r[begin] for r in rows)
            / (2 * (max(r["received"] for r in rows) - min(r["sent"] for r in rows))),
        )
    return answer


def report(paths, simulation):
    locks = Path(__file__).with_name("locks")
    moderate = json.loads((locks / "moderate.json").read_text())
    manifest = (locks / "openhands.json").read_bytes()
    groups = json.loads(manifest)
    seen = set()
    pairs = []
    for path in paths:
        rec = json.loads(path.read_text())
        oh = "simulation" in rec
        sim = (
            rec["simulation"] if oh else all(w["uuid"] is None for w in rec["workers"])
        )
        if sim != simulation:
            raise ValueError("Use --cpu-fixture only for CPU results")
        assert len(rec["workers"]) == 2 and {w["rank"] for w in rec["workers"]} == {
            0,
            1,
        }
        if oh:
            cohort_rows = [g for g in groups if g["split"] == rec["cohort"]]
            assert rec["manifest_sha256"] == hashlib.sha256(manifest).hexdigest()
            expected = cohort_rows[rec["index"]]
        if oh and not sim:
            assert all(w["forced_fresh_and_pages_passed"] for w in rec["workers"])
        if not sim:
            assert (
                rec["job"]
                and len({w["uuid"] for w in rec["workers"] if w["uuid"]}) == 2
            )
        assert rec["finished"] if oh else not rec["skipped"]
        assert len(rec["blocks"]) == 4
        by = defaultdict(dict)
        for b in rec["blocks"]:
            rows = b["rows"]
            assert b["arm"] not in by[b["load"]]
            by[b["load"]][b["arm"]] = b
            if oh:
                assert (
                    b["group"] == expected["group"] and len(rows) == expected["turns"]
                )
                assert len({r["id"] for r in rows}) == len(rows)
                for r in rows:
                    assert (
                        r["scheduled"]
                        <= r["ready"]
                        <= r["sent"]
                        <= r["begin"]
                        <= r["end"]
                        <= r["received"]
                    )
                    if r["predecessor"] is not None:
                        assert rows[r["predecessor"]]["received"] <= r["ready"]
            else:
                assert rec["design"] == moderate[str(b["seed"])]["design"]
                assert (
                    b["requests"] == b["completed"] == len(rows) == 300
                    and not b["unfinished"]
                )
        assert set(by) == ({0.5, 0.9} if oh else {0.5, 0.75})
        for ld, arms in sorted(by.items()):
            assert set(arms) == {"local", "joint"}
            a, b = (arms[arm] for arm in ("local", "joint"))
            key = "id" if oh else "rid"
            assert [(r[key], r["scheduled"]) for r in a["rows"]] == [
                (r[key], r["scheduled"]) for r in b["rows"]
            ]
            cohort = rec["cohort"] if oh else "contract"
            unit = a["group"] if oh else a["seed"]
            assert unit == (b["group"] if oh else b["seed"]) and a["rate"] == b["rate"]
            uid = cohort, unit, ld
            if uid in seen:
                raise ValueError(f"Duplicate paired unit: {uid}")
            seen.add(uid)
            A, B = (metrics(x["rows"], oh) for x in (a, b))
            delta = {k: A[k] - B[k] for k in A if k.endswith("_ms")}
            agreement = (
                None
                if sim
                else mean(
                    float(x["token"] == y["token"])
                    for x, y in zip(a["rows"], b["rows"], strict=True)
                )
            )
            pairs.append(
                dict(
                    cohort=cohort,
                    unit=unit,
                    load=ld,
                    offered_rps=a["rate"],
                    local=A,
                    joint=B,
                    first_token_agreement=agreement,
                    local_minus_joint=delta,
                )
            )
    summary = []
    for cohort, ld in sorted(set((p["cohort"], p["load"]) for p in pairs)):
        group = [p for p in pairs if (p["cohort"], p["load"]) == (cohort, ld)]
        endpoints = {}
        for k in group[0]["local_minus_joint"]:
            ds = np.array([p["local_minus_joint"][k] for p in group])
            endpoints[k] = dict(
                mean=float(ds.mean()),
                positive=int((ds > 0).sum()),
                per_unit=ds.tolist(),
            )
        summary.append(
            dict(
                cohort=cohort,
                load=ld,
                paired_units=len(group),
                local_minus_joint=endpoints,
            )
        )
    return dict(simulation=simulation, paired_blocks=pairs, summary=summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", nargs="+", type=Path)
    p.add_argument("--cpu-fixture", action="store_true")
    a = p.parse_args()
    print(json.dumps(report(a.results, a.cpu_fixture), indent=2, allow_nan=False))
