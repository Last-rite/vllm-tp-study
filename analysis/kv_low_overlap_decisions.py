"""Lock original-wait choices before measuring focal costs; quantify how close a prior was."""

import argparse
from collections import defaultdict
from functools import lru_cache
import numpy as np
from analysis.kv_cache_residency import digest, read
from analysis.kv_overnight_screen import private_rows, atomic_json
from analysis.kv_recurrence_score import predictions
from analysis.kv_joint_finish import choose, FIT, CAL, FIT_MS
from analysis.kv_trust_screen import read_measurements, prioritization
from analysis.kv_trust_choices import choices, pair_key
from analysis.kv_trust_results import identical_rules
from analysis.kv_long_agent_external import keep
from analysis.kv_low_overlap_sources import OUT, STREAM
from analysis.kv_low_overlap_archive import timed_pairs
from analysis.kv_low_overlap_screen import (
    FRAME,
    PRIOR,
    PAST,
    TIME,
    SERVICE,
    DECISIONS,
    LOADS,
    COHORTS,
    save_packet,
    collect_or_submit,
)


def differing_range(n, changes):
    """A single donor's verified choice is monotone in its integer prior count."""
    lo = changes(0)
    hi = changes(n)
    if lo == hi:
        return [0, n] if lo else None
    left, right = 0, n
    while right - left > 1:
        mid = (left + right) // 2
        if changes(mid) == lo:
            left = mid
        else:
            right = mid
    assert changes(left) == lo and changes(right) == hi
    return [0, left] if lo else [right, n]


def distance(count, interval):
    a, b = interval
    return max(0, a - count, count - b)


def lock():
    design = read(PRIOR)
    assert design["frame"] == digest(FRAME)
    accepted = design["archived"] | read_measurements(PRIOR, PAST)
    source = private_rows(FRAME)
    models = read(FIT)["models"]
    cal = read(CAL)["fits"]
    fit = read(FIT_MS)
    by = defaultdict(list)
    for r in source["rows"]:
        by[r["tag"]].append(r)
    out = []
    for tag, rs in by.items():
        views = private_rows(STREAM / (tag + ".json.gz"))["views"]

        # Integer search across the calibrated forecast reuses the same features and count on repeated states.
        @lru_cache(maxsize=16384)
        def gain(o, p, z, size, c):
            frac = predictions({"size": size}, o, p, z, c, views, models, cal)[
                "history"
            ]
            return float(
                fit["offset"] + fit["slope"] * np.clip(frac, 0, (size - 32) / 4096)
            )

        for r in rs:
            for d in r["ds"]:
                if d and d["prior"] in accepted:
                    c = accepted[d["prior"]]
                    d["past"] = c
                    d["hist"] = gain(d["origin"], d["last"], r["target"], r["size"], c)
                    assert (
                        min(d["extremes"]) - 1e-9
                        <= d["hist"]
                        <= max(d["extremes"]) + 1e-9
                    )
            parity = r["ordinal"] % 2
            gap = r["gap"]
            a = choices(r["ds"], gap, parity)
            r["actions"] = a
            if None not in (a["gate"], a["history"]):
                r["changed"] = a["gate"] != a["history"]
            elif identical_rules(r["ds"], "gate", "history"):
                r["changed"] = False
            else:
                r["changed"] = None
            ranks = [w for w, d in enumerate(r["ds"]) if d]
            if len(ranks) == 1:
                w = ranks[0]
                d = r["ds"][w]
                n = r["size"] - 32
                assert not d["trust"] and a["gate"] is not None

                def different(c):
                    g = [None, None]
                    g[w] = gain(d["origin"], d["last"], r["target"], r["size"], c)
                    return choose(gap, g, parity) != a["gate"]

                interval = differing_range(n, different)
                assert interval is not None
                r["different_counts"] = interval
                if "past" in d:
                    r["distance_rows"] = distance(d["past"], interval)
                    assert (r["distance_rows"] == 0) == r["changed"]
            out.append(r)
        gain.cache_clear()
    atomic_json(
        DECISIONS,
        dict(
            frame=digest(FRAME),
            priors=digest(PRIOR),
            prior_raw=digest(OUT / (PAST + "-raw.json")) if design["rows"] else None,
            rows=out,
        ),
    )
    bank = timed_pairs()
    new = {}
    already = set()
    changed = [r for r in out if r["changed"]]
    for load in LOADS:
        for cohort in COHORTS:
            for r in prioritization(
                [r for r in changed if r["load"] == load and r["cohort"] == cohort],
                "low-overlap-service-v1",
            ):
                needed = {}
                for d in r["ds"]:
                    if not d:
                        continue
                    k = pair_key(d, r["target"])
                    if k in bank:
                        assert bank[k]["n"] == r["size"] - 32
                        already.add(k)
                    elif k not in new:
                        needed[k] = dict(
                            id=k,
                            tag=r["tag"],
                            origin=d["origin"],
                            target=r["target"],
                            length=r["size"] - 32,
                        )
                if len(new) + len(needed) <= 16:
                    new.update(needed)
    cases = list(new.values())
    keep(
        SERVICE,
        dict(choices=digest(DECISIONS), previously_timed=sorted(already), rows=cases),
    )
    save_packet(TIME, SERVICE, cases, False, stream=STREAM, publication=OUT)
    print(
        "changed appearances across separate replays",
        len(changed),
        "unresolved",
        sum(r["changed"] is None for r in out),
        "new donor/target timings",
        len(cases),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("lock", "submit", "collect"))
    a = p.parse_args().action
    if a == "lock":
        lock()
    else:
        collect_or_submit(TIME, SERVICE, "anchor.json", a)
