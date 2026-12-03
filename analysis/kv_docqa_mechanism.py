"""Describe the inputs reaching the frozen marginal-history veto."""

from collections import defaultdict, Counter
import numpy as np
from analysis.kv_four_arm_pilot import ordinary_features
from analysis.kv_joint_finish import choose
from analysis.kv_scale_frame import PILOT
from statistics import median
from analysis.kv_docqa_inputs import PUB
from analysis.kv_cache_residency import read, digest
from analysis.kv_long_agent_external import keep


def main():
    f = read(PUB / "frame.json")["rows"]
    decisions = read(PUB / "decisions.json")["rows"]
    past = {
        (r["i"], r["n"]): r
        for c in read(PUB / "past-raw.json")["cards"]
        for r in c["rows"]
    }
    groups = defaultdict(list)
    for e in decisions:
        if not e["marginal"]:
            continue
        i = e["i"]
        n = e["n"]
        r = f[i]
        w = e["choices"]["B"] // 2
        assert e["choices"]["B"] % 2 == 1
        p = r["sizes"][str(n)]["workers"][w][1]
        if p is not None:
            assert p < i
            rate = past[p, n]["failed"] / n
        else:
            rate = None
        actual = (
            past[i, n]["failed"] / n
            if (i, n) in past and past[i, n]["w"] == w
            else None
        )
        groups[(e["source"], n, e["choices"]["B"] != e["choices"]["C"])].append(
            dict(i=i, rate=rate, actual=actual, prefix=r["pre"][w])
        )
    # Post-hoc simpler control. This policy can see the existence of a qualified
    # observation, but cannot read its numerical failed fraction.
    beta = read(PILOT / "decisions.json")["ordinary_beta"]
    native = read(PUB / "upstream.json")["workers"]
    audits = defaultdict(Counter)
    for e in decisions:
        r = f[e["i"]]
        n = e["n"]
        j = e["choices"]["B"] // 2
        action = e["choices"]["B"]
        p = r["sizes"][str(n)]["workers"][j][1]
        if e["marginal"] and p is not None and past[p, n].get("control", True):
            gap = float(
                np.dot(
                    beta,
                    np.subtract(
                        ordinary_features(r["length"], r["pre"][1]),
                        ordinary_features(r["length"], r["pre"][0]),
                    ),
                )
            )
            action = choose(gap, [None, None], native[r["i"]])
        group = audits[f"{r['source']}/{n}"]
        group["requests"] += 1
        group["changed_from_B"] += int(action != e["choices"]["B"])
        group["equal_to_C"] += int(action == e["choices"]["C"])
    keep(
        PUB / "presence-ablation.json",
        dict(post_hoc=True, rows={k: dict(v) for k, v in audits.items()}),
    )
    summary = {}
    for (src, n, veto), vs in groups.items():
        scored = [x for x in vs if x["rate"] is not None]
        actual = [x for x in vs if x["actual"] is not None]
        summary[f"{src}/{n}/" + ("veto" if veto else "keep")] = dict(
            turns=len(vs),
            with_feedback=len(scored),
            previous_median_failed_fraction=median(x["rate"] for x in scored)
            if scored
            else None,
            independently_measured_current=len(actual),
            current_median_failed_fraction=median(x["actual"] for x in actual)
            if actual
            else None,
        )
    keep(
        PUB / "mechanism.json",
        dict(decisions=digest(PUB / "decisions.json"), summary=summary),
    )


if __name__ == "__main__":
    main()
