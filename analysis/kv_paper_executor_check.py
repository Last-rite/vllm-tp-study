"""Audit the cross-workload paper table from a kv/executor results/kv directory."""

import argparse
import gzip
import json
import random
from collections import Counter, defaultdict
from hashlib import sha256
from math import isclose
from pathlib import Path
from statistics import mean, median

import numpy as np


def read(path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as stream:
            return json.load(stream)
    return json.loads(path.read_bytes())


def evaluation_issues(root, roster):
    earlier = set()
    for name in (
        "rereads",
        "natural-ordered-frame",
        "openhands-matched-prefix-service-design",
        "openhands-cumulative-prefix-design",
        "openhands-stock-decode-repeat-design",
        "openhands-full-prefix-precision-design",
    ):
        for row in read(root / "openhands_loops" / (name + ".json"))["rows"]:
            earlier.add(row.get("issue", row.get("tag")))
    earlier.update(
        r["issue"] for r in read(root / "openhands_loops/worker-local-opportunities.json")["selected"]
    )
    earlier.update(r["issue"] for r in read(root / "four_arm_scale/frame.json")["rows"])
    order = sorted(roster, key=lambda i: sha256(f"cross-domain-v1/openhands/{i}".encode()).digest())
    return set(roster) - earlier - set(order[: len(order) // 5])


def inclusion(issue_counts, take):
    """Probability of selecting one particular turn under the issue-first hash rule.

    At hash rank u, its sibling turns must all rank later and fewer than take
    other issues may have a turn ranked before u. The integrand is a polynomial
    of degree at most N-1, so Gauss-Legendre quadrature is exact up to rounding.
    """
    total = sum(issue_counts)
    if take == total:
        return {m: 1.0 for m in issue_counts}
    assert take <= len(issue_counts)
    nodes, weights = np.polynomial.legendre.leggauss((total + 1) // 2)
    x = (nodes + 1) / 2  # fraction of hash ranks later than this turn's rank
    probabilities = {}
    for m in set(issue_counts):
        others = issue_counts.copy()
        others.remove(m)
        count = np.zeros((take, len(x)))
        count[0] = 1
        for size in others:
            later = x**size
            count[1:] = count[1:] * later + count[:-1] * (1 - later)
            count[0] *= later
        probabilities[m] = float(weights @ (x ** (m - 1) * count.sum(axis=0)) / 2)
    assert isclose(sum(m * probabilities[m] for m in issue_counts), take)
    return probabilities


def openhands(root):
    long = root / "openhands_long"
    original = root / "openhands_fresh_cpu"
    prior = read(root / "openhands_final/panel.json")["rows"]
    d12 = read(original / "issue-denominators.json")
    d24 = read(long / "issue-denominators-24576.json")
    issues = evaluation_issues(root, d12)
    old_ids = {r["id"] for r in prior if r["issue"] in issues}
    common = sum(d12[i].get("admitted", 0) for i in issues)
    new = sum(d24[i].get("admitted", 0) for i in issues) - common
    panel = [r for r in read(long / "panel.json")["rows"] if "id" in r]
    assert not {r["id"] for r in panel} & {r["id"] for r in prior}
    raw = defaultdict(list)
    controls = []
    for job in read(long / "jobs.json")["jobs"]:
        if "limit" not in job:
            continue
        for card in (0, 1):
            for row in read(long / "raw" / f"service-{job['job']}-card-{card}.json")["rows"]:
                if card == 0:
                    controls.extend(q["passed"] for q in row["controls"].values())
                for action, times in row["ms"].items():
                    raw[job["limit"], row["id"], int(action)].extend(times)

    reported = read(long / "results.json")
    assert [sum(controls), len(controls)] == reported["controls_passed"]
    print(f"OpenHands forced-fresh controls {sum(controls)}/{len(controls)}")
    for cap, source in (
        (12288, original / "donor-decisions.json.gz"),
        (24576, long / "donor-decisions-24576.json.gz"),
    ):
        classes = defaultdict(Counter)
        for r in read(source):
            if r["issue"] not in issues or f"{r['record']}/{r['turn']}" in old_ids:
                continue
            a = next(o for o in r["options"] if o["native"] == r["native"])
            group = "common" if r["tokens"] <= 12288 else "new"
            if a["A_plus"] != a["B"]:
                direction = "-to-".join("verify" if a[k] % 2 else "ordinary" for k in ("A_plus", "B"))
                classes["changed/" + group + "/" + direction][r["issue"]] += 1
            fb = a["fallback"]
            guard = (
                2 * r["native"]
                if fb // 2 != r["native"] and r["prefixes"][r["native"]] - r["prefixes"][fb // 2] >= 2048
                else fb
            )
            for label, other in (("B!=F", fb), ("B!=G", guard)):
                if a["B"] != other:
                    classes[label + "/" + group][r["issue"]] += 1
        for group in ("common",) if cap == 12288 else ("common", "new"):
            old_n = common if group == "common" else new
            n = old_n - len(old_ids) if group == "common" else new
            for arm, label in (("A_plus", "changed"), ("F", "B!=F"), ("G", "B!=G")):
                uniform_total = corrected_total = 0.0
                issue_set = set()
                timed = differing = 0
                for cls, counts in classes.items():
                    if cls.split("/")[:2] != [label, group]:
                        continue
                    rows = [r for r in panel if r["limit"] == cap and cls in r["classes"]]
                    size = sum(counts.values())
                    prob = inclusion(list(counts.values()), len(rows))
                    for r in rows:

                        def service(k):
                            return mean(raw[cap, r["id"], r["actions"][k]])

                        delta = service(arm) - service("B")
                        uniform_total += delta * size / len(rows)
                        corrected_total += delta / prob[counts[r["issue"]]]
                        issue_set.add(r["issue"])
                    timed += len(rows)
                    differing += size
                ref = reported[f"{cap}/{group}"][arm + "->B"]
                assert (differing, timed, len(issue_set)) == (
                    ref["arrivals_differing"],
                    ref["timed"],
                    ref["issues"],
                )
                assert isclose(uniform_total / old_n, ref["saved_ms_per_admitted"], abs_tol=1e-10)
                print(
                    f"OpenHands {cap} {group:6} {arm:6} n={n} differ={differing} timed={timed} "
                    f"issues={len(issue_set)} original={uniform_total / old_n:.6f} audited={corrected_total / n:.6f}"
                )


def retail(root):
    p = root / "retail"
    panel = read(p / "panel.json")["rows"]
    denominator = read(p / "inputs.json")["requests"]
    for frame, jobs in (
        ("balanced", ["retail-0", "service-v2-0"]),
        ("sticky", ["service-v2-1", "service-v2-2"]),
    ):
        times = defaultdict(lambda: defaultdict(list))
        accepted = []
        for job in jobs:
            for card in (0, 1):
                for r in read(p / "raw" / f"{job}-card-{card}.json")["rows"]:
                    for action, obs in r["ms"].items():
                        times[r["i"]][int(action)].extend(obs)
                    if card == 0:
                        accepted.extend(q["accepted"] for q in r["quality"].values())
        # The source enumerates all requests in numeric (task, message) order.
        rows = sorted(
            (r for r in panel if r["frame"] == frame), key=lambda r: tuple(map(int, r["id"].split("/")))
        )
        natives = read(p / frame / "dynamo.json")["workers"]
        by_task = Counter()
        deltas = []
        changed = 0
        for i, row in zip(sorted(times), rows, strict=True):
            assert natives[i] == row["native"] and set(row["actions"].values()) <= set(times[i])

            def service(k):
                return mean(times[i][row["actions"][k]])

            deltas.append(service("A_plus") - service("B"))
            by_task[row["task"]] += deltas[-1]
            changed += row["actions"]["A_plus"] != row["actions"]["B"]
        gain = sum(deltas) / denominator
        reported = read(p / "results.json")[frame]["all"]["pairs"]["A_plus->B"]
        assert isclose(gain, reported["saved_ms_per_request"], abs_tol=1e-10)
        tasks = range(read(p / "inputs.json")["tasks"])
        rng = random.Random(f"{frame}/A_plus/B")
        boot = sorted(sum(by_task[rng.choice(tasks)] for _ in tasks) / denominator for _ in range(2000))
        assert all(
            isclose(x, y, abs_tol=1e-10) for x, y in zip((boot[50], boot[1949]), reported["ci95"])
        )
        print(
            f"Retail {frame}: n={denominator} eligible={len(rows)} changed={changed} "
            f"median_accepted={median(accepted)} saved={gain:.6f}"
        )


def breakdown(root):
    records = defaultdict(lambda: defaultdict(list))
    p = root / "breakdown"
    for card in (0, 1):
        for row in read(p / "raw" / f"breakdown-{card}.json")["rows"]:
            for path, rounds in row["rounds"].items():
                records[row["source"], row["id"]][path].extend(rounds)
    groups = defaultdict(list)
    for (source, _), paths in records.items():
        for path, verified in paths.items():
            if not path.startswith("verified-"):
                continue
            ordinary = paths[path.replace("verified-", "ordinary-")]
            assert len(verified) == len(ordinary) == 6
            groups[source].append(
                mean(r["upper"] for r in ordinary) - mean(r["upper"] for r in verified)
            )
    for group, pairs in sorted(groups.items()):
        reference = read(p / "results.json")["summary"][group]["attribution_ms_mean"]["upper_saved"]
        assert isclose(mean(pairs), reference)
        print(f"Upper-layer savings {group} pairs={len(pairs)} ms={mean(pairs):.3f}")


def coverage_and_receipts(root):
    for cap in (12288, 24576):
        p = root / "mini_swe"
        d = read(p / f"issue-denominators-{cap}.json")
        print(
            f"mini-SWE-agent {cap}: issues={len(d)} arrivals={sum(r['arrivals'] for r in d.values())} "
            f"admitted={sum(r.get('admitted', 0) for r in d.values())} "
            f"eligible={len(read(p / f'donor-decisions-{cap}.json.gz'))}"
        )
    receipts = [root / "cross_domain_calibration/allocation.json", root / "breakdown/raw/receipt.json"]
    for suite in ("openhands_long", "retail"):
        receipts.extend((root / suite / "raw").glob("*-allocation.json"))
    jobs = [read(path) for path in receipts]
    assert all(r["complete"] and r["inputs_unchanged"] for r in jobs)
    assert len({r["accounting"][0] for r in jobs}) == len(jobs)
    print(f"Completed allocations={len(jobs)}, receipt sum={sum(r['su'] for r in jobs):.3f} SU")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    root = parser.parse_args().results
    openhands(root)
    retail(root)
    breakdown(root)
    coverage_and_receipts(root)
