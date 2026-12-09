"""Stratify the archived paired GPU measurements without refitting the router."""

from collections import defaultdict
import gzip
import json
from pathlib import Path
from statistics import mean, stdev
from math import sqrt
from scipy.stats import t
from trace_input import groups as trace_groups

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / "results/kv"


def load(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else open(path) as f:
        return json.load(f)


coverage = load(DATA / "openhands_fresh_cpu/coverage.json")
excluded = set(coverage["excluded_issues"])
counts = load(DATA / "openhands_fresh_cpu/issue-denominators.json")
decisions = load(DATA / "openhands_fresh_cpu/donor-decisions.json.gz")
times = load(DATA / "openhands_final/timing.json")["rows"]
attempts = defaultdict(set)
for group in trace_groups():
    for e in group["clock"]:
        attempts[e["issue"]].add(e["record"])


def band(issue):
    n = len(attempts[issue])
    assert n in (1, 2, 8, 9, 10)
    return "8-10" if n >= 8 else str(n)


groups = {}
for name in ("1", "2", "8-10"):
    admitted = sum(
        v.get("admitted", 0)
        for issue, v in counts.items()
        if issue not in excluded and band(issue) == name
    )
    eligible = [
        r for r in decisions if r["issue"] not in excluded and band(r["issue"]) == name
    ]
    shared, other = [], []
    for r in eligible:
        o = next(o for o in r["options"] if o["native"] == r["native"])
        if o["A_plus"] // 2 == o["B"] // 2:
            continue
        (shared if sum(r["donors"]) == 1 else other).append(r)
    measured = [r for r in times if band(r["issue"]) == name]
    draws = [
        r["comparisons"]["A_plus"]["saving"]
        for r in measured
        if r["stratum"] == "shared_move"
    ]
    census = [
        r["comparisons"]["A_plus"]["saving"]
        for r in measured
        if r["stratum"] == "other_donor"
    ]
    assert len(census) == len(other)
    total = sum(census) + (len(shared) * mean(draws) if shared else 0)
    half = (
        (
            len(shared)
            / admitted
            * t.ppf(0.975, len(draws) - 1)
            * stdev(draws)
            / sqrt(len(draws))
            * sqrt(1 - len(draws) / len(shared))
        )
        if len(draws) > 1
        else 0
    )
    groups[name] = dict(
        admitted=admitted,
        eligible=len(eligible),
        moves=len(shared) + len(other),
        shared_population=len(shared),
        shared_timed=len(draws),
        donor_switch_census=len(census),
        saved_ms_per_admitted=total / admitted,
        conditional_sampling95_ms=[total / admitted - half, total / admitted + half],
    )

queue = {}
for margin in (0, 10, 25, 50, 75, 100):
    # Positive denotes the counterfactual move beating native ordinary.
    moves = [
        r["comparisons"]["A_plus"]["saving"]
        for r in times
        if r["stratum"] == "shared_move"
    ]
    stays = [
        -r["comparisons"]["fallback"]["saving"] for r in times if r["stratum"] == "stay"
    ]
    queue[margin] = dict(
        shared_moves_still_profitable=sum(g > margin for g in moves),
        of=len(moves),
        protected_stays_where_moving_wins=sum(g > margin for g in stays),
        of_stays=len(stays),
    )
out = dict(recorded_attempts=groups, extra_wait_at_remote_ms=queue)
assert sum(v["admitted"] for v in groups.values()) == 41148
assert sum(v["shared_population"] for v in groups.values()) == 141
assert sum(v["shared_timed"] for v in groups.values()) == 24
assert sum(v["moves"] for v in groups.values()) == 147
(ROOT / "paired_evidence.json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
