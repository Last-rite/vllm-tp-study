"""Lock metadata, always-history and gated actions before acquiring any focal labels."""

import argparse
from collections import defaultdict, Counter
from itertools import product
import numpy as np
from analysis.kv_joint_finish import CAL, FIT, FIT_MS, GRID, choose
from analysis.kv_joint_finish_breakpoints import breakpoint
from analysis.kv_cache_residency import read, digest
from analysis.kv_overnight_screen import atomic_json, private_rows, fingerprint, PRIVATE
from analysis.kv_trust_inputs import OUT, STREAM
from analysis.kv_trust_screen import (
    FRAME,
    PRIOR,
    PAST,
    COUNT,
    TIME,
    TARGET,
    SERVICE,
    read_measurements,
    save_packet,
    submit,
    collect,
    keep,
    prioritization,
)
from analysis.kv_recurrence_score import predictions

LOCK = OUT / "choices.json.gz"
ARMS = ("metadata", "history", "gate", "fresh")


def choices(ds, gap, parity):
    acts = {}
    for a in ARMS:
        possible = []
        for d in ds:
            if d is None or a == "fresh":
                possible.append([None])
            elif a == "metadata" or (a == "gate" and not d["trust"]):
                possible.append([d["meta"]])
            elif "hist" in d:
                possible.append([d["hist"]])
            else:
                possible.append(d["extremes"])
        v = {choose(gap, x, parity) for x in product(*possible)}
        acts[a] = next(iter(v)) if len(v) == 1 else None
    return acts


def pair_key(d, target):
    return fingerprint(d["origin"], target)


def lock():
    past = read_measurements(PRIOR, PAST)
    fit = read(FIT_MS)
    models = read(FIT)["models"]
    cal = read(CAL)["fits"]
    design = read(PRIOR)
    assert design["frame"] == digest(FRAME)
    by = defaultdict(list)
    for r in private_rows(FRAME)["rows"]:
        by[r["tag"]].append(r)
    rand = set(design["random_states"])
    states = {}
    rows = []
    near = {}
    diag = {}
    for tag, group in by.items():
        views = private_rows(STREAM / (tag + ".json.gz"))["views"]
        cache = {}
        for r in group:
            obs = (("observed", r["gap"]), *((str(g), g) for g in GRID))
            for d in r["ds"]:
                if not d or d["prior"] not in past:
                    continue
                k = d["state"]
                n = r["size"] - 32
                if k not in cache:
                    count = past[d["prior"]]
                    y = predictions(
                        r,
                        d["origin"],
                        d["last"],
                        r["target"],
                        count,
                        views,
                        models,
                        cal,
                    )
                    fractions = {
                        a: float(np.clip(y[a], 0, n / 4096))
                        for a in ("metadata", "history")
                    }
                    h = fit["offset"] + fit["slope"] * fractions["history"]
                    assert (
                        abs(
                            d["meta"]
                            - fit["offset"]
                            - fit["slope"] * fractions["metadata"]
                        )
                        < 1e-8
                    )
                    cache[k] = dict(hist=h, fractions=fractions, past=count)
                d.update(cache[k])
                states[k] = dict(
                    id=k,
                    rank=r["ds"].index(d),
                    repo=r["repo"],
                    tag=tag,
                    origin=d["origin"],
                    previous=d["last"],
                    target=r["target"],
                    n=n,
                    similarity=d["sim"],
                    trust=d["trust"],
                    past=d["past"],
                    pred=d["fractions"],
                )
            r["actions"] = {
                name: choices(r["ds"], g, r["ordinal"] % 2) for name, g in obs
            }
            complete = all(not d or "hist" in d for d in r["ds"])
            for d in r["ds"]:
                if (
                    not d
                    or "past" not in d
                    or abs(d["past"] / 4096 - d["fractions"]["metadata"]) < 0.05
                ):
                    continue
                k = d["state"]
                diag[k] = states[k]
                if not complete:
                    continue
                bp = [
                    breakpoint([x[h] if x else None for x in r["ds"]])
                    for h in ("meta", "hist")
                ]
                for name, g in obs:
                    a = r["actions"][name]
                    if (
                        a["metadata"] != a["history"]
                        and min(abs(g - v) for v in bp) <= 4
                    ):
                        near[k] = states[k]
                        break
            rows.append(r)
    assert rand <= states.keys()

    def sampled(group, salt):
        byrepo = defaultdict(list)
        for k, x in group.items():
            byrepo[x["repo"]].append(k)
        return [
            min(byrepo[repo], key=lambda k: fingerprint(salt, k))
            for repo in sorted(byrepo, key=lambda r: fingerprint(salt + "-family", r))[
                :48
            ]
        ]

    strata = {"random": sorted(rand), "near": sampled(near, "trust-near-target")}
    strata["diagnostic"] = (
        sampled(diag, "trust-large-target") if len(strata["near"]) < 48 else []
    )
    chosen = set().union(*[set(v) for v in strata.values()])
    atomic_json(
        LOCK,
        dict(
            frame=digest(FRAME),
            past=digest(PRIOR),
            prior_raw=digest(OUT / (PAST + "-raw.json")) if past else None,
            rows=rows,
            states=states,
            strata=strata,
        ),
    )
    labels = {}
    for k in sorted(chosen):
        s = states[k]
        target = s["target"]
        pid = pair_key(s, target)
        labels[pid] = dict(
            prior=pid, tag=s["tag"], origin=s["origin"], last=target, length=s["n"]
        )
    keep(TARGET, dict(choices=digest(LOCK), rows=list(labels.values()), strata=strata))
    save_packet(
        COUNT, TARGET, list(labels.values()), True, stream=STREAM, publication=OUT
    )

    groups = defaultdict(list)
    for r in rows:
        best = 4
        for name, a in r["actions"].items():
            vals = [a[k] for k in ARMS[:3]]
            if None in vals:
                continue
            if len(set(vals)) > 1:
                best = min(best, 0 if name == "observed" else 1)
            elif vals[0] != a["fresh"]:
                best = min(best, 2 if name == "observed" else 3)
        if best < 4:
            groups[best].append(r)
    selected = []
    seen = set()
    repos = set()
    pairs = {}
    for priority in sorted(groups):
        order = list(prioritization(groups[priority], "trust-target-time"))
        for distinct in (True, False):
            for r in order:
                if (
                    len(seen) >= 8
                    or r["target"] in seen
                    or (distinct and r["repo"] in repos)
                ):
                    continue
                seen.add(r["target"])
                repos.add(r["repo"])
                selected.append([r["id"], priority])
                for d in r["ds"]:
                    if d:
                        k = pair_key(d, r["target"])
                        pairs[k] = dict(
                            id=k,
                            tag=r["tag"],
                            origin=d["origin"],
                            target=r["target"],
                            length=r["size"] - 32,
                        )
    keep(
        SERVICE,
        dict(choices=digest(LOCK), requests=selected, rows=list(pairs.values())),
    )
    save_packet(
        TIME, SERVICE, list(pairs.values()), False, stream=STREAM, publication=OUT
    )
    print(
        "strata",
        {k: len(v) for k, v in strata.items()},
        "distinct count pairs",
        len(labels),
        "timing requests/pairs",
        len(selected),
        len(pairs),
    )
    print(
        "observed choices",
        Counter(tuple(r["actions"]["observed"][a] for a in ARMS) for r in rows),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "action", choices=("lock", "counts", "get-counts", "timing", "get-timing")
    )
    a = p.parse_args().action
    if a == "lock":
        lock()
    else:
        stage, seal, filename = (
            (COUNT, TARGET, "prior.json")
            if "counts" in a
            else (TIME, SERVICE, "anchor.json")
        )
        if read(seal)["rows"]:
            if a.startswith("get-"):
                collect(PRIVATE / stage, stage, seal, filename, publication=OUT)
            else:
                submit(PRIVATE / stage, stage, 5, publication=OUT)
