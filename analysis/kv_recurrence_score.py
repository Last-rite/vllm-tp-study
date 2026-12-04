"""Lock causal policy choices first, then separately reveal held-out H100 acceptance flags."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import numpy as np
from analysis.kv_cache_residency import digest, read
from analysis.kv_natural_count_calibration import FIT
from analysis.kv_natural_tool_stream_inputs import ROOT as STREAM
from analysis.kv_online_context_policy import context
from analysis.kv_overnight_screen import (
    OUT as OLD,
    atomic_json,
    fingerprint,
    private_rows,
)
from analysis.kv_rag_attention_transport import ratios
from analysis.kv_rag_transfer_eval import meta, pred
from analysis.kv_recurrence_inputs import DESIGN, N, OUT, PACKET
from analysis.kv_recurrence_replay import PRIMARY, SEEDS, WIDTHS
from analysis.kv_long_agent_external import keep

LOCK = OUT / "choices.json.gz"
HARDWARE = OUT / "h100-roster.json"
CAL = OLD / "natural-calibrated-mode-decisions.json"
ARMS = ("metadata", "history", "carry")


class Masks:
    def __init__(self, tracks):
        self.units = {}
        self.proofs = {}
        for stage, design in [
            ("natural-path", "natural-tool-path"),
            ("natural-persistence", "natural-persistence"),
        ]:
            path = OLD / (stage + "-h100-scores.npz")
            proof = read(OLD / (stage + "-mask-concordance.json"))
            assert not proof["errors"] and proof["source"] == digest(path)
            self.proofs[stage] = proof["source"]
            with np.load(path) as data:
                for tag in read(OLD / (design + "-design.json"))["segments"]:
                    needed = [t for t in tracks if t["tag"] == tag]
                    if not needed:
                        continue
                    allids = private_rows(STREAM / (tag + ".json.gz"))["units"]
                    for t in needed:
                        unit = t["unit"]
                        lookup = {h: i for i, h in enumerate(allids[unit])}
                        self.units[unit] = (
                            lookup,
                            data[tag + "/" + unit],
                            t["size"] - 32,
                        )

    @lru_cache(maxsize=None)
    def accepted(self, unit, origin, completed):
        ix, arr, n = self.units[unit]
        assert origin != completed
        return int(
            np.unpackbits(
                arr[ix[completed], ix[origin]], bitorder="little", count=n
            ).sum()
        )


def paths():
    for width in WIDTHS:
        for seed in SEEDS:
            packet = private_rows(OUT / "paths" / f"{width}-{seed}.json.gz")
            assert packet["design"] == digest(DESIGN)
            yield from packet["cells"]


def key(row):
    track, origin, previous, target, *_ = row
    return fingerprint(track, origin, previous, target)


def predictions(track, origin, previous, target, history_count, views, models, cal):
    n = track["size"] - 32
    o, h, z = (views[q] for q in (origin, previous, target))
    e = dict(length=n, views=dict(A=o, B=o, A2=h, B2=h, Z=z))

    def prefix(v):
        return tuple(v["tokens"][: v["start"]])

    oc = context(prefix(z), prefix(o))
    pc = context(prefix(z), prefix(h))
    x = np.r_[
        meta(e)[0],
        np.log(ratios(e)[0]),
        oc,
        pc,
        np.log1p(
            [
                n,
                len(z["tokens"]),
                z["start"],
                len(o["tokens"]),
                o["start"],
                len(h["tokens"]),
                h["start"],
            ]
        ),
    ]
    frac = 1 - history_count / n
    raw = {
        a: n / N * (1 - float(np.clip(pred(models[a], v), 0, 1)))
        for a, v in [("metadata", x), ("history", np.r_[x, frac, frac * pc[0]])]
    }
    vals = {a: float(np.interp(v, *cal[a])) for a, v in raw.items()}
    vals["carry"] = history_count / N
    return vals


def lock():
    design = read(DESIGN)
    assert design["packet"] == digest(PACKET)
    d = private_rows(PACKET)
    tracks = d["tracks"]
    banks = Masks(tracks)
    models = read(FIT)["models"]
    cal = read(CAL)["fits"]
    rows = {}
    eligible = {}
    switches = set()
    for cell in paths():
        for obs in cell["opportunities"]:
            i, o, p, z, ix, prior_ix, pre, best = obs
            t = tracks[i]
            k = key(obs)
            assert prior_ix < ix and len({o, p, z}) == 3 and pre <= N - t["size"]
            if k not in rows:
                past = banks.accepted(t["unit"], o, p)
                vals = predictions(t, o, p, z, past, d["views"], models, cal)
                rows[k] = dict(
                    id=k,
                    track=i,
                    tag=t["tag"],
                    unit=t["unit"],
                    repo=t["repo"],
                    origin=o,
                    last=p,
                    target=z,
                    length=t["size"] - 32,
                    prior_accepted=past,
                    predicted=vals,
                    choices={a: int(v >= 0.2) for a, v in vals.items()},
                )
            r = rows[k]
            a = r["choices"]
            disagree = a["metadata"] != a["history"]
            if (
                cell["width"] == 4
                and cell["rate"] == 100
                and cell["reference"] == PRIMARY
            ):
                if disagree:
                    switches.add(r["repo"])
                if not best and (a["history"] or a["metadata"]):
                    eligible[k] = dict(
                        r, panel="disagreement" if disagree else "shared"
                    )
    atomic_json(
        LOCK,
        dict(
            design=digest(DESIGN),
            models=digest(FIT),
            calibration=digest(CAL),
            mask_sources=banks.proofs,
            rows=rows,
        ),
    )
    # One timing can be reused across different prior observations for the same current pair.
    chosen = []
    repos = set()
    pairs = set()
    for panel in ("disagreement", "shared"):
        pool = sorted(
            (r for r in eligible.values() if r["panel"] == panel),
            key=lambda r: fingerprint("recurrence-hardware-v1", r["id"]),
        )
        for novel in (True, False):
            for r in pool:
                pair = (r["origin"], r["target"])
                if len(chosen) == 12 or pair in pairs or (novel and r["repo"] in repos):
                    continue
                chosen.append(r)
                repos.add(r["repo"])
                pairs.add(pair)
    alt = {r["repo"] for r in eligible.values() if r["panel"] == "disagreement"}
    keep(
        HARDWARE,
        dict(
            choices_sha256=digest(LOCK),
            eligible_unshadowed=len(eligible),
            switch_repositories=sorted(switches),
            eligible_switch_repositories=sorted(alt),
            rows=chosen,
        ),
    )
    print(
        "locked",
        len(rows),
        "unique prospective states,",
        len(switches),
        "switch repositories,",
        len(alt),
        "with no ordinary alternative,",
        len(chosen),
        "hardware pairs",
        flush=True,
    )


def reveal():
    roster = read(HARDWARE)
    assert roster["choices_sha256"] == digest(LOCK)
    data = private_rows(LOCK)
    tracks = read(DESIGN)["tracks"]
    banks = Masks(tracks)
    assert banks.proofs == data["mask_sources"]
    rows = data["rows"]
    targets = {}
    for k, r in rows.items():
        targets[k] = banks.accepted(r["unit"], r["origin"], r["target"])
    cells = []
    for c in paths():
        per_repo = defaultdict(Counter)
        tot = Counter()
        for row in c["opportunities"]:
            k = key(row)
            r = rows[k]
            n = targets[k]
            a = r["choices"]
            v = r["predicted"]
            positive = n >= 0.2 * N
            m = Counter(
                observations=1,
                actual_high=int(positive),
                switch=int(a["metadata"] != a["history"]),
                history_only=int(a["history"] and not a["metadata"]),
                metadata_only=int(a["metadata"] and not a["history"]),
            )
            for arm in ARMS:
                m[arm + "_uses"] = a[arm]
                m[arm + "_correct"] = int(bool(a[arm]) == positive)
                m[arm + "_false_pos"] = int(bool(a[arm]) and not positive)
                m[arm + "_false_neg"] = int(not a[arm] and positive)
                m[arm + "_abs_error"] = abs(n - v[arm] * N)
            tot.update(m)
            per_repo[r["repo"]].update(m)
        cells.append(
            {k: v for k, v in c.items() if k not in ("opportunities", "per_repo")}
            | dict(
                measures=dict(tot), per_repo={k: dict(v) for k, v in per_repo.items()}
            )
        )
    atomic_json(
        OUT / "scored.json.gz",
        dict(hardware_lock=digest(HARDWARE), rows=targets, cells=cells),
    )
    print("scored", len(cells), "matched cells", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("lock", "reveal"))
    {"lock": lock, "reveal": reveal}[parser.parse_args().stage]()
