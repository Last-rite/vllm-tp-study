"""Stage and evaluate controlled coding-agent rereads with genuinely different distal contexts."""

import argparse
from collections import defaultdict
from itertools import zip_longest
import numpy as np
from analysis.kv_cache_residency import digest, read
from analysis.kv_joint_finish import FIT, CAL, FIT_MS, choose
from analysis.kv_joint_finish_breakpoints import cost_difference
from analysis.kv_long_agent_external import keep
from analysis.kv_low_overlap_screen import collect_or_submit
from analysis.kv_natural_fresh_mode import save_packet
from analysis.kv_openhands_inputs import OUT, WORK, SOURCE, load
from analysis.kv_overnight_screen import fingerprint, atomic_json, private_rows
from analysis.kv_recurrence_inputs import token_hash
from analysis.kv_shared_paper_confirm import ranking
from analysis.kv_shared_paper_hardware import actions, predict_donors, bootstrap
from analysis.kv_trust_inputs import GATE, similarity

FRAME = OUT / "rereads.json"
LOCK = OUT / "choices.json"
VIEWS = WORK / "views"
STAGES = {
    k: ("openhands-reread-" + k, OUT / (k + "-packet.json"), "anchor.json")
    for k in ("calibration", "prior", "focal")
}


def trial(issue):
    runs = load(issue)
    if len(runs) < 2:
        return None
    anchors = []
    for m, ids in runs:
        for j, (_, _, lo, hi) in enumerate(m["turns"]):
            if lo >= 2016 and hi - lo >= 2080:
                anchors.append(
                    (
                        fingerprint("openhands-tool-v1", issue, m["record"], j),
                        m,
                        ids,
                        j,
                        lo,
                    )
                )
    for _, m, ids, j, lo in sorted(anchors, key=lambda x: x[0]):
        # Later contexts on this rollout use material available before that turn's assistant output.
        later = []
        offset = lo
        for k in range(j + 1, len(m["turns"])):
            end = m["turns"][k][0]
            if end - offset >= 2016:
                later.append((k, end))
                offset = end
                if len(later) == 2:
                    break
        if len(later) < 2:
            continue

        def dist(arr, end):
            return arr[end - 2016 : end - 512].tolist()

        fixed = ids[lo - 512 : lo + 2080].tolist()
        distals = [dist(ids, lo)] + [dist(ids, end) for k, end in later]
        others = [
            (fingerprint("openhands-alt-v1", issue, mm["record"], k), mm, other, k, end)
            for mm, other in runs
            if mm["record"] != m["record"]
            for k, (end, _, _, _) in enumerate(mm["turns"])
            if end >= 2016
        ]
        for _, mm, other, k, end in sorted(others, key=lambda x: x[0]):
            ds = [distals[0], dist(other, end), *distals[1:]]
            if len({tuple(v[:16]) for v in ds}) != 4:
                continue
            unit = token_hash(fixed[512:-32])
            views = [dict(tokens=v + fixed, start=2016, unit=unit) for v in ds]
            assert all(len(v["tokens"]) == 4096 for v in views)
            keys = [token_hash(v["tokens"]) for v in views]
            return dict(
                tag=issue,
                repo=issue.rsplit("-", 1)[0],
                keys=keys,
                views=dict(zip(keys, views)),
                sources=[
                    [m["record"], j, lo],
                    [mm["record"], k, end],
                    *[[m["record"], k, e] for k, e in later],
                ],
            )
    return None


def make_packet(name, rows, bind):
    stage, seal, _ = STAGES[name]
    keep(seal, dict(parent=digest(bind), rows=rows))
    save_packet(stage, seal, rows, False, stream=VIEWS, publication=OUT)


def prepare():
    candidates = defaultdict(list)
    for issue in read(SOURCE)["issues"]:
        entry = trial(issue)
        if entry:
            candidates[entry["repo"]].append(entry)
    repos = sorted(candidates, key=lambda r: fingerprint("openhands-repo-v1", r))
    calibration = [r for r in repos if len(candidates[r]) >= 2][:2]
    for r, vs in candidates.items():
        vs.sort(key=lambda v: fingerprint("openhands-case-v1", v["tag"]))
    test = [
        v
        for t in zip_longest(*(candidates[r] for r in repos if r not in calibration))
        for v in t
        if v
    ][:12]
    cal = [v for r in calibration for v in candidates[r][:2]]
    enough = len(test) == 12 and len(cal) == 4
    rows = []
    priors = []
    calibration_pairs = []
    for panel, rs in [("calibration", cal), ("development", test)] if enough else []:
        for i, v in enumerate(rs):
            issue = v["tag"]
            atomic_json(VIEWS / (issue + ".json.gz"), dict(views=v["views"]))
            o0, o1, h, z = v["keys"]
            os = (o0, o1) if i % 2 == 0 else (o1, o0)
            ds = []
            for w, o in enumerate(os):
                k = fingerprint(issue, o, h)
                ds.append(dict(origin=o, last=h, prior=k, length=2048))
                dest = priors if panel == "development" else calibration_pairs
                dest.append(
                    dict(tag=issue, id=k, origin=o, target=h, length=2048, worker=w)
                )
            rows.append(
                dict(
                    tag=issue,
                    repo=v["repo"],
                    ds=ds,
                    target=z,
                    sources=v["sources"],
                    panel=panel,
                    parity=(i // 2) % 2,
                )
            )
    assert not (
        {r["target"] for r in rows}
        & {x[k] for x in priors + calibration_pairs for k in ("target", "origin")}
    )
    keep(
        FRAME,
        dict(
            source=digest(SOURCE),
            protocol=digest(OUT / "mechanism.md"),
            eligible_by_repo={r: len(v) for r, v in candidates.items()},
            proceed=enough,
            rows=rows,
        ),
    )
    if enough:
        make_packet("calibration", calibration_pairs, FRAME)
        make_packet("prior", priors, FRAME)
    print(
        "eligible",
        sum(map(len, candidates.values())),
        "repos",
        len(repos),
        "calibration",
        len(cal),
        "target",
        len(test),
        "gate",
        enough,
        flush=True,
    )


def measured(k):
    stage, seal, _ = STAGES[k]
    path = OUT / (stage + "-raw.json")
    packet = read(seal)
    raw = read(path)
    assert raw["design"] == digest(seal) and read(OUT / (stage + "-accounting.json"))[
        "files"
    ]["raw.json"] == digest(path)
    ys = {}
    for d, y in zip(packet["rows"], raw["rows"], strict=True):
        assert y["id"] == d["id"] and y["n"] == 2048 and y["N"] == 4096
        assert all(
            len(v) == 8 and np.isfinite(v).all() and min(v) > 0
            for v in y["timing"].values()
        )
        ys[y["id"]] = y
    return ys


def full_similarity(v, z):
    def grams(x):
        p = x["tokens"][: x["start"]]
        return set(zip(p, p[1:], p[2:], p[3:]))

    a, b = grams(v), grams(z)
    return len(a & b) / len(a | b)


def gain(y):
    return np.subtract(y["timing"]["dense"], y["timing"]["anchor"])


def lock():
    dat = read(FRAME)
    caldata = measured("calibration")
    prior = measured("prior")
    fit, model, cal, threshold = (
        read(FIT_MS),
        read(FIT)["models"],
        read(CAL)["fits"],
        read(GATE)["threshold"],
    )
    shift = float(
        np.mean(
            [
                np.median(gain(y))
                - (fit["offset"] + fit["slope"] * (2048 - y["failed"]["anchor"]) / 4096)
                for y in caldata.values()
            ]
        )
    )
    history = {k: 2048 - v["failed"]["anchor"] for k, v in prior.items()}
    rows = [r for r in dat["rows"] if r["panel"] == "development"]
    pairs = []
    for r in rows:
        vs = private_rows(VIEWS / (r["tag"] + ".json.gz"))["views"]
        z = vs[r["target"]]
        ds = predict_donors(r, vs, history, model, cal, fit, threshold)
        short = [similarity(vs[d["origin"]], z) for d in r["ds"]]
        full = [full_similarity(vs[d["origin"]], z) for d in r["ds"]]
        assert short == [1, 1] and all(v["similarity"] == 1 for v in ds)
        acts = {}
        for gap in (-4, 0, 4):
            base = actions(gap, r["parity"], ds, fit["loo_mae_ms"])
            a = ranking(base, ds, short, gap, threshold)
            a["full_tie"] = ranking(base, ds, full, gap, threshold)["context_only"]
            a["full_context"] = a["full_tie"]
            bytext = (
                1
                if full[0] > full[1]
                else 3
                if full[1] > full[0]
                else 2 * r["parity"] + 1
            )
            if gap == 0 and all(d["metadata"] > 0 for d in ds):
                a["full_context"] = bytext
            a["forced_full"] = bytext
            a["forced_carry"] = (
                1
                if ds[0]["past"] > ds[1]["past"]
                else 3
                if ds[1]["past"] > ds[0]["past"]
                else 2 * r["parity"] + 1
            )
            a["domain_carry"] = choose(
                gap, [d["carry"] + shift for d in ds], r["parity"]
            )
            acts[str(gap)] = a
        r.update(estimates=ds, full_similarity=full, choices=acts)
        pairs.extend(
            dict(
                tag=r["tag"],
                origin=d["origin"],
                target=r["target"],
                id=fingerprint(d["origin"], r["target"]),
                length=2048,
            )
            for d in r["ds"]
        )
    keep(
        LOCK,
        dict(
            frame=digest(FRAME),
            fit_sources={p.name: digest(p) for p in (FIT, CAL, FIT_MS, GATE)},
            device={
                k: digest(OUT / (STAGES[k][0] + "-raw.json"))
                for k in ("calibration", "prior")
            },
            calibration_offset_correction_ms=shift,
            rows=rows,
        ),
    )
    make_packet(
        "focal",
        sorted(pairs, key=lambda x: fingerprint("openhands-timing-order-v1", x["id"])),
        LOCK,
    )


def report():
    bank = measured("focal")
    lock = read(LOCK)
    assert read(STAGES["focal"][1])["parent"] == digest(LOCK)
    rows = []
    for r in lock["rows"]:
        ys = [bank[fingerprint(d["origin"], r["target"])] for d in r["ds"]]
        gs = [gain(y) for y in ys]
        qc = [y["quality"]["anchor"]["same_top"] for y in ys]
        med = [float(np.median(v)) for v in gs]
        cost = {}
        for gap in (-4, 0, 4):
            acts = dict(r["choices"][str(gap)], oracle=choose(gap, med, r["parity"]))
            cost[str(gap)] = {
                ref: {
                    a: float(np.median(cost_difference(acts[ref], v, gap, gs)))
                    for a, v in acts.items()
                }
                for ref in ("fresh", "metadata", "full_context", "forced_full")
            }
        rows.append(
            dict(
                issue=r["tag"],
                repo=r["repo"],
                gains=med,
                top=qc,
                counts=[2048 - y["failed"]["anchor"] for y in ys],
                earlier=[v["past"] for v in r["estimates"]],
                scores=cost,
                actions=r["choices"],
            )
        )
    summaries = {}
    for gap in ("-4", "0", "4"):
        summaries[gap] = {}
        for ref, names in rows[0]["scores"][gap].items():
            summaries[gap][ref] = {}
            for a in names:
                vs = [r["scores"][gap][ref][a] for r in rows]
                loo = [
                    np.mean([v for r, v in zip(rows, vs) if r["repo"] != repo])
                    for repo in {r["repo"] for r in rows}
                ]
                summaries[gap][ref][a] = dict(
                    **bootstrap(vs), leave_one_repo_out_ms=[min(loo), max(loo)]
                )
    atomic_json(
        OUT / "measured.json", dict(choices=digest(LOCK), rows=rows, summary=summaries)
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "action", choices=("prepare", "lock", "report", "submit", "collect")
    )
    ap.add_argument("stage", choices=STAGES, nargs="?")
    a = ap.parse_args()
    if a.action in ("submit", "collect"):
        collect_or_submit(*STAGES[a.stage], a.action)
    else:
        {"prepare": prepare, "lock": lock, "report": report}[a.action]()
