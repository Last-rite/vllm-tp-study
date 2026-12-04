"""Work item 3: frozen routing arms on tau-bench Retail first-trial requests, CPU stages.

Matched-state design of analysis/kv_contract_four_arm.py with a 512-token span: one neutral replay
(analysis.kv_ide_screen.Replay, sticky longest-prefix placement, 32,768 exact-prefix tokens and 16
interior entries per worker) fixes each arrival's two worker prefixes and donor availability; every
arm is scored on that same state. Requests arrive in release order (task id, then message order).
Donor scope: the Replay unit is `public` for catalog tool outputs (cross-task sharing) and
`task/<id>` for customer and order data (own task only), in every arm. Native placement: Dynamo
1.6.0 SelectionService on the recorded prefix lengths. Scorer: the frozen text estimator, margin,
gate and ranking of the earlier studies (no refit on Retail).

Arms per arrival with a donor: D0 = native ordinary; A*, A+, B, C as in ContractNLI; F = move only
if the other worker holds the sole donor; G = F with a veto when the exact-prefix tokens lost by the
move are at least the 512-token span. C reads earlier verifier outcomes; `decide` lists the
observations it needs (the GPU "past" phase), and C stays unresolved until they are measured.

Two neutral frames, reported side by side:
  sticky    longest-prefix placement (the ContractNLI frame). Every Retail prompt shares the long
            policy and tool-schema head, so worker 0 wins every arrival and worker 1 stays empty:
            no routing choice exists (all 84 donor arrivals agree across arms).
  balanced  count-balanced placement (Replay(False): the less-used worker, hash tie), which keeps both
            workers warm. Chosen after the sticky frame collapsed; CPU decisions only, no timing seen.

  python3 -m analysis.kv_retail_four_arm frame    sticky|balanced
  python3 -m analysis.kv_retail_four_arm native   sticky|balanced   # Dynamo (../kv-four-arm-work/runtime)
  python3 -m analysis.kv_retail_four_arm features sticky|balanced
  python3 -m analysis.kv_retail_four_arm decide   sticky|balanced
"""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

from analysis.kv_cache_residency import Event, digest, read
from analysis.kv_overnight_screen import atomic_json, private_rows
from analysis.kv_openhands_replay import blocks, key
from analysis.kv_retail_inputs import PUB, WORK, SPAN, TAIL

N = SPAN
TAG = "tau-bench/retail"


def views():
    assert read(PUB / "inputs.json")["census"] == digest(WORK / "census.json")
    census = read(WORK / "census.json")
    with np.load(WORK / "views.npz") as z:
        ids = {c["id"]: z[c["id"].replace("/", "_")] for c in census}
    return census, ids


FRAME = sys.argv[2] if __name__ == "__main__" and len(sys.argv) > 2 else "sticky"
assert FRAME in ("sticky", "balanced")
OUTW, OUTP = WORK / FRAME, PUB / FRAME


def frame():
    from analysis.kv_ide_screen import Replay

    census, ids = views()
    sim = Replay(FRAME == "sticky")
    index, rows = {}, []
    for i, c in enumerate(census):
        raw = ids[c["id"]].astype("<u4").tobytes()
        ev = Event(TAG, "ide", len(ids[c["id"]]), blocks(raw, index), i, None, 0, True)
        pre = [16 * x.match(ev) for x in sim.cache]
        start = c["start"]
        unit = None if start is None else ("public" if c["scope"] == "public" else f"task/{c['task']}")
        # Only the leading block plus tail of a candidate tool output can become a donor span.
        right = b"" if start is None else raw[4 * start: 4 * (start + N + TAIL)]
        bank = [None, None]

        def receive(n, hits, w, donors):
            assert hits == pre
            if n == N:
                bank[:] = donors

        tie = key(f"retail-neutral/{c['id']}".encode())[0] % 2
        before = sim.placed[1]
        sim.record(ev, unit, key(raw[: 4 * (start or 0)]), right, start or 0, tie, receive)
        rows.append(dict(i=i, id=c["id"], task=c["task"], tool=c["tool"], scope=c["scope"], unit=unit,
                         start=start, length=len(ids[c["id"]]), pre=pre,
                         w=int(before != sim.placed[1]), bank=bank))
    OUTW.mkdir(parents=True, exist_ok=True)
    OUTP.mkdir(parents=True, exist_ok=True)
    atomic_json(OUTW / "frame.json", rows)
    eligible = [r for r in rows if any(r["bank"])]
    summary = dict(requests=len(rows), candidates=sum(r["start"] is not None for r in rows),
                   donor_eligible=len(eligible),
                   by_scope=dict(Counter(r["scope"] for r in eligible)),
                   by_tool=dict(Counter(r["tool"] for r in eligible)),
                   tasks_with_donor=len({r["task"] for r in eligible}),
                   placed=sim.placed, frame=digest(OUTW / "frame.json"), inputs=digest(PUB / "inputs.json"))
    atomic_json(OUTP / "frame.json", summary)
    print(json.dumps(summary, indent=1))


def native():
    from analysis.kv_docqa_inputs import router_batch

    rows = read(OUTW / "frame.json")
    _, ids = views()
    jobs = [(r["i"], ids[r["id"]].tolist(), r["pre"]) for r in rows]
    draws = {}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for out in pool.map(router_batch, [jobs[k: k + 40] for k in range(0, len(jobs), 40)]):
            draws.update(out)
    assert len(draws) == len(rows)
    atomic_json(OUTP / "dynamo.json", dict(frame=digest(OUTW / "frame.json"),
                                          workers=[draws[i] for i in range(len(rows))]))
    print("Dynamo draws", len(draws))


def features():
    """Frozen text-estimator features for each worker's donor (as kv_contract_four_arm.features)."""
    from analysis.kv_four_arm_pilot import ordinary_features
    from analysis.kv_local_mode_transfer import LOCK, predict
    from analysis.kv_openhands_history_ablation import inputs
    from analysis.kv_scale_frame import PILOT
    from analysis.kv_trust_inputs import similarity

    rows = read(OUTW / "frame.json")
    _, ids = views()
    models = read(LOCK)["models"]
    base = read(PILOT / "decisions.json")
    assert base["fits"] == digest(LOCK)
    out = []
    for r in rows:
        if not any(r["bank"]):
            continue
        i, pre = r["i"], r["pre"]
        z = dict(start=r["start"], tokens=ids[r["id"]].tolist())
        gap = float(np.dot(base["ordinary_beta"], np.subtract(
            ordinary_features(r["length"], pre[1]), ordinary_features(r["length"], pre[0]))))
        donors = []
        for w, record in enumerate(r["bank"]):
            if record is None:
                donors.append(None)
                continue
            o, prev = record
            lo = rows[o]["start"]
            orig = dict(start=lo, tokens=ids[rows[o]["id"]].tolist()[: lo + N])
            assert o < i and rows[o]["w"] == w and rows[o]["unit"] == r["unit"]
            assert orig["tokens"][lo:] == z["tokens"][r["start"]: r["start"] + N]
            if prev is None:
                last = dict(**orig, prefix=0)
            else:
                assert o < prev < i and rows[prev]["w"] == w and rows[prev]["bank"][w][0] == o
                last = dict(start=rows[prev]["start"], tokens=ids[rows[prev]["id"]].tolist(),
                            prefix=rows[prev]["pre"][w])
            x = inputs(N, orig, last, z, 0.0)["previous"]
            feat = np.r_[x, pre[w], r["length"] - pre[w], last["prefix"], len(last["tokens"]) - last["prefix"]]
            donors.append(dict(text=predict(models["text"], feat),
                               features=feat.tolist() if prev is not None else None,
                               orig_similarity=similarity(orig, z),
                               prev_similarity=similarity(last, z) if prev is not None else -1.0))
        out.append(dict(i=i, n=N, gap=gap, donors=donors))
    atomic_json(OUTW / "features.json.gz", out)
    print("features", len(out))


def arms(r, native, choices):
    donor = [d is not None for d in r["bank"]]
    pre = r["pre"]
    other = 1 - native
    move = not donor[native] and donor[other]
    F = 2 * other + 1 if move else 2 * native + int(donor[native])
    G = 2 * native if move and pre[native] - pre[other] >= N else F
    return dict(D0=2 * native, **choices, F=F, G=G)


def decide():
    from analysis.kv_contract_four_arm import score
    from analysis.kv_local_mode_transfer import LOCK
    from analysis.kv_scale_frame import PILOT
    from analysis.kv_trust_inputs import GATE

    rows = read(OUTW / "frame.json")
    up = read(OUTP / "dynamo.json")
    assert up["frame"] == digest(OUTW / "frame.json")
    model = read(LOCK)["models"]["feedback"]
    margin = read(PILOT / "decisions.json")["margin_ms"]
    threshold = read(GATE)["threshold"]
    rows_by_i = {r["i"]: dict(r, banks={str(N): r["bank"]}) for r in rows}
    decisions, required = [], set()
    for s in private_rows(OUTW / "features.json.gz"):
        r = rows_by_i[s["i"]]
        w = up["workers"][s["i"]]
        assert r["pre"][w] == max(r["pre"])
        choices, priors = score(s, r, w, {}, model, margin, threshold)
        required.update(priors)
        a = arms(r, w, choices)
        decisions.append(dict(i=s["i"], id=r["id"], task=r["task"], tool=r["tool"], scope=r["scope"],
                              native=w, pre=r["pre"], actions=a, c_needs=sorted(priors)))
    atomic_json(OUTW / "decisions.json", decisions)

    def tally(ds):
        pairs = [("A_star", "A_plus"), ("A_plus", "B"), ("B", "F"), ("B", "G"), ("D0", "A_plus"), ("F", "G")]
        return dict(arrivals=len(ds), tasks=len({d["task"] for d in ds}),
                    differ={f"{a}!={b}": sum(d["actions"][a] != d["actions"][b] for d in ds) for a, b in pairs},
                    B_moves=sum(d["actions"]["B"] // 2 != d["native"] for d in ds),
                    c_needs_measurement=sum(bool(d["c_needs"]) for d in ds))

    no_list = [d for d in decisions if d["tool"] != "list_all_product_types"]
    summary = dict(all=tally(decisions), without_static_list=tally(no_list),
                   by_scope={k: tally([d for d in decisions if d["scope"] == k]) for k in ("public", "task")},
                   by_tool={t: tally([d for d in decisions if d["tool"] == t])
                            for t in sorted({d["tool"] for d in decisions})},
                   past_observations_needed=sorted(required),
                   decisions=digest(OUTW / "decisions.json"), dynamo=digest(OUTP / "dynamo.json"))
    atomic_json(OUTP / "decisions-cpu.json", summary)
    print(json.dumps({k: summary[k] for k in ("all", "without_static_list", "by_scope")}, indent=1))
    print("earlier verifier observations C needs:", len(required))


if __name__ == "__main__":
    {"frame": frame, "native": native, "features": features, "decide": decide}[sys.argv[1]]()
