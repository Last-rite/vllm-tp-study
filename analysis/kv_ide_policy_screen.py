"""Check the frozen text router on prefix-affinity replay, before observing verifier labels."""

from array import array
from collections import Counter, defaultdict
import gzip
from itertools import groupby
import json

import numpy as np

from analysis.kv_cache_residency import digest, Event, read
from analysis.kv_four_arm_pilot import ordinary_features
from analysis.kv_ide_screen import OUT, WORK, Replay
from analysis.kv_local_mode_transfer import LOCK, predict
from analysis.kv_openhands_history_ablation import inputs
from analysis.kv_openhands_replay import blocks, key
from analysis.kv_scale_frame import PILOT
from analysis.kv_shared_paper_confirm import ranking
from analysis.kv_shared_paper_hardware import actions
from analysis.kv_trust_inputs import GATE, similarity


def screen_session(
    rows, session, model, base, threshold, sticky, switches, record_512=None
):
    sim, block_ids, views, splits = Replay(sticky), {}, {}, {}
    counts = defaultdict(Counter)
    for r in rows:
        seq, tokens, start = r["sequence"], r["tokens"], r["right_start"]
        view = dict(tokens=tokens, start=start)
        raw = array("I", tokens).tobytes()
        tie = key(f"ide-neutral/{session}/{seq}".encode())[0] % 2
        event = Event(
            session, "ide", len(tokens), blocks(raw, block_ids), seq, None, 0, True
        )
        splits[seq] = [16 * c.match(event) for c in sim.cache]
        selected_512 = None

        def inspect(n, pre, placement, records):
            nonlocal selected_512
            default = int(pre[1] > pre[0]) if pre[0] != pre[1] else placement
            c = counts[n]
            c["donor_opportunities"] += 1
            gap = np.dot(
                base["ordinary_beta"],
                np.subtract(
                    ordinary_features(len(tokens), pre[1]),
                    ordinary_features(len(tokens), pre[0]),
                ),
            )
            donors, sims = [], []
            for w, rec in enumerate(records):
                if rec is None:
                    donors.append(None)
                    sims.append(0.0)
                    continue
                origin, prev = rec
                v = views[origin]
                o = dict(start=v["start"], tokens=v["tokens"][: v["start"] + n])
                assert o["tokens"][o["start"] :] == tokens[start : start + n]
                if prev is None:
                    last = dict(**o, prefix=0)
                else:
                    assert origin < prev < seq
                    last = dict(**views[prev], prefix=splits[prev][w])
                # The text-only model has no numeric verifier-outcome inputs.
                x = inputs(n, o, last, view, 0.0)["previous"]
                feat = np.r_[
                    x,
                    pre[w],
                    len(tokens) - pre[w],
                    last["prefix"],
                    len(last["tokens"]) - last["prefix"],
                ]
                gain = predict(model, feat)
                donors.append(
                    dict(
                        metadata=gain,
                        history=gain,
                        gate=gain,
                        carry=gain,
                        past=0.0,
                        similarity=-1.0,
                    )
                )
                sims.append(similarity(o, view))
            a = ranking(
                actions(gap, default, donors, base["margin_ms"]),
                donors,
                sims,
                gap,
                threshold,
            )
            joint = a["context_only"]
            local = 2 * default + int(
                donors[default] is not None and donors[default]["metadata"] > 0
            )
            if n == 512 and record_512 is not None:
                selected_512 = (local, joint, records)
            c["joint_changes_local"] += joint != local
            if joint != local:
                switches.append(
                    dict(
                        session=session,
                        sequence=seq,
                        span=n,
                        pre=pre,
                        local=local,
                        joint=joint,
                        donors=records,
                    )
                )
            c["joint_moves_verify_to_other_on_prefix_tie"] += (
                joint // 2 != default and joint % 2 == 1 and pre[0] == pre[1]
            )
            c["joint_moves_to_only_donor_on_prefix_tie"] += (
                joint // 2 != default
                and joint % 2 == 1
                and pre[0] == pre[1]
                and donors[default] is None
            )
            if joint % 2:
                j = joint // 2
                debt = max((-gap, gap)[j], 0.0)
                if 0 < donors[j]["metadata"] - debt <= base["margin_ms"]:
                    c["marginal_verifications"] += 1
                    c["marginal_with_prior"] += records[j][1] is not None
                if all(donors):
                    a0, a1 = [
                        d["metadata"] - max(g, 0.0) for d, g in zip(donors, [-gap, gap])
                    ]
                    c["positive_cost_ties_with_both_priors"] += (
                        min(a0, a1) > 0
                        and abs(a0 - a1) <= 1e-9
                        and all(rec[1] is not None for rec in records)
                    )

        before = sim.placed[1]
        sim.record(
            event,
            r["file_key"],
            key(raw[: 4 * start]),
            raw[4 * start : -4],
            start,
            tie,
            inspect,
        )
        if record_512 is not None:
            placed = int(sim.placed[1] != before)
            if selected_512 is None:
                assert sticky
                selected_512 = (2 * placed, 2 * placed, [None, None])
            record_512(seq, splits[seq], *selected_512)
        views[seq] = view
    return counts


def main():
    trace = WORK / "crowd-python-discovery.jsonl.gz"
    frame = read(OUT / "discovery.json")
    assert digest(trace) == frame["crowd_replay_sha256"]
    base = read(PILOT / "decisions.json")
    assert base["fits"] == digest(LOCK)
    model = read(LOCK)["models"]["text"]
    threshold = read(GATE)["threshold"]
    result = dict(
        trace=digest(trace),
        fit=digest(LOCK),
        margin_ms=base["margin_ms"],
    )
    for mode in ("affinity", "neutral"):
        totals, switches = defaultdict(Counter), []
        with gzip.open(trace, "rt") as f:
            for session, rows in groupby(
                map(json.loads, f), key=lambda r: r["session"]
            ):
                for n, c in screen_session(
                    rows, session, model, base, threshold, mode == "affinity", switches
                ).items():
                    totals[n].update(c)
                    totals[n]["sessions_with_switch"] += c["joint_changes_local"] > 0
        for n, c in totals.items():
            assert c["donor_opportunities"] == frame["crowd"][mode][str(n)]["any"]
        result[mode] = {n: {k: int(v) for k, v in c.items()} for n, c in totals.items()}
        (OUT / f"switches-{mode}.json").write_text(
            json.dumps(switches, separators=(",", ":")) + "\n"
        )
    (OUT / "text-policy.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    print(json.dumps(result))


if __name__ == "__main__":
    main()
