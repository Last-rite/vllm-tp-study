"""Lock all four actions before any focal GPU timing or output generation."""

import numpy as np
from collections import Counter
from analysis.kv_scale_frame import PUB, WORK, PILOT
from analysis.kv_overnight_screen import private_rows, atomic_json
from analysis.kv_cache_residency import digest, read
from analysis.kv_local_mode_transfer import LOCK, predict
from analysis.kv_openhands_history_ablation import inputs
from analysis.kv_four_arm_pilot import ordinary_features
from analysis.kv_shared_paper_hardware import actions
from analysis.kv_shared_paper_confirm import ranking
from analysis.kv_trust_inputs import similarity, GATE
from analysis.kv_long_agent_external import keep


def main():
    snap = read(PUB / "snapshots.json")
    archive = read(PUB / "prior-raw.json")
    assert digest(PUB / "prior-raw.json") == read(PUB / "prior-accounting.json")["raw"]
    obs = {r["id"]: r for r in archive["cards"][0]["rows"]}
    assert sorted(obs) == snap["prior_ids"]
    old = read(PILOT / "decisions.json")
    models = read(LOCK)["models"]
    assert old["fits"] == digest(LOCK)
    margin = old["margin_ms"]
    thresh = read(GATE)["threshold"]
    packet = private_rows(WORK / "target-packet.json.gz")
    assert packet["design"] == digest(PUB / "snapshots.json")
    rows = []
    for e in packet["cases"]:
        target = dict(tokens=e["tokens"], start=e["start"])
        n = len(e["tokens"])
        native = e["native"]
        estimates = []
        costs = []
        similarities = []
        for w in e["workers"]:
            costs.append(
                float(np.dot(old["ordinary_beta"], ordinary_features(n, w["prefix"])))
            )
            o, p = w["origin"], w["prior"]
            if o is None:
                estimates.append(None)
                similarities.append(0.0)
                continue
            hist = obs.get(w["history_key"])
            qualified = hist is not None and hist["passed"]
            # For a first encounter with a donor, the origin is its only past context.
            last = p if p is not None else dict(**o, prefix=0)
            failed = hist["failed"] / 2048 if qualified else 0.0
            vec = inputs(2048, o, last, target, failed)["previous"]
            x = np.r_[
                vec,
                w["prefix"],
                n - w["prefix"],
                last["prefix"],
                len(last["tokens"]) - last["prefix"],
            ]
            text = predict(models["text"], x)
            feedback = (
                predict(models["feedback"], np.r_[x, failed]) if qualified else text
            )
            assert np.isfinite([text, feedback]).all()
            estimates.append(
                dict(
                    metadata=text,
                    history=feedback,
                    gate=text,
                    carry=text,
                    past=1 - failed if qualified else 0.0,
                    similarity=similarity(last, target) if qualified else -1.0,
                    measured_prior=qualified,
                )
            )
            similarities.append(similarity(o, target))
        gap = costs[1] - costs[0]
        picks = actions(gap, native, estimates, margin)
        select = ranking(picks, estimates, similarities, gap, thresh)
        selected = estimates[native]
        choices = dict(
            A_star=2 * native + int(selected is not None),
            A_plus=2 * native + int(selected is not None and selected["metadata"] > 0),
            B=select["context_only"],
            C=select["selective_history"],
        )
        rows.append(
            dict(
                id=e["id"],
                native=native,
                actions=choices,
                estimates=estimates,
                ordinary_difference_ms=gap,
                prefixes=[w["prefix"] for w in e["workers"]],
            )
        )
        e["actions"] = choices
        for w in e["workers"]:
            del w["prior"], w["history_key"]
    dest = PUB / "decisions.json"
    keep(
        dest,
        dict(
            snapshots=packet["design"],
            prior=digest(PUB / "prior-raw.json"),
            old=digest(PILOT / "decisions.json"),
            threshold=thresh,
            margin=margin,
            rows=rows,
        ),
    )
    packet["design"] = digest(dest)
    atomic_json(WORK / "locked-packet.json.gz", packet)
    print(
        "B vs A+",
        sum(r["actions"]["B"] != r["actions"]["A_plus"] for r in rows),
        "C vs B",
        sum(r["actions"]["B"] != r["actions"]["C"] for r in rows),
        flush=True,
    )


if __name__ == "__main__":
    main()
