"""Refit nested predictor inputs and replay comparable decisions on archived receipts."""

import argparse
from collections import Counter
from itertools import groupby

import numpy as np

from analysis.kv_cache_residency import digest, read
from analysis.kv_joint_finish import CAL, FIT, FIT_MS, choose
from analysis.kv_joint_finish_breakpoints import cost_difference
from analysis.kv_long_agent_external import keep
from analysis.kv_long_agent_policy import roster, verified
from analysis.kv_natural_calibrated_mode import fit as isotonic_fit
from analysis.kv_natural_count_calibration import donor_features, features
from analysis.kv_natural_high_forecast import LOCK as CAL_FORECASTS
from analysis.kv_natural_tool_stream_inputs import ROOT as CAL_VIEWS
from analysis.kv_openhands_hardware import OUT, full_similarity, gain
from analysis.kv_openhands_natural import VIEWS
from analysis.kv_openhands_replication import FRAME, LOCK as ORIGINAL, checked
from analysis.kv_overnight_screen import OUT as TRAINING, fingerprint, private_rows
from analysis.kv_rag_transfer_eval import fit_model, pred
from analysis.kv_recurrence_inputs import token_hash
from analysis.kv_selective_work import TAU
from analysis.kv_shared_paper_hardware import bootstrap

PROTOCOL = OUT / "history-ablation-protocol.md"
FITTED = OUT / "history-ablation-fit.json"
CHOICES = OUT / "history-ablation-choices.json"
RESULTS = OUT / "history-ablation-results.json"
CAL_LABELS = TRAINING / "natural-high-reuse-population.json"
ARMS = ("origin", "previous", "feedback")
PAIRS = (
    ("origin", "previous"),
    ("previous", "feedback"),
    ("context_only", "selective_history"),
)
# Six original metadata fields: keep origin suffix, lexical overlap and two distances.
# Omit both prior geometry ratios. Keep origin cosines and current/origin sizes only.
ORIGIN_COLUMNS = [0, 2, 4, 5, 8, 9, 10, 14, 15, 16, 17, 18]


def nested(v):
    assert v["metadata"].shape == (21,) and v["history"].shape == (23,)
    return dict(
        origin=v["metadata"][ORIGIN_COLUMNS],
        previous=v["metadata"],
        feedback=v["history"],
    )


def inputs(n, origin, previous, target, failed_fraction):
    views = dict(A=origin, B=origin, A2=previous, B2=previous, Z=target)
    return nested(donor_features(dict(length=n, views=views), [failed_fraction] * 2)[0])


def fraction(model, vec):
    return float(np.clip(pred(model, vec), 0, 1))


def fit():
    dev, _ = roster()
    path = verified("history")
    vectors = []
    targets = []
    with np.load(path) as obs:
        for e in dev:
            vectors.extend(nested(v) for v in features(e, obs))
            targets.extend(
                float(np.mean(obs[e["id"] + "/dev-truth/" + w][:, 0] > TAU))
                for w in "AB"
            )
    models = {a: fit_model([v[a] for v in vectors], targets, True) for a in ARMS}
    for a, old in (("previous", "metadata"), ("feedback", "history")):
        original = read(FIT)["models"][old]
        for k in original:
            np.testing.assert_allclose(
                models[a][k], original[k], atol=1e-12, rtol=1e-12
            )

    # Old calibration includes repeated arrivals. Retain their original weights.
    forecasts, labels = read(CAL_FORECASTS), read(CAL_LABELS)
    assert forecasts["paths"] == labels["paths"]
    by_id = {r["id"]: r for r in labels["rows"]}
    raw = {a: [] for a in ARMS}
    truth = []
    calibration_targets = set()
    for tag, entries in groupby(
        sorted(forecasts["rows"], key=lambda r: r["tag"]), key=lambda r: r["tag"]
    ):
        views = private_rows(CAL_VIEWS / (tag + ".json.gz"))["views"]
        for r in entries:
            y = by_id[r["id"]]
            n, total = y["length"], r["N"]
            assert (tag, r["generation"], total) == (y["tag"], y["origin"], y["N"])
            accepted = round(r["carry"] * total)
            assert 0 <= accepted <= n and np.isclose(accepted, r["carry"] * total)
            old, last, now = [views[k] for k in (y["origin"], r["prior"], y["target"])]
            vec = inputs(n, old, last, now, 1 - accepted / n)
            calibration_targets.add(token_hash(now["tokens"]))
            for a in ARMS:
                v = n * (1 - fraction(models[a], vec[a])) / total
                if a != "origin":
                    # Use the archived last bits for replicate knots after checking equivalence.
                    exact = r["metadata" if a == "previous" else "history"]
                    np.testing.assert_allclose(v, exact, atol=1e-12, rtol=1e-12)
                    v = exact
                raw[a].append(v)
            truth.append(y["accepted"] / total)
    cal = {a: [x.tolist() for x in isotonic_fit(raw[a], truth)] for a in ARMS}
    for a, old in (("previous", "metadata"), ("feedback", "history")):
        np.testing.assert_allclose(
            cal[a], read(CAL)["fits"][old], atol=1e-12, rtol=1e-12
        )
    training_hashes = {
        token_hash(v["tokens"]) for e in dev for v in e["views"].values()
    }
    focal = read(FRAME)["rows"][8:]
    assert {r["target"] for r in focal}.isdisjoint(
        training_hashes | calibration_targets
    )
    assert {r["tag"] for r in focal}.isdisjoint(e["task"] for e in dev)
    keep(
        FITTED,
        dict(
            protocol=digest(PROTOCOL),
            models=models,
            calibrations=cal,
            development_tasks=len(dev),
            training_donors=len(targets),
            calibration_arrivals=len(truth),
            calibration_unique=len(by_id),
            sources={
                str(f): digest(f)
                for f in (path, FIT, CAL_FORECASTS, CAL_LABELS, CAL, FIT_MS)
            },
        ),
    )


def matched_choice(gap, parity, gains, lexical):
    action = choose(gap, gains, parity)
    net = np.asarray(gains) - [max(0, -gap), max(0, gap)]
    if min(net) > 0 and abs(net[0] - net[1]) <= 1e-9 and lexical[0] != lexical[1]:
        return 1 if lexical[0] > lexical[1] else 3
    return action


def lock():
    fit_data, ms = read(FITTED), read(FIT_MS)
    assert fit_data["protocol"] == digest(PROTOCOL)
    rows = read(FRAME)["rows"][8:]
    old = read(ORIGINAL)
    assert old["frame"] == digest(FRAME)
    prior = checked("prior")
    out = []
    for i, (r, orig) in enumerate(zip(rows, old["rows"], strict=True), 8):
        assert all(r[k] == orig[k] for k in r) and orig["parity"] == i % 2
        views = private_rows(VIEWS / (r["tag"] + ".json.gz"))["views"]
        assert all(token_hash(v["tokens"]) == k for k, v in views.items())
        target = views[r["target"]]
        gains = {a: [] for a in ARMS}
        lexical = []
        for w, d in enumerate(r["ds"]):
            n = d["length"]
            assert n == prior[d["prior"]]["n"] == 2048 and len(target["tokens"]) == 4096
            assert d["prior"] == fingerprint(r["tag"], d["origin"], d["last"])
            assert len({r["target"], d["origin"], d["last"]}) == 3
            o, p = views[d["origin"]], views[d["last"]]
            failed = prior[d["prior"]]["failed"] / n
            vec = inputs(n, o, p, target, failed)
            # Replace the prior view and flip the outcome. A is invariant to both,
            # B is invariant to the outcome, C receives the actual completed count.
            np.testing.assert_array_equal(
                vec["origin"], inputs(n, o, o, target, 1 - failed)["origin"]
            )
            np.testing.assert_array_equal(
                vec["previous"], inputs(n, o, p, target, 1 - failed)["previous"]
            )
            lexical.append(full_similarity(o, target))
            for a in ARMS:
                raw = n / 4096 * (1 - fraction(fit_data["models"][a], vec[a]))
                calibrated = np.interp(raw, *fit_data["calibrations"][a])
                est = float(
                    ms["offset"] + ms["slope"] * np.clip(calibrated, 0, n / 4096)
                )
                gains[a].append(est)
            for a, k in (("previous", "metadata"), ("feedback", "history")):
                np.testing.assert_allclose(
                    gains[a][-1], orig["estimates"][w][k], atol=1e-10
                )
        np.testing.assert_allclose(lexical, orig["full"])
        decisions = {}
        for mode, gap in (("replay", r["gap"]), ("equal", 0)):
            choices = {a: matched_choice(gap, i % 2, gains[a], lexical) for a in ARMS}
            choices.update({k: orig["choices"][mode][k] for k in PAIRS[-1]})
            decisions[mode] = choices
        out.append(
            dict(
                issue=r["tag"],
                repo=r["repo"],
                gap=r["gap"],
                choices=decisions,
                gains=gains,
                ids=[fingerprint(d["origin"], r["target"]) for d in r["ds"]],
            )
        )
    keep(
        CHOICES,
        dict(
            fit=digest(FITTED),
            frame=digest(FRAME),
            original=digest(ORIGINAL),
            prior=digest(OUT / "openhands-confirm-prior-raw.json"),
            rows=out,
        ),
    )


def interval(values):
    s = bootstrap(values)
    return dict(mean=s["mean"], interval95=s["paper_bootstrap_95"])


def prediction_report():
    _, heldout = roster()
    models = read(FITTED)["models"]
    by_arm = {a: [] for a in ARMS}
    with np.load(verified("history")) as past, np.load(verified("reveal")) as focal:
        for e in heldout:
            vecs = [nested(v) for v in features(e, past)]
            observed = [
                int(np.count_nonzero(focal[e["id"] + "/" + w] > TAU)) for w in "AB"
            ]
            for a in ARMS:
                errs = [
                    abs(e["length"] * fraction(models[a], v[a]) - y)
                    for v, y in zip(vecs, observed, strict=True)
                ]
                by_arm[a].append(float(np.mean(errs)))
    return dict(
        issues=len(heldout),
        donors=2 * len(heldout),
        mae_rows={a: interval(v) for a, v in by_arm.items()},
        reductions={
            b + "_over_" + a: interval(np.subtract(by_arm[a], by_arm[b]))
            for a, b in PAIRS[:2]
        },
    )


def summarize(records):
    values = [r["saved_ms"] for r in records if r["saved_ms"] is not None]
    missing = [r["issue"] for r in records if r["saved_ms"] is None]
    kinds = Counter(r["kind"] for r in records)
    return dict(
        issues=len(records),
        action_counts=dict(kinds),
        wins=sum(x > 0 for x in values),
        losses=sum(x < 0 for x in values),
        missing=missing,
        known_sum_ms=sum(values),
        known_mean_ms=sum(values) / len(values) if values else None,
        missing_mean_needed_to_break_even_ms=-sum(values) / len(missing)
        if missing
        else None,
        all_issue_saving_ms=None if missing else interval(values),
    )


def transition(before, after):
    if before == after:
        return "same"
    modes = ("fresh", "verify")
    left, right = modes[before % 2], modes[after % 2]
    if left == right:
        return "donor_switch" if left == "verify" else "fresh_worker_switch"
    return left + "_to_" + right


def archived_bank():
    bank = {}
    for stage in ("focal0", "focal1"):
        rows = checked(stage)
        assert rows.keys().isdisjoint(bank)
        bank.update(rows)
    return bank


def price(choices, bank):
    summary, details, quality = {}, {}, {}
    for mode in ("replay", "equal"):
        quality[mode] = {}
        summary[mode], details[mode] = {}, {}
        for a, b in PAIRS:
            records = []
            for r in choices["rows"]:
                aa, bb = (r["choices"][mode][k] for k in (a, b))
                gains = [gain(bank[k]) if k in bank else None for k in r["ids"]]
                gap = r["gap"] if mode == "replay" else 0
                v = cost_difference(aa, bb, gap, gains)
                records.append(
                    dict(
                        issue=r["issue"],
                        actions=[aa, bb],
                        kind=transition(aa, bb),
                        saved_ms=None if v is None else float(np.median(v)),
                        missing_routes=sorted(
                            {
                                r["ids"][x // 2]
                                for x in (aa, bb)
                                if x % 2 and r["ids"][x // 2] not in bank
                            }
                        )
                        if aa != bb
                        else [],
                    )
                )
            key = b + "_over_" + a
            summary[mode][key] = summarize(records)
            details[mode][key] = records
        for a in (*ARMS, *PAIRS[-1]):
            flags = []
            for r in choices["rows"]:
                x = r["choices"][mode][a]
                hit = bank.get(r["ids"][x // 2])
                flags.append(
                    True
                    if x % 2 == 0
                    else (None if hit is None else hit["quality"]["anchor"]["same_top"])
                )
            quality[mode][a] = dict(
                covered=sum(v is not None for v in flags), mismatches=flags.count(False)
            )
    return dict(summary=summary, per_issue=details, next_token=quality)


def report():
    choices = read(CHOICES)
    assert choices["fit"] == digest(FITTED) and choices["original"] == digest(ORIGINAL)
    keep(
        RESULTS,
        dict(
            choices=digest(CHOICES),
            **price(choices, archived_bank()),
            prediction=prediction_report(),
            focal={
                s: digest(OUT / f"openhands-confirm-{s}-raw.json")
                for s in ("focal0", "focal1")
            },
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "lock", "report"))
    {"fit": fit, "lock": lock, "report": report}[parser.parse_args().stage]()
