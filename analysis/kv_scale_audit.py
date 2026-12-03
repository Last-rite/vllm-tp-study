"""Check the frame, fitted-data separation and where the historical veto could fire."""

from collections import Counter
from analysis.kv_scale_frame import PUB, WORK
from analysis.kv_cache_residency import read, digest
from analysis.kv_long_agent_external import keep
from analysis.kv_local_mode_transfer import DEST
from analysis.kv_overnight_screen import private_rows
from analysis.kv_recurrence_inputs import token_hash


def main():
    frames = read(PUB / "frame.json")["rows"]
    snaps = read(PUB / "snapshots.json")["rows"]
    dec = read(PUB / "decisions.json")
    tc = private_rows(WORK / "target-packet.json.gz")["cases"]
    old = read(DEST)["selected"]
    assert set(x["issue"] for x in frames).isdisjoint(x["issue"] for x in old)
    by_id = {x["id"]: x for x in snaps}
    assert len(by_id) == len({x["target"] for x in snaps}) == len(tc)
    assert len({x["id"] for x in dec["rows"]}) == len(dec["rows"])
    targets = {i["target"] for i in snaps}
    prior = private_rows(WORK / "prior-packet.json.gz")["cases"]
    assert not ({token_hash(v["tokens"]) for v in prior} & targets)
    assert all(v["gold"] for v in snaps)
    counts = Counter()
    lower = []
    frame_ids = {r["issue"] for r in frames}
    for d, e in zip(dec["rows"], tc, strict=True):
        assert e["id"] == d["id"] and e["id"] in frame_ids
        assert token_hash(e["tokens"]) == by_id[e["id"]]["target"]
        a = d["actions"]
        estimates = d["estimates"]
        gap = d["ordinary_difference_ms"]
        w = a["B"] // 2
        if a["B"] % 2:
            net = estimates[w]["metadata"] - max((-gap, gap)[w], 0.0)
            lower.append(net)
            counts["marginal_B_wins"] += 0 < net <= dec["margin"]
        if all(estimates):
            scores = [
                v["metadata"] - max(g, 0.0) for v, g in zip(estimates, (-gap, gap))
            ]
            counts["positive_text_ties"] += (
                min(scores) > 0 and abs(scores[0] - scores[1]) <= 1e-9
            )
        counts["observed_prior_workers"] += sum(
            v is not None and v["measured_prior"] for v in estimates
        )
        counts["can_cross_veto_width_some_load"] += sum(
            v is not None
            and v["measured_prior"]
            and v["metadata"] - v["history"] > dec["margin"]
            for v in estimates
        )
    keep(
        PUB / "audit.json",
        dict(
            targets=len(snaps),
            issues=len(frame_ids),
            repositories=dict(Counter(r["repo"] for r in frames)),
            before_frame=len(old),
            unseen_vs_mode_fit_and_pilot=True,
            unique_target_hashes=len(targets),
            prior_prompts_match_target_hashes=0,
            verified_B_count=len(lower),
            min_net_text_ms=min(lower),
            max_net_text_ms=max(lower),
            rule_counts=dict(counts),
            number_of_prior_packets=len(prior),
            rows_with_two_observed_priors=sum(
                sum(v is not None for v in x["histories"]) == 2 for x in snaps
            ),
            decisions=digest(PUB / "decisions.json"),
        ),
    )


if __name__ == "__main__":
    main()
