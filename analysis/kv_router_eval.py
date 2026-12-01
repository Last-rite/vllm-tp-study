"""Local CPU integration. Run from the project root: python3 -m analysis.kv_router_eval -h."""
import argparse
import json
import math
from pathlib import Path

from harness.kv_router import (
    Completion, FrozenLogit, History, Match, Measurement, Replica, Request, overlap, route,
)


def read_request(data):
    tokens = tuple(data["token_ids"])
    anchors = set(data["anchor_positions"])
    positions = data.get("question_positions")
    if positions is not None and any(i < 0 or i >= len(tokens) for i in positions):
        raise ValueError("invalid question positions")
    question = frozenset(tokens[i] for i in positions) if positions else None
    return Request(data["id"], data["split"], data["arrival_ms"], tokens,
                   frozenset(anchors.union(data["mandatory_fresh"])), question)


def linear_cost(config):
    intercept = config["intercept_ms"]
    per_row = config["ms_per_expected_active_row"]
    if not all(math.isfinite(v) and v >= 0 for v in (intercept, per_row)):
        raise ValueError("invalid timing stub")
    return lambda replica, n, prefix, matched, active: intercept + per_row * active


def fixture_decision(public_request, public_replicas, timing_stub):
    """The Appendix A adapter deliberately bypasses both alignment and learned scoring."""
    request = read_request(public_request)
    if request.split != "fixture":
        raise ValueError("injected probabilities apply only to the synthetic fixture")
    replicas = []
    probabilities = {}
    for name, data in public_replicas.items():
        matches = []
        if data["generation"] is not None:
            if data["last_observation_ready_ms"] >= request.arrival_ms:
                raise ValueError("fixture probabilities require earlier observations")
            for target, source, p in zip(public_request["matched_positions"], data["source_rows"],
                                         data["injected_pass_probability"], strict=True):
                matches.append(Match(target, source, 1, 0, None))
                probabilities[name, target] = p
        replicas.append(Replica(name, data["generation"], public_request["exact_prefix_len"],
                                tuple(matches), data["wait_ms"]))
    return route(request, tuple(replicas), probability=lambda req, worker, row: probabilities[worker, row.target],
                 service_ms=linear_cost(timing_stub))


def decision_record(decision):
    return {
        "request": decision.request.id, "split": decision.request.split,
        "arrival_ms": decision.request.arrival_ms, "prompt_length": len(decision.request.tokens),
        "workers": {e.replica.worker: {
            "generation": e.replica.generation, "exact_prefix_len": e.prefix,
            "eligible_count": len(e.eligible), "wait_ms": e.replica.wait_ms, "batch_load": e.replica.batch_load,
            "estimated_active_rows": e.active_rows, "estimated_ttft_ms": e.ttft_ms,
        } for e in decision.estimates},
        "selected_worker": decision.chosen.replica.worker,
        "selected_generation": decision.chosen.replica.generation,
    }


def fixture_report(stage, data):
    decision = fixture_decision(data["request"], data["pre_dispatch"], data["timing_stub"])
    if stage == "decision":
        return decision_record(decision)

    sealed = data["sealed_offline_outcomes"]
    tau = sealed["tau"]
    if not math.isfinite(tau) or tau <= 0:
        raise ValueError("positive frozen gate required")
    candidates = {}
    live = History()
    feedback = []
    for estimate in decision.estimates:
        replica = estimate.replica
        aligned = tuple(Measurement(row.target, row.source, score, None) for row, score in zip(
            estimate.eligible, sealed[replica.worker]["fresh_score"], strict=True))
        if any(not math.isfinite(r.score) or r.score < 0 for r in aligned):
            raise ValueError("invalid verifier score")
        event = Completion(decision.request.id, decision.request.split, replica.worker,
                           replica.generation, sealed["ready_ms"], aligned)
        if estimate == decision.chosen:
            live.record_selected(decision, event)
            feedback.append(replica.generation)
        passed = {r.target for r in aligned if r.score <= tau}
        active = [i for i in range(estimate.prefix, len(decision.request.tokens)) if i not in passed]
        if stage == "executor":
            candidates[replica.worker] = {
                "generation": replica.generation, "active_upper_rows": active,
                "causal_keys": {str(i): list(range(i + 1)) for i in active},
            }
        elif stage == "verifier":
            candidates[replica.worker] = {
                "generation": replica.generation,
                "rows": [dict(target=r.target, source=r.source, s=r.score,
                              pass_bit=int(r.score <= tau)) for r in aligned],
            }
        else:
            raise ValueError("unknown fixture stage")
    return {"request": decision.request.id, "stage": stage, "ready_ms": sealed["ready_ms"],
            "workers": candidates, "live_feedback_generations": feedback}


def aligned_replica(name, data, request):
    """Accept supplied passage spans; verify tokens before trusting any aligned source row."""
    matches = []
    if data["generation"] is not None:
        donor = data["source_token_ids"]
        for span in data["spans"]:
            t, s, length = (span[key] for key in ("target_start", "source_start", "length"))
            if (min(t, s) < 0 or length <= 0 or t + length > len(request.tokens) or
                    s + length > len(donor) or request.tokens[t:t+length] != tuple(donor[s:s+length])):
                raise ValueError("span outside prompt/donor or unequal token IDs")
            context = overlap(set(request.tokens[max(0, t-32):t]), set(donor[max(0, s-32):s]))
            matches.extend(Match(t+i, s+i, length, i, context) for i in range(length))
    block_size = data["prefix_block_size"] if data["exact_prefix_len"] else 1
    return Replica(name, data["generation"], data["exact_prefix_len"], tuple(matches),
                   data["wait_ms"], data.get("batch_load", 1), block_size)


def replay(records, config):
    """Yield each prediction immediately. Completion input is selected feedback only."""
    model = FrozenLogit(**config["probability"])
    timing = linear_cost(config["timing_stub"])
    history = History()
    pending = {}
    seen = set()
    previous_arrival = -math.inf
    for record in records:
        if record["type"] == "arrival":
            request = read_request(record["request"])
            key = (request.split, request.id)
            if request.arrival_ms < previous_arrival or key in seen:
                raise ValueError("arrivals must be ordered with unique IDs within each split")
            previous_arrival = request.arrival_ms
            seen.add(key)
            replicas = tuple(history.snapshot(request, aligned_replica(name, data, request))
                             for name, data in record["workers"].items())
            decision = route(request, replicas, probability=model, service_ms=timing)
            pending[key] = decision
            prediction = decision_record(decision)
            for e in decision.estimates:
                worker = prediction["workers"][e.replica.worker]
                worker["history_rows"] = e.history_rows
                worker["predicted_rows"] = [
                    {"target": row.target, "source": row.source, "p": p,
                     "prior_ready_ms": row.prior.ready_ms if row.prior is not None else None}
                    for row, p in zip(e.eligible, e.probabilities, strict=True)
                ]
            yield prediction
        elif record["type"] == "completion":
            event = Completion(record["request_id"], record["split"], record["worker"],
                               record["generation"], record["ready_ms"],
                               tuple(Measurement(row["target"], row["source"], row["s"], row["e"])
                                     for row in record["rows"]))
            key = (event.split, event.request_id)
            if event.ready_ms < previous_arrival:
                raise ValueError("late input: deliver completed events before subsequent arrivals")
            if key not in pending:
                raise ValueError("completion has no pending dispatch")
            history.record_selected(pending[key], event)
            del pending[key]
        else:
            raise ValueError("unknown replay record type")


def demo_episode():
    """One deterministic synthetic two-context episode for testing the real span interface."""
    passage = list(range(20, 28))
    return {"type": "arrival", "family": "synthetic-interface-only",
            "request": {"id": "demo-01", "split": "fixture", "arrival_ms": 4,
                        "token_ids": [12] + passage + [99], "mandatory_fresh": [9],
                        "anchor_positions": [9], "question_positions": [9]},
            "workers": {name: {"generation": f"{name}-01", "exact_prefix_len": 0,
                               "source_token_ids": context + passage,
                               "spans": [{"target_start": 1, "source_start": len(context), "length": 8}],
                               "wait_ms": 0, "batch_load": 1}
                        for name, context in (("A", [10]), ("B", [13, 14]))}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    for stage in ("decision", "executor", "verifier"):
        commands.add_parser(stage).add_argument("fixture", type=Path)
    commands.add_parser("demo-episode")
    real = commands.add_parser("replay")
    real.add_argument("events", type=Path)
    real.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "replay":
        config = json.loads(args.config.read_text())
        with args.events.open() as f:
            for prediction in replay((json.loads(line) for line in f if line.strip()), config):
                print(json.dumps(prediction, sort_keys=True), flush=True)
    elif args.stage == "demo-episode":
        print(json.dumps(demo_episode(), sort_keys=True))
    else:
        report = fixture_report(args.stage, json.loads(args.fixture.read_text()))
        print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
