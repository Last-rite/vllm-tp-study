"""CPU placement for one immutable dense-origin donor per replica in the paired pilot.

route() reads a request and replica snapshots. Scoring and service calibration are
frozen callables. Verifier outputs enter the next snapshot through History only.
"""
from dataclasses import dataclass, replace
import math
from typing import Callable


@dataclass(frozen=True)
class Request:
    id: str
    split: str
    arrival_ms: float
    tokens: tuple[int, ...]
    mandatory_fresh: frozenset[int]
    question: frozenset[int] | None = None


@dataclass(frozen=True)
class Measurement:
    target: int
    source: int
    score: float
    mse: float | None


@dataclass(frozen=True)
class Completion:
    request_id: str
    split: str
    worker: str
    generation: str
    ready_ms: float
    rows: tuple[Measurement, ...]


@dataclass(frozen=True)
class Prior:
    request_id: str
    split: str
    worker: str
    generation: str
    ready_ms: float
    row: Measurement
    question: frozenset[int] | None


@dataclass(frozen=True)
class Match:
    target: int
    source: int
    run_length: int
    offset_in_run: int
    preceding_jaccard: float | None
    prior: Prior | None = None


@dataclass(frozen=True)
class Replica:
    worker: str
    generation: str | None
    exact_prefix_len: int
    matches: tuple[Match, ...]
    wait_ms: float = 0
    batch_load: int = 1
    prefix_block_size: int = 1


@dataclass(frozen=True)
class Estimate:
    replica: Replica
    eligible: tuple[Match, ...]
    probabilities: tuple[float, ...]
    prefix: int
    history_rows: int
    active_rows: float
    ttft_ms: float


@dataclass(frozen=True)
class Decision:
    request: Request
    estimates: tuple[Estimate, ...]
    chosen: Estimate


def nonnegative(value, name):
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid {name}: {value}")
    return value


def overlap(a, b):
    if not a or not b:
        return None
    union = a | b
    return len(a & b) / len(union) if union else None


def visible(prior, request, replica, row):
    return (prior.ready_ms < request.arrival_ms and prior.request_id != request.id
            and prior.split == request.split and prior.worker == replica.worker
            and prior.generation == replica.generation and prior.row.source == row.source)


def route(request: Request, replicas: tuple[Replica, ...], *,
          probability: Callable[[Request, str, Match], float],
          service_ms: Callable[[Replica, int, int, int, float], float]) -> Decision:
    """service_ms receives replica (including batch load), N, exact, matched, expected active."""
    n = len(request.tokens)
    nonnegative(request.arrival_ms, "arrival")
    if not n or any(i < 0 or i >= n for i in request.mandatory_fresh):
        raise ValueError("invalid request length or mandatory positions")
    if not replicas or len({r.worker for r in replicas}) != len(replicas):
        raise ValueError("distinct replica IDs required")
    mandatory = request.mandatory_fresh | {n - 1}
    estimates = []
    for replica in sorted(replicas, key=lambda r: r.worker):
        if (not 0 <= replica.exact_prefix_len <= n or replica.batch_load < 0
                or replica.prefix_block_size < 1):
            raise ValueError("invalid prefix or batch load")
        prefix = min(replica.exact_prefix_len, min(mandatory))
        prefix -= prefix % replica.prefix_block_size
        eligible = []
        seen = set()
        probabilities = []
        for row in replica.matches if replica.generation is not None else ():
            if (not 0 <= row.target < n or row.source < 0 or
                    not 0 <= row.offset_in_run < row.run_length or
                    (row.preceding_jaccard is not None and not 0 <= row.preceding_jaccard <= 1)):
                raise ValueError("invalid donor alignment")
            if row.target < prefix or row.target in mandatory:
                continue
            if row.target in seen:
                raise ValueError("multiple alignments for one eligible target")
            seen.add(row.target)
            if row.prior is not None and not visible(row.prior, request, replica, row):
                raise ValueError("observation outside the pre-dispatch snapshot")
            p = probability(request, replica.worker, row)
            if not 0 <= p <= 1:
                raise ValueError("invalid reuse probability")
            probabilities.append(p)
            eligible.append(row)
        active = n - prefix - math.fsum(probabilities)
        service = service_ms(replica, n, prefix, len(eligible), active)
        ttft = nonnegative(replica.wait_ms, "wait") + nonnegative(service, "service time")
        estimates.append(Estimate(replica, tuple(eligible), tuple(probabilities), prefix,
                                  sum(r.prior is not None for r in eligible), active, ttft))
    chosen = min(estimates, key=lambda e: (e.ttft_ms, e.replica.worker))
    return Decision(request, tuple(estimates), chosen)


@dataclass(frozen=True)
class FrozenLogit:
    """Two exported fits. Fold train-only centering/scaling into raw-feature coefficients."""
    cold: dict[str, float]
    history: dict[str, float]
    tau: float
    e0: float

    def __post_init__(self):
        if min(nonnegative(self.tau, "tau"), nonnegative(self.e0, "e0")) == 0:
            raise ValueError("positive training scales required")

    def __call__(self, request, worker, row):
        x = {"bias": 1., "run_length": row.run_length,
             "relative_offset": row.offset_in_run / max(1, row.run_length - 1),
             "absolute_shift": abs(row.target - row.source),
             "context_overlap": row.preceding_jaccard or 0.,
             "missing_context": float(row.preceding_jaccard is None),
             "missing_question": float(not request.question)}
        weights = self.cold
        prior = row.prior
        if prior is not None and prior.row.mse is not None:
            weights = self.history
            j = overlap(request.question, prior.question)
            r = math.log1p(prior.row.mse / self.e0)
            u = 1. - j if j is not None else 0.
            x.update(u=u, missing_question=float(j is None), previous_m=prior.row.score / self.tau - 1,
                     r=r, ur=u*r)
        z = math.fsum(weight * x[key] for key, weight in weights.items())
        if not math.isfinite(z):
            raise ValueError("invalid logit")
        exp = math.exp(-abs(z))
        return 1 / (1 + exp) if z >= 0 else exp / (1 + exp)


class History:
    """A single policy's completed observations, keyed by split, replica, generation and source."""
    def __init__(self):
        self._by_source = {}
        self._recorded = set()

    def record_selected(self, decision: Decision, event: Completion):
        request = decision.request
        estimate = decision.chosen
        identity = (request.split, request.id)
        if (event.split, event.request_id, event.worker, event.generation) != (
                request.split, request.id, estimate.replica.worker, estimate.replica.generation):
            raise ValueError("feedback must describe the dispatched request and donor")
        if identity in self._recorded:
            raise ValueError("duplicate completion")
        if nonnegative(event.ready_ms, "ready time") < request.arrival_ms:
            raise ValueError("completion precedes dispatch")
        expected = {(r.target, r.source) for r in estimate.eligible}
        measured = {(r.target, r.source) for r in event.rows}
        if expected != measured or len(measured) != len(event.rows):
            raise ValueError("feedback must cover each dispatched alignment once")
        for row in event.rows:
            nonnegative(row.score, "verifier score")
            if row.mse is not None:
                nonnegative(row.mse, "MSE")
        for row in event.rows:
            key = (event.split, event.worker, event.generation, row.source)
            self._by_source.setdefault(key, []).append(Prior(
                event.request_id, event.split, event.worker, event.generation, event.ready_ms,
                row, request.question))
        self._recorded.add(identity)

    def snapshot(self, request: Request, replica: Replica) -> Replica:
        matches = []
        for row in replica.matches if replica.generation is not None else ():
            key = (request.split, replica.worker, replica.generation, row.source)
            entries = (p for p in self._by_source.get(key, ()) if visible(p, request, replica, row))
            # Stable tie break if two earlier completions share one clock tick.
            prior = max(entries, default=None, key=lambda p: (
                p.ready_ms, p.request_id, p.row.target))
            matches.append(replace(row, prior=prior))
        return replace(replica, matches=tuple(matches))
