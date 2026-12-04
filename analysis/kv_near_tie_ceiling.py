"""Bound what any placement policy can gain by overriding small forecast-work gaps."""
from analysis.kv_cache_residency import digest, read
from analysis.kv_exact_tie_ceiling import available, independent_price, percentile_key, send, trial_inputs
from analysis.kv_overnight_screen import OUT, atomic_json


MARGINS_MS = (0, 0.5, 2, 8, 32, 128, 256)
STATE_LIMIT = 1_000_000


def valid_route(rows, route, margin):
    state = ((), ())
    for (arrival, _, cost, forecast), worker in zip(rows, route, strict=True):
        live, options = available(state, arrival, margin)
        if worker not in options:
            return False
        state, _ = send(live, worker, arrival, cost[worker], forecast)
    return True


def lower_bound(rows, index, live, elapsed):
    ends = [q[-1][1] if q else 0 for q in live]
    optimistic = [
        min(max(0, ends[w] - arrival) + costs[w] for w in (0, 1))
        for arrival, _, costs, _ in rows[index:]
    ]
    return percentile_key((elapsed + optimistic)[4:])


def best_route(rows, margin, incumbent, limit=STATE_LIMIT):
    assert valid_route(rows, incumbent, margin)
    best = list(incumbent)
    value = independent_price(rows, best)
    visited = pruned = leaves = 0
    interrupted = False

    def search(index, state, elapsed, prefix):
        nonlocal best, value, visited, pruned, leaves, interrupted
        if visited >= limit:
            interrupted = True
            return
        visited += 1
        if index == len(rows):
            leaves += 1
            key = percentile_key(elapsed[4:])
            if key < value:
                value, best = key, list(prefix)
            return
        arrival, _, costs, forecast = rows[index]
        live, options = available(state, arrival, margin)
        if lower_bound(rows, index, live, elapsed) >= value:
            pruned += 1
            return
        for worker in sorted(options, key=lambda w: w != best[index]):
            new_state, latency = send(live, worker, arrival, costs[worker], forecast)
            search(index + 1, new_state, elapsed + [latency], prefix + [worker])
            if interrupted:
                break

    search(0, ((), ()), [], [])
    assert valid_route(rows, best, margin)
    assert value == independent_price(rows, best)
    return dict(complete=not interrupted, visited=visited, pruned=pruned, leaves=leaves,
                feasible_p95_ms=value / 1e8, route=best)


def run():
    zero = read(OUT/'exact-tie-ceiling-results.json')
    trials = []
    for (trial, rows, *_), original in zip(trial_inputs(), zero['trials'], strict=True):
        assert trial['seed'] == original['seed']
        base = original['ordinary']['signed_metadata']['p95_ms']
        incumbent = original['ordinary']['signed_metadata']['route']
        conditions = []
        for margin in MARGINS_MS:
            found = best_route(rows, round(margin * 1e6), incumbent)
            if margin == 0:
                assert found['complete'] and abs(found['feasible_p95_ms'] - original['tie_tree']['best_observed_p95_ms']) < 1e-7
            incumbent = found['route']
            saved = base - found['feasible_p95_ms']
            conditions.append(dict(margin_ms=margin, attained_saving_ms=saved, attained_saving_percent=100*saved/base, **found))
        trials.append(dict(seed=trial['seed'], fold=trial['fold'], baseline_p95_ms=base, conditions=conditions))
    return dict(protocol=digest(OUT/'near-tie-ceiling-protocol.md'), exact_tie=digest(OUT/'exact-tie-ceiling-results.json'),
                state_limit_per_condition=STATE_LIMIT, trials=trials)


if __name__ == '__main__':
    result = run()
    atomic_json(OUT/'near-tie-ceiling-results.json', result)
    for trial in result['trials']:
        print(trial['seed'], [(r['margin_ms'], r['complete'], r['visited'], round(r['attained_saving_percent'], 3))
                              for r in trial['conditions']])
