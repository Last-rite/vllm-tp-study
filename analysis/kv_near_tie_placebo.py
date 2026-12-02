"""Separate queue-placement headroom from donor-specific service-time differences."""
import numpy as np

from analysis.kv_cache_residency import digest, read
from analysis.kv_exact_tie_ceiling import policy, trial_inputs
from analysis.kv_near_tie_ceiling import best_route, MARGINS_MS
from analysis.kv_overnight_screen import OUT, atomic_json


def replacement(rows, service, kind):
    control = []
    for t, f, costs, forecast in rows:
        if kind == 'both_workers_identical':
            ns = round(sum(costs) / 2)
            costs = [ns, ns]
        elif kind == 'within_card_identical_donors':
            costs = [round(1e6 * np.mean(service[f, w, :])) for w in (0, 1)]
        else:
            raise ValueError(kind)
        control.append((t, f, costs, forecast))
    return control


def run():
    main = read(OUT/'near-tie-ceiling-results.json')
    trials = []
    for (trial, rows, service, mapping, _, choices), original in zip(trial_inputs(), main['trials'], strict=True):
        assert original['seed'] == trial['seed']
        signed = {f: int(c) ^ int(mapping[f]) for f, c in enumerate(choices['signed_metadata'])}
        controls = {}
        for kind in ('both_workers_identical', 'within_card_identical_donors'):
            control = replacement(rows, service, kind)
            base = policy(control, signed)
            incumbent = base['route']
            conditions = []
            for margin in MARGINS_MS:
                solved = best_route(control, round(margin * 1e6), incumbent)
                incumbent = solved['route']
                p95 = solved['feasible_p95_ms']
                conditions.append(dict(margin_ms=margin, attained_saving_percent=100*(1-p95/base['p95_ms']), **solved))
            controls[kind] = dict(baseline_p95_ms=base['p95_ms'], conditions=conditions)
        trials.append(dict(seed=trial['seed'], fold=trial['fold'], controls=controls))
    return dict(protocol=digest(OUT/'near-tie-placebo-protocol.md'), source=digest(OUT/'near-tie-ceiling-results.json'),
                trials=trials)


if __name__ == '__main__':
    out = run()
    atomic_json(OUT/'near-tie-placebo-results.json', out)
    for trial in out['trials']:
        print(trial['seed'], {k: [round(v['attained_saving_percent'], 3) for v in d['conditions']]
                              for k, d in trial['controls'].items()})
