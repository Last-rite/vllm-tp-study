"""Quantify placement's share of full service in the counterbalanced H100 experiment."""
from itertools import product
from statistics import mean, median

from analysis.kv_cache_residency import digest, read
from analysis.kv_overnight_screen import OUT, atomic_json


def sensitivity(gains):
    changed = [abs(gain) for gain in gains if gain]
    observed = abs(sum(gains))
    permutations = list(product((-1, 1), repeat=len(changed)))
    extreme = sum(abs(sum(s * g for s, g in zip(signs, changed))) >= observed - 1e-10
                  for signs in permutations)
    omission_means = [(sum(gains) - gain) / (len(gains) - 1) for gain in gains]
    return dict(leave_one_out_min=min(omission_means), leave_one_out_max=max(omission_means),
                sign_flip_two_sided=extreme / len(permutations), enumerated=len(permutations))


def calculate():
    names = ['physical-swap-result', 'row-history-lock', 'physical-swap-device-0', 'physical-swap-device-1']
    result, lock, gpu0, gpu1 = [read(OUT / (name + '.json')) for name in names]
    assert gpu0['uuid'] != gpu1['uuid']
    choices = lock['arms']['development_median']['rows']
    family = result['metrics']['wall_ms']['family']
    arms = ('signed_metadata', 'row_metadata', 'mse')
    measurements = {arm: [] for arm in arms}
    for case, left, right in zip(choices, gpu0['rows'], gpu1['rows'], strict=True):
        assert case['id'] == left['id'] == right['id']
        # Positive gap means donor B is faster. The original triplet estimator removes common timing drift.
        gap = family[case['id']]['gap']
        for arm in arms:
            worker = case['choices'][arm]
            duration = mean(median(s['wall_ms'] for t in device['samples'] for s in t
                                   if s['worker'] == 'AB'[worker]) for device in (left, right))
            excess = max(0, gap * (1 - 2 * worker))
            measurements[arm].append((duration, excess))
    out = {}
    for arm, values in measurements.items():
        full = mean(v[0] for v in values)
        headroom = mean(v[1] for v in values)
        savings = [v[1] - hist[1] for v, hist in zip(values, measurements['mse'])]
        out[arm] = dict(mean_selected_prefill_ms=full, mean_recoverable_ms=headroom,
                        oracle_fraction_of_prefill_pct=100 * headroom / full)
        if arm != 'mse':
            saved = mean(savings)
            expected = result['metrics']['wall_ms']['effects'][arm]['savings_ms']['mean']
            assert abs(saved - expected) < 1e-10
            out[arm].update(incremental_ms=saved, incremental_pct_of_prefill=100 * saved / full,
                            fraction_of_available_headroom_pct=100 * saved / headroom, **sensitivity(savings))
    return dict(families=len(choices), arms=out,
                sources={name: digest(OUT / (name + '.json')) for name in names})


if __name__ == '__main__':
    result = calculate()
    atomic_json(OUT / 'measured-headroom.json', result)
    print(result['arms'])
