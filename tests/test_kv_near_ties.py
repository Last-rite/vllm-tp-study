import unittest

from analysis.kv_exact_tie_ceiling import available, independent_price, send
from analysis.kv_near_tie_ceiling import best_route, lower_bound
from analysis.kv_pin_pressure import Ledger


class QueueAndStorage(unittest.TestCase):
    def test_margin_never_overrides_sole_idle(self):
        self.assertEqual(available((((0, 5, 8),), ()), 2, 1000)[1], (1,))
        busy = (((0, 5, 8),), ((1, 6, 12),))
        self.assertEqual(available(busy, 2, 4)[1], (0,))
        self.assertEqual(available(busy, 2, 5)[1], (0, 1))

    def test_branch_bound_equals_independent_enumeration(self):
        # Make most choices deterministic. Distributed bursts yield idle or nearly tied options.
        rows = [(i * 2, 0, [4 + i % 3, 4 + (i + 1) % 3], 5) for i in range(32)]
        margin = 1
        best = None
        route = None
        def visit(index, state, prefix):
            nonlocal best, route
            if index == len(rows):
                value = independent_price(rows, prefix)
                if best is None or value < best:
                    best, route = value, list(prefix)
                return
            arrival, _, costs, forecast = rows[index]
            live, options = available(state, arrival, margin)
            for w in options:
                new, _ = send(live, w, arrival, costs[w], forecast)
                visit(index + 1, new, prefix + [w])
        visit(0, ((), ()), [])
        found = best_route(rows, margin, route)
        self.assertTrue(found['complete'])
        self.assertEqual(round(found['feasible_p95_ms'] * 1e8), best)
        self.assertLessEqual(lower_bound(rows, 0, ((), ()), []), best)
        capped = best_route(rows, margin, route, limit=0)
        self.assertFalse(capped['complete'])

    def test_deduplicate_generation_until_last_completion(self):
        ledger = Ledger()
        old, new = ['src', None, 10], ['src', None, 20]
        ledger.reserve(0, 0, [('key', old)])
        ledger.reserve(1, 0, [('key', old)])
        ledger.sample(1, [{'key': old}, {}], True)
        ledger.sample(2, [{'key': new}, {}], True)
        ledger.finish(0, 0)
        ledger.sample(3, [{'key': new}, {}], False)
        self.assertEqual(ledger.extra, [10, 0])
        ledger.finish(1, 0)
        ledger.sample(4, [{'key': new}, {}], False)
        d = ledger.stats(128 * 1024)
        self.assertEqual(d['peak_simultaneous_pair_mib'], 1.25)
        self.assertEqual(d['time_average_extra_rows_by_worker'], [5, 0])
        self.assertEqual(d['time_any_extra_fraction'], 0.5)
