import unittest

try:
    import numpy as np
    from analysis.kv_position_history import designs, row_terms
except ImportError:
    row_terms = None


@unittest.skipIf(row_terms is None, "requires scientific Python environment")
class PositionHistory(unittest.TestCase):
    def test_shuffling_preserves_distribution(self):
        drift = np.arange(12.)
        dist, pos = row_terms(drift)
        shuffled_dist, shuffled_pos = row_terms(drift, np.arange(12)[::-1])
        np.testing.assert_array_equal(dist, shuffled_dist)
        self.assertGreater(pos[0], 0)
        self.assertLess(shuffled_pos[0], 0)

    def test_swapping_workers_and_changing_future_action(self):
        def prompt(prefix):
            return {"tokens":prefix+[99,98], "start":len(prefix)}
        a,b = prompt([1,2]),prompt([3])
        ep = dict(request="test",target=prompt([1]),donors=[a,b],primes=[b,a])
        history = {("test",0):np.arange(12.), ("test",1):np.arange(12.)[::-1]}
        before = designs(ep,history,1.)
        ep.update(donors=[b,a],primes=[a,b])
        ep["target"]["tokens"][-1] = 401
        after = designs(ep,{("test",w):history["test",1-w] for w in (0,1)},1.)
        for arm in before:
            np.testing.assert_array_equal(before[arm],-after[arm])
