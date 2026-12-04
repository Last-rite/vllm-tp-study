import unittest

try:
    import numpy as np
    from analysis.kv_nano5_history_gate import difference
except ImportError:
    difference = None


@unittest.skipIf(difference is None, "requires scientific Python environment")
class HistoryGateTest(unittest.TestCase):
    def test_action_hidden_and_worker_swap_symmetric(self):
        def prompt(prefix, action):
            return {"tokens":prefix+[31,32,action],"start":len(prefix)}
        a,b=prompt([2],81),prompt([3,4],82)
        ep=dict(request="r",target=prompt([1,2],77),donors=[a,b],primes=[b,a])
        prior={("r",0):np.array([1.,2.]), ("r",1):np.array([5.,6.])}
        ref=difference(ep,prior,1.)
        ep["target"]=prompt([1,2],999)
        np.testing.assert_array_equal(ref,difference(ep,prior,1.))
        ep.update(donors=[b,a],primes=[a,b])
        np.testing.assert_array_equal(-ref,difference(ep,{("r",w):prior["r",1-w] for w in (0,1)},1.))
