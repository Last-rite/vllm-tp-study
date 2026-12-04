import unittest

try:
    import numpy as np
    from analysis.kv_verifier_margin import design, score_history
except ImportError:
    design = None


@unittest.skipIf(design is None, "requires scientific Python environment")
class MarginHistoryTest(unittest.TestCase):
    def test_equality_passes_and_extremes_are_capped(self):
        failed, margin = score_history(np.array([0.,1.,2.,100.]), 1.)
        self.assertEqual(failed,0.5)
        self.assertEqual(margin,5.)

    def test_features_use_past_score_and_ignore_future_action(self):
        def prompt(prefix):
            return {"tokens": prefix+[4,5,99], "start":len(prefix)}
        a,b=prompt([3]),prompt([1,2])
        ep=dict(request="r",target=prompt([1]),donors=[a,b],primes=[b,a])
        prior={key:{("r",0):np.array([1.,1.]), ("r",1):np.array([0.,0.])}
               for key in ("s","e","mean_abs_drift")}
        scale={"l1":1., "mse":2.}
        ref=design(ep,prior,1.,scale)
        self.assertEqual(ref[7],0.)
        self.assertEqual(ref[8],1.)
        ep["target"]["tokens"][-1] = 17
        np.testing.assert_array_equal(design(ep,prior,1.,scale),ref)
        ep.update(donors=[b,a],primes=[a,b])
        swapped={k:{("r",w):v["r",1-w] for w in (0,1)} for k,v in prior.items()}
        np.testing.assert_array_equal(design(ep,swapped,1.,scale),-ref)
