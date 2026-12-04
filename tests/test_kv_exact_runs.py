import unittest

try:
    import numpy as np
    from analysis.kv_exact_runs import ARMS, features, frozen_choices, matching_runs
    from analysis.kv_exact_runs_report import summarize
except ImportError:
    np = None


@unittest.skipIf(np is None, "requires the scientific Python environment")
class ExactRuns(unittest.TestCase):
    def setUp(self):
        def prompt(context):
            return {"tokens":context+[9,8,7,6], "start":41, "question":[43]}
        p = list(range(40))
        q = list(range(90,130))
        self.target = prompt(p[:10]+q[10:30]+p[30:])
        self.ep = dict(length=2,donors=[prompt(p),prompt(q)],primes=[prompt(p),prompt(q)])

    def test_worker_specific_runs_exclude_delimiter(self):
        a,b = self.ep["primes"]
        self.assertEqual(matching_runs(self.target["tokens"][:40],a["tokens"][:40]),(10,10))
        self.assertEqual(matching_runs(self.target["tokens"][:40],b["tokens"][:40]),(0,0))
        view = features(self.ep, self.target, 0, None, 1)
        np.testing.assert_array_equal(view["head"], [.25,.25])
        np.testing.assert_array_equal(view["tail"], [.25,.25])
        self.assertNotIn("l1",view)

    def test_only_history_models_can_respond_to_previous_l1(self):
        models = {}
        for name, columns in ARMS.items():
            models[name] = dict(columns=columns, weights=[int(c=="l1") for c in columns], offset=0)
        fitted = dict(models=models, scale=1)
        before = frozen_choices(self.ep,self.target,np.array([[3,4],[0,0]]),fitted)
        self.ep["target_outcome"] = [[100,100],[0,0]]
        after = frozen_choices(self.ep,self.target,np.array([[0,0],[3,4]]),fitted)
        self.assertEqual([name for name in ARMS if before[name]!=after[name]], ["metadata_l1","exact_l1"])
        self.assertTrue(set(ARMS["exact_l1"]) - set(ARMS["exact"]) == {"l1"})

    def test_gains_and_family_weights(self):
        rows = []
        for family, gain in (("A",2),("B",-1)):
            for _ in range(2):
                rows.append(dict(family=family,token_id=family,chosen=dict(exact=0,exact_l1=1),
                                 costs=dict(metadata=10,metadata_l1=10,exact=10,exact_l1=10-gain),
                                 active=[10,10-gain]))
        summary = summarize(rows)
        self.assertEqual(summary["paired"]["l1_after_exact"]["mean"],.5)
        self.assertEqual(summary["wins_ties_losses"],[2,0,2])
