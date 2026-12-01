import unittest
try:
    import numpy as np
    from analysis.kv_history_sweep import decision_record, grid, past_features
    from analysis.kv_history_requests import variants
    from analysis.kv_history_report import paired
except ImportError:
    np = None


@unittest.skipIf(np is None,"requires the local E1 scientific Python environment")
class HistorySweep(unittest.TestCase):
    def setUp(self):
        def prompt(c,q):
            tokens=[c,2,3,4,5]+q
            return {"tokens":tokens,"start":1,"question":list(range(5,len(tokens)))}
        self.ep={"target":prompt(10,[11]),"donors":[prompt(12,[]),prompt(13,[])],
                 "primes":[prompt(14,[15]),prompt(16,[17])],"length":4}
        self.prior=np.ones((2,4,3))
        self.prior[0,:,0]=[0,0,2,2]
        self.prior[1,:,0]=2

    def test_unique_designs_and_transforms(self):
        arms=list(grid())
        self.assertEqual(len({k for k,_ in arms}),509)
        self.assertEqual(len({cols for _,cols in arms}),509)
        f=past_features(self.ep,self.ep["target"],0,4,self.prior,1,{"mse":1,"l1":1})
        np.testing.assert_allclose(f["neighbors"],[1/3,1/3,2/3,2/3])
        np.testing.assert_array_equal(f["qdiff*mse"],f["mse"])
        one=past_features(self.ep,self.ep["target"],0,1,self.prior,1,{"mse":1,"l1":1})
        self.assertEqual(one["neighbors"][0],0)

    def test_matched_count_and_cold_fallback(self):
        cold={"columns":["offset"],"weights":[0],"offset":0}
        hot={"columns":["bit"],"weights":[5],"offset":-2}
        fit={"selected":"bit/none","tau":1,"scales":{"mse":1,"l1":1},
             "models":{"bit/none":hot,"margin+mse/q":hot,"cold":cold,"public":cold}}
        r=decision_record(self.ep,self.ep["target"],self.prior,fit,(.75,1,""),[])
        self.assertEqual(r["counts"],[3,4])
        self.assertEqual(set(r["chosen"].values()),{1})
        a=decision_record(self.ep,self.ep["target"],self.prior,fit,(1,1,"AB"),[])
        self.ep["sealed_target_scores"]=[100,0]
        self.assertEqual(a,decision_record(self.ep,self.ep["target"],self.prior,fit,(1,1,"AB"),[]))

    def test_changed_requests_keep_passage_and_do_not_replay_primes(self):
        v=dict(variants(self.ep,0,[21]*128))
        self.assertEqual(len(v),6)
        self.assertEqual(v["recurrent_repeat"]["tokens"],[14,2,3,4,5,17])
        for p in v.values():
            self.assertEqual(p["tokens"][p["start"]:p["start"]+4],[2,3,4,5])
            self.assertNotIn(p["tokens"],[q["tokens"] for q in self.ep["primes"]])
        self.assertEqual(paired([0]*8)["family_bootstrap_95"],[0.,0.])
