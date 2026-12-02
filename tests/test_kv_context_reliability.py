from collections import deque
from copy import deepcopy
import unittest

from analysis.kv_context_reliability import LOCK, labels, predict, read, split_eval
from analysis.kv_queued_service import Job, Request, backlog, run
from analysis.kv_nano5_history_gate import context_features


class ContextReliability(unittest.TestCase):
    def test_heldout_times_cannot_change_decisions(self):
        rows = read(LOCK)["rows"]
        repo = rows[0]["repo"]
        train = [r for r in rows if r["repo"] != repo]
        test = [r for r in rows if r["repo"] == repo]
        actual = labels()
        model, first = split_eval(train,test,actual)
        for r in test:
            actual[r["task"]]["ms"] = [5000.,0.1]
        changed, second = split_eval(train,test,actual)
        self.assertEqual(model,changed)
        self.assertEqual([r["routes"] for r in first],[r["routes"] for r in second])
        self.assertEqual([r["gaps"] for r in first],[r["gaps"] for r in second])
        with self.assertRaises(AssertionError):
            split_eval(train+test,test,actual)

    def test_worker_swap_and_fallback(self):
        model = dict(beta=[.2,.4],alpha=[.5,.7])
        for r in read(LOCK)["rows"]:
            routes, gaps = predict(r,model)
            if not r["covered"]:
                self.assertTrue(all(value==r["base"] for name,value in routes.items() if name!="close"))
                continue
            swap = deepcopy(r)
            for key in ("q","age"):
                swap[key].reverse()
            for pair in swap["forecasts"].values():
                pair.reverse()
            for key in ("ref","base","close"):
                swap[key] = 1-swap[key]
            rev, rev_gaps = predict(swap,model)
            self.assertEqual(rev,{key:1-v for key,v in routes.items()})
            self.assertEqual(rev_gaps,{key:-v for key,v in gaps.items()})

    def test_suffix_is_invisible_to_latest_prefix_similarity(self):
        src = {"start":2,"tokens":[4,5,6,7]}
        cur = {"start":3,"tokens":[4,4,1,9]}
        self.assertEqual(context_features(cur,src)[1],1/3)
        self.assertEqual(context_features(cur,src),context_features({**cur,"tokens":[4,4,1,8,8]},src))


class WaitingWork(unittest.TestCase):
    def test_cost_only_for_waiters_and_no_future_service_leak(self):
        r = Request(0,(10.,10.),(15.,15.),(30.,30.))
        other = Request(0,r.metadata,r.history,(99.,99.))
        # At t=5 both worlds have the same one running job and one waiting job.
        # Future end times are accessible only to the clock and diagnostic.
        for job in (r,other):
            q = deque([Job(0,job,0.,job.measured[0]),Job(0,job,job.measured[0],2*job.measured[0])])
            self.assertEqual(backlog(q,5.,"metadata"),15.)
            self.assertEqual(backlog(q,5.,"history"),20.)
            self.assertEqual(backlog(q,5.,"known_waiting_cost"),5.+job.measured[0])
            q.pop()
            self.assertEqual(backlog(q,15.,"history"),0.)

    def test_same_forecasts_yield_same_schedule(self):
        tasks = [Request(0,(45.,50.),(45.,50.),(47.,53.)),Request(1,(51.,48.),(51.,48.),(50.,45.))]
        for regime in ("idle","medium","burst"):
            a,ma=run(tasks,0,regime,"metadata")
            b,mb=run(tasks,0,regime,"history")
            self.assertEqual(a,b)
            self.assertEqual(ma["p95_ms"],mb["p95_ms"])
            if regime=="idle":
                self.assertEqual(ma["mean_wait_ms"],0.)
            if regime=="burst":
                self.assertGreater(ma["mean_wait_ms"],0.)
