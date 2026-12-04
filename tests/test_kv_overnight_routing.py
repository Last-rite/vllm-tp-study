import unittest
from types import SimpleNamespace
import numpy as np

from analysis.kv_cache_residency import Event,PrefixCache
from analysis.kv_calibration_horizon import horizon
from analysis.kv_paired_history_memory import intersections,remember
from analysis.kv_closed_loop_residency import choose as queue_choice
from analysis.kv_cross_donor_residual import neighbors
from analysis.kv_overnight_signed_gap import choose,fit
from analysis.kv_rag_resident_changes import State,request
from analysis.kv_rag_transfer_eval import select,suffix


class OvernightPolicyTests(unittest.TestCase):
    def test_known_residual_does_not_depend_on_worker_order(self):
        pairs=np.array([[0.,1.],[2.,4.],[5.,10.],[20.,30.]])
        np.testing.assert_equal(neighbors(pairs,0.),neighbors(pairs[:,::-1],0.))
        self.assertEqual(neighbors(pairs,0.).tolist(),[1.,4.])

    def test_signed_model_swaps_workers_and_ignores_zero_column(self):
        x=np.array([[1.,0.],[-2.,0.],[3.,0.]])
        y=2*x[:,0]
        beta=fit(x,y,[1.,1.,1.])
        self.assertEqual(beta[1],0.)
        for row in x:
            g=float(row@beta)
            self.assertEqual(choose(g,0),1-choose(-g,1))
        self.assertEqual(choose(0.,0),0)
        self.assertEqual(select(0.,1),1)

    def test_causal_chunk_key_excludes_future_question(self):
        def trace(q,prefix=1):
            return dict(session_id='s',input_length=336,hash_ids=dict(sys_prompt=[prefix],passages_ids=[3],history=[],web_search=[],user_input=[q]))
        lengths={1:16,2:16,3:304,4:16,5:16}
        a=request(trace(4),lengths);b=request(trace(5),lengths);other=request(trace(4,2),lengths)
        self.assertEqual(a.passages[3][2],b.passages[3][2])
        self.assertNotEqual(a.full.prompt,b.full.prompt)
        self.assertNotEqual(a.passages[3][2],other.passages[3][2])
        self.assertEqual(a.full.blocks[:-1],b.full.blocks[:-1])
        self.assertEqual(a.passages[3][0],16)

    def test_queued_updates_do_not_attach_to_recreated_origin(self):
        def r(q,p):
            return request(dict(session_id='s',input_length=336,hash_ids=dict(sys_prompt=[p],passages_ids=[3],
                           history=[],web_search=[],user_input=[q])),{1:16,2:16,3:304,4:16,5:16})
        state=State(16384,'round_robin');origin=r(4,1);target=r(5,2)
        state.complete(origin,state.dispatch(origin,0))
        action=state.dispatch(target,0)
        self.assertEqual(state.origins[0][3][1],None)
        state.origins[0][3]=state.origins[0][3].copy()
        state.complete(target,action)
        self.assertIsNone(state.origins[0][3][1]);self.assertEqual(state.count['stale_completion'],1)

    def test_calibration_cannot_help_concurrent_arrivals_or_a_reloaded_origin(self):
        pairs={('chunk',1,2):[1,1,2,3],('chunk',1,3):[4]}
        first=horizon(pairs,1);second=horizon(pairs,2)
        self.assertEqual((first['calibrations'],first['future_uses'],first['maximum']),(2,2,2))
        self.assertEqual((second['calibrations'],second['future_uses']),(1,2))

    def test_truncated_oversize_cache_limits_lookup(self):
        c=PrefixCache(16);v=Event('','',1000,(7,),b'',None,0,False)
        c.dense_completion(v);self.assertEqual(c.match(v),1)

    def test_common_calibrations_ignore_the_current_request_and_retain_distinct_recency(self):
        records=[]
        for k in range(20):remember(records,k)
        self.assertEqual(records,list(reversed(range(4,20))))
        remember(records,12);self.assertEqual(records[0],12);self.assertEqual(records.count(12),1)
        common,current=intersections(records,[12,17,3],17)
        self.assertEqual(common,{12});self.assertTrue(current)

    def test_fifo_slack_and_hard_suffix_cap(self):
        self.assertEqual(queue_choice('slack_one',[2,1],[1.,0.],0.,0),0)
        self.assertEqual(queue_choice('slack_one',[2,1],[1.1,0.],0.,0),1)
        self.assertEqual(suffix([4]*640,[4]*620),512)


if __name__=='__main__':unittest.main()
