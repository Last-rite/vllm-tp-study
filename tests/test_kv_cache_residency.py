import unittest

from analysis.kv_cache_residency import Origins,PrefixCache,make_event,rag_counts,replay
from analysis.kv_overnight_trace_controls import rag_compare
from analysis.kv_multi_history_memory import BoundedHistory


class CacheResidencyTests(unittest.TestCase):
    def setUp(self):
        self.blocks={}

    def event(self,prefix,tool=8):
        unit=[tool]*320
        return make_event('task','background',[prefix]*704+unit,unit,False,self.blocks)

    def test_prefix_blocks_include_parent_and_leave_last_token(self):
        a,b=self.event(1),self.event(2)
        self.assertNotEqual(a.blocks[-1],b.blocks[-1])
        c=PrefixCache(1024)
        c.dense_completion(a)
        self.assertEqual(c.match(a),63)
        self.assertEqual(c.match(b),0)
        c.dense_completion(b)
        self.assertEqual(c.match(a),0)
        self.assertEqual(c.match(b),63)

    def test_oversize_admission_evicts_deepest_before_ancestors(self):
        a=self.event(1)
        c=PrefixCache(32);c.dense_completion(a)
        self.assertEqual(set(c.blocks),set(a.blocks[:2]))
        self.assertEqual(c.match(a),2)

    def test_reselected_hit_keeps_original_and_evicted_history_is_lost(self):
        c=Origins(320);a,b,other=self.event(1),self.event(2),self.event(3,9)
        c.admit(a);c.verify(b);c.admit(b)
        self.assertEqual(c.cache[a.span][:2],[a.prompt,b.prompt])
        c.admit(other);self.assertNotIn(a.span,c.cache)
        c.admit(a);self.assertEqual(c.cache[a.span][:2],[a.prompt,None])

    def test_distinct_history_recency_and_eviction(self):
        c = BoundedHistory(320)
        a = self.event(1)
        c.admit(a)
        for i in range(2, 22):
            c.verify(self.event(i))
        c.verify(self.event(18))
        history = c.cache[a.span][3]
        self.assertEqual(len(history), 16)
        self.assertEqual(history[:2], [self.event(18).prompt, self.event(21).prompt])
        self.assertNotIn(self.event(2).prompt, history)
        c.admit(self.event(22, 9)); c.admit(a)
        self.assertEqual(c.cache[a.span][3], [])
        self.assertEqual(c.used, 320)

    def test_unselected_verifier_does_not_learn_target(self):
        a,b,c,d=self.event(1),self.event(2),self.event(3),self.event(4)
        captures=[]
        def record(e,origins,*flags):
            captures.append([r[1] if r else None for r in origins])
        result=replay([[a,b,c,d,c]],16384,1,'round_robin',observe=record)
        self.assertEqual(captures[2],[None,None])
        self.assertEqual(captures[3],[c.prompt,None])
        self.assertEqual(captures[4],[c.prompt,d.prompt])
        self.assertEqual(result['groups']['all']['exact_history'],1)
        self.assertEqual(result['groups']['all']['residual'],0)

    def test_rag_visibility_and_last_component(self):
        def row(time,question,session='a'):
            return dict(timestamp=str(time),input_length=40,session_id=session,hash_ids=dict(
                sys_prompt=[1],passages_ids=[3],history=[],web_search=[],user_input=[question]))
        rows=[row(1,2),row(1,2),row(2,5,'b'),row(3,2)]
        self.assertEqual(rag_counts(rows)['previous_full_with_passages'],1)
        d=rag_compare(rows)
        self.assertEqual(d['metrics']['prior_list'],2)
        self.assertEqual(d['metrics']['prior_context_new_question'],2)
        self.assertEqual(d['metrics']['different_session'],2)
        self.assertEqual(d['subsets']['sys_prompt+history+web_search+user_input'],1)


if __name__=='__main__':unittest.main()
