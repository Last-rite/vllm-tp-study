from copy import deepcopy
import unittest

from analysis.kv_replication_series import exact_decisions, unique
from analysis.kv_shape_trace_report import located
from harness.kv_replay_key import key,lookup


class PolicySeries(unittest.TestCase):
    def test_known_count_replaces_only_the_matching_donor(self):
        curve={900:55.,901:50.}
        costs=[51.,53.]
        counts,choice,pref=exact_decisions([False,True],130,[0,7],costs,0,curve)
        self.assertEqual((counts,choice,pref),([51.,50.],1,1))
        self.assertEqual(exact_decisions([False,False],130,[0,7],costs,0,curve),(costs,0,0))

    def test_unique_keeps_order_and_does_not_consume_rejected_passages(self):
        rs=[dict(repo=r,unit=u) for r,u in [('x','p'),('x','q'),('y','p'),('z','q')]]
        self.assertEqual(unique(rs,4),[rs[0],rs[-1]])

    def test_generation_scoped_bitmap(self):
        case=dict(tokens=[1,2,3,4,5],matched=[1,2,3],mandatory=[4],anchors=[4],unmatched=[0],
                  donors={'A':dict(generation='g',map={1:1,2:2,3:3})})
        k=key(case,'A',.2,'config')
        idx={k:bytes([5])}
        self.assertEqual(lookup(idx,case,'A',.2,'config'),[0,1,3,4])
        for k2,src in [('tokens',[5,2,3,4,5]),('anchors',[3,4]),('mandatory',[0,4])]:
            self.assertIsNone(lookup(idx,dict(case,**{k2:src}),'A',.2,'config'))
        other=deepcopy(case)
        other['donors']['A']['generation']='new'
        self.assertIsNone(lookup(idx,other,'A',.2,'config'))
        self.assertIsNone(lookup(idx,case,'A',.3,'config'))
        self.assertIsNone(lookup(idx,case,'A',.2,'different'))
        with self.assertRaises(ValueError):
            lookup({k:b''},case,'A',.2,'config')

    def test_trace_boundaries_are_half_open(self):
        rs=[(1,5,'a'),(7,9,'b')]
        self.assertEqual([located(t,rs,[1,7]) for t in [0,1,5,7,9]],[None,'a',None,'b',None])
