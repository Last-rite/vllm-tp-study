import unittest
import numpy as np

from analysis.kv_relative_history import row_transfer,rates
from analysis.kv_threshold_frontier import order_across,counts
from analysis.kv_paired_row_policy import design,probabilities
from analysis.kv_byte_frontier import union_length
from analysis.kv_history_volatility import similarities
from analysis.kv_long_service import triplet_gaps
from analysis.kv_rag_attention_transport import ratios
from analysis.kv_rag_row_history import row_features,logit_fit
from analysis.kv_rag_transfer_eval import pred


class RoutingTransferTest(unittest.TestCase):
    def test_cache_union_ignores_anchors_and_double_counted_overlap(self):
        spans=[(12,14,0),(17,14,0),(40,20,0),(11,2,0)]
        self.assertEqual(union_length(spans,16,48),23)
        self.assertEqual(union_length(spans,48,25),0)

    def test_absolute_prediction_can_be_perfect_without_a_worker_choice(self):
        older=np.array([[True,False],[True,False]])
        same=row_transfer(older,older)
        self.assertEqual(rates(same)['absolute_selectivity'],1.)
        self.assertIsNone(rates(same)['differential_selectivity'])
        old=np.array([[True,True,False],[False,False,True]])
        current=np.array([[True,False,False],[False,True,False]])
        d=row_transfer(old,current)
        self.assertEqual((d['same_direction'],d['reversed'],d['became_tied']),(1,1,1))
        self.assertEqual(rates(d)['differential_selectivity'],0.)

    def test_balanced_triplet_cancels_linear_clock_drift(self):
        groups=[]
        for shift,order in enumerate(('ABA','BAB','BAB','ABA')):
            groups.append([dict(worker=w,wall_ms={'A':5,'B':3}[w]+.25*(3*shift+i)) for i,w in enumerate(order)])
        samples,noise=triplet_gaps(groups,'wall_ms')
        self.assertEqual(samples,[2.]*4)
        self.assertEqual(noise,[-.25]*4)
        # Moving from A to B saves the measured A-minus-B gap.
        self.assertEqual((1-0)*np.median(samples),2.)
        self.assertEqual((0-1)*np.median(samples),-2.)

    def test_lexical_similarity_stops_before_span(self):
        a={'tokens':[1,2,3,9,8], 'start':3};b={'tokens':[4,2,3,7,6], 'start':3}
        self.assertEqual(similarities(a,b),[2/128,2/4])

    def test_history_features_need_no_target_activations(self):
        e={'id':'unit','length':12,'views':{w:{'tokens':[j]*12+list(range(51)),'start':12} for j,w in enumerate(('A','B','A2','B2','Z'))}}
        h=np.ones((12,3));h2=h.copy();h2[:,1]=2
        self.assertTrue(np.array_equal(ratios(e),np.ones((2,2))))
        a=row_features(e,'A',h,[1,1],.2);b=row_features(e,'A',h2,[1,1],.2)
        np.testing.assert_array_equal(a['row_metadata'],b['row_metadata'])
        np.testing.assert_array_equal(a['l1'],b['l1'])
        self.assertFalse(np.array_equal(a['mse'],b['mse']))

    def test_paired_row_router_reverses_only_direction_when_workers_swap(self):
        a=np.array([[4.,2.],[1.,5.]]); b=np.array([[3.,0.],[3.,1.]])
        model=dict(disagreement=dict(coef=[.1,.2,.3,.4],intercept=-.7),direction=[.8,-.2])
        p,q,g=probabilities(model,design(a,b));p2,q2,g2=probabilities(model,design(b,a))
        np.testing.assert_allclose(p,p2);np.testing.assert_allclose(q,1-q2)
        self.assertAlmostEqual(g,-g2);self.assertAlmostEqual(probabilities(model,design(a,a))[2],0.)

    def test_threshold_order_observes_exact_ties_and_interior_crossings(self):
        a=np.array([1.,4.]);b=np.array([2.,3.]);x=order_across(a,b,.5,4.)
        self.assertEqual(x['order'],'crossing')
        self.assertEqual((x['maximum_A_advantage'],x['maximum_B_advantage']),(1,1))
        self.assertEqual(counts(a,1.),1)
        self.assertEqual(order_across(a,a,0.,5.)['order'],'always_equal')

    def test_equal_family_weights_survive_row_duplication(self):
        x=np.array([[1.,2.],[-1.,3.],[.5,4.],[0.,1.]]);y=np.array([1.,0,1,0]);w=np.full(4,.5)
        a=logit_fit(x,y,w)
        b=logit_fit(np.repeat(x,2,axis=0),np.repeat(y,2),np.repeat(w/2,2))
        np.testing.assert_allclose(pred(a,x),pred(b,x),atol=1e-8)


if __name__=='__main__':unittest.main()
