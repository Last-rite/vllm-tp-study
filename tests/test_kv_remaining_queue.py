import unittest
from collections import deque
import numpy as np
from analysis.kv_measured_headroom import sensitivity
from analysis.kv_queue_oracles import select,slope_from_training
from analysis.kv_queued_repairs import fit_forecasts
from analysis.kv_remaining_queue import calibrate, remaining, replay


class QueueInformationTests(unittest.TestCase):
    def test_only_running_forecast_loses_elapsed_time(self):
        q=deque([10.,20.,5.])
        self.assertEqual(remaining(q,5.,12.,'tokens'),28.)
        self.assertEqual(remaining(q,5.,17.,'tokens'),25.)
        self.assertEqual(remaining(q,5.,17.,'count'),3)
        self.assertEqual(remaining(deque(),0.,99.,'elapsed'),0)

    def test_decision_cannot_see_which_busy_gpu_finishes_first(self):
        service=np.array([[[100.,100.],[10.,10.]],[[1.,1.],[1.,1.]]])
        # The first two jobs occupy workers 0 and 1. At t=2 worker 0 started earlier,
        # so its remaining estimate is smaller even though worker 1 actually finishes first.
        args=([0.,1.,2.],[0,0,1],[0,0],service,[50.,1.],[0,0])
        r=replay(*args,'elapsed',warmup=2)
        self.assertEqual(r['mean_wait_ms'],98.)
        self.assertEqual(r['tie_fraction'],0.)

    def test_only_idle_replica_wins_when_peer_overruns_forecast(self):
        service=np.full((1,2,2),20.)
        args=([0.,3.],[0,0],[0],service,[2.],[0],'tokens')
        unconstrained=replay(*args,warmup=1)
        guarded=replay(*args,warmup=1,prefer_idle=True)
        self.assertEqual(unconstrained['mean_wait_ms'],17.)
        self.assertEqual(guarded['mean_wait_ms'],0.)
        self.assertEqual(guarded['tie_fraction'],0.)

    def test_heldout_times_do_not_enter_calibration(self):
        dev=np.arange(12,dtype=float).reshape(3,2,2)+1
        lens=np.array([10,30,20]);mask=[0,1]
        a=calibrate(mask,lens,dev);dev[2]*=100
        b=calibrate(mask,lens,dev)
        for label in a:np.testing.assert_array_equal(a[label],b[label])

    def test_donor_gap_can_reverse_only_a_small_busy_backlog(self):
        self.assertEqual(select([2.,3.],[True,True],0,1.5),1)
        self.assertEqual(select([2.,3.],[True,True],0,.5),0)
        self.assertEqual(select([2.,0.],[True,False],0,-200.),1)
        trains=[0,1];rows=np.array([2.,-1.,4000.]);time=np.array([1.,-.5,-9000.])
        self.assertEqual(slope_from_training(trains,rows,time),.5)
        self.assertEqual(slope_from_training(trains,rows,-time),0.)

    def test_new_job_forecast_does_not_use_its_measured_service_or_true_failure(self):
        lens=np.array([1000.,2000.,1500.]);n=np.full(3,200.);truth=np.array([[20.,40.],[60.,20.],[50.,60.]])
        p={'mse':np.full((3,2),40.),'row_metadata':np.full((3,2),30.)}
        actual=np.array([100.,200.,140.])[:,None,None]*np.ones((3,2,2));g=np.array([-1.,2.,5.])
        before,_=fit_forecasts([0,1],lens,n,truth,p,actual,g)
        actual[2]*=3;truth[2]+=60;g[2]*=-10
        after,_=fit_forecasts([0,1],lens,n,truth,p,actual,g)
        for arm in ('mse','row_metadata','quadratic','token'):
            np.testing.assert_array_equal(before[arm],after[arm])
        self.assertFalse(np.array_equal(before['known_failures'][2],after['known_failures'][2]))

    def test_paired_sign_audit_keeps_unchanged_families_in_mean(self):
        s=sensitivity([2.,2.,0.]);self.assertEqual(s['enumerated'],4)
        self.assertEqual(s['sign_flip_two_sided'],.5);self.assertEqual(s['leave_one_out_min'],1.)


if __name__=='__main__':unittest.main()
