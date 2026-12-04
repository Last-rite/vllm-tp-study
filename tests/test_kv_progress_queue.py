import unittest
from harness.kv_progress_queue import ProgressQueue

class ProgressTests(unittest.TestCase):
    def test_equal_counts_with_unequal_work(self):
        queue = ProgressQueue()
        queue.assign(0, 0, 50)
        queue.assign(1, 1, 30)
        queue.started(0, 0, 10)
        queue.started(1, 1, 10)
        self.assertEqual(queue.choose(20, lambda: 0, "count"), (0, True, [1, 1]))
        self.assertEqual(queue.choose(20, lambda: self.fail(), "remaining"), (1, False, [40, 20]))

    def test_unreceived_start_charges_full_duration(self):
        q=ProgressQueue();q.assign(0,0,100);q.assign(0,1,30);q.assign(1,2,50)
        self.assertEqual(q.remaining(0,700),130)
        q.started(0,0,685);self.assertEqual(q.remaining(0,700),115)
        self.assertEqual(q.remaining(0,900),30)
        q.finished(0,0,901);self.assertEqual(q.remaining(0,930),30)
        with self.assertRaises(ValueError):q.started(0,0,930)
        q.started(0,1,905);self.assertEqual(q.remaining(0,930),5)

    def test_idle_preference_precedes_expensive_tie_callback(self):
        q=ProgressQueue();q.assign(0,0,5);q.started(0,0,1)
        self.assertEqual(q.choose(35,lambda:self.fail('unexpected tie')),(1,False,[0,0]))
        q.finished(0,0,40);self.assertEqual(q.choose(41,lambda:1),(1,True,[0,0]))

    def test_bad_notifications_cannot_truncate_queue(self):
        q=ProgressQueue();q.assign(0,0,5)
        with self.assertRaises(ValueError):q.finished(0,0,0)
        q.started(0,0,10)
        with self.assertRaises(ValueError):q.started(0,0,11)
        with self.assertRaises(ValueError):q.finished(0,0,9)
        q.finished(0,0,15);self.assertEqual(q.remaining(0,16),0)

if __name__=='__main__':unittest.main()
