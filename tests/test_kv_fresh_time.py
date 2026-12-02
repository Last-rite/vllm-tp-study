import unittest

from analysis.kv_fresh_policy import time_choice
from analysis.kv_fresh_results import contrast


class FreshTimeRouting(unittest.TestCase):
    def test_falls_back_without_support_or_valid_table(self):
        self.assertEqual(time_choice([None,None],1,False,True),1)
        self.assertEqual(time_choice([55,50],0,True,False),0)

    def test_minimum_expected_gain_and_symmetry(self):
        self.assertEqual(time_choice([50.05,50.0],0,True,True),0)
        self.assertEqual(time_choice([51.,50.],0,True,True),1)
        self.assertEqual(time_choice([50.,51.],1,True,True),0)
        self.assertEqual(time_choice([50.,50.],1,True,True),1)

    def test_primary_estimate_retains_unchanged_decisions(self):
        rows=[dict(ms=[60,54],choices={"base":0,"candidate":1}),
              dict(ms=[48,51],choices={"base":0,"candidate":0})]
        r=contrast(rows,"base","candidate")
        self.assertEqual(r["saved_ms"]["mean"],3.)
        self.assertEqual((r["switches"],r["wins"],r["losses"]),(1,1,0))
