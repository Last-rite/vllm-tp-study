import unittest
from analysis.kv_multiple_policy import choose


class TwoPassagePolicy(unittest.TestCase):
    @staticmethod
    def span(label, length, value):
        return dict(id=label, length=length, source_suffix_a_minus_b=0,
                    gap={s:value for s in ('signed_metadata','mse','l1','row_metadata')})

    def test_one_route_accounts_for_both_donor_costs(self):
        a=self.span('a',301,40)
        b=self.span('b',450,-10)
        result=choose([a,b])
        self.assertEqual(result['choices']['mse'],1)
        self.assertEqual(result['choices']['largest_mse'],0)
        self.assertEqual(result,choose([b,a]))

    def test_duplicate_span_is_rejected(self):
        span=self.span('a',300,10)
        with self.assertRaises(ValueError):
            choose([span,span])
