from copy import deepcopy
import unittest

from harness.kv_multi_origin import layout


class MultiOriginLayout(unittest.TestCase):
    def setUp(self):
        target=list(range(96))
        self.spans=[dict(length=3,views={'Z':dict(tokens=target,start=p),'A':dict(tokens=target[p:p+3],start=0)})
                    for p in (10,45)]

    def test_sort_together_with_source_indices(self):
        case,pieces=layout(self.spans[::-1],'A')
        self.assertEqual(case['matched'],[10,11,12,45,46,47])
        self.assertEqual(pieces[1]['donors']['A']['map'],{45:0,46:1,47:2})

    def test_invalid_inputs_are_rejected(self):
        for failure in ('overlap','anchor','token','target','worker'):
            parts=deepcopy(self.spans)
            if failure=='overlap':parts[1]['views']['Z']['start']=12
            if failure=='anchor':parts[1]['views']['Z']['start']=63
            if failure=='token':parts[1]['views']['A']['tokens'][1]=-123
            if failure=='target':parts[1]['views']['Z']['tokens']=list(reversed(range(96)))
            with self.subTest(failure=failure),self.assertRaises(ValueError):
                layout(parts,'C' if failure=='worker' else 'A')
