import unittest

try:
    from analysis.kv_training_size_report import summarize
except ImportError:
    summarize = None


@unittest.skipIf(summarize is None, "requires the scientific Python environment")
class SizeCurve(unittest.TestCase):
    def test_pairing_headroom_and_change(self):
        rows = []
        for family, active in (("A",[7,12]),("B",[12,9])):
            picks = {f"{arm}_{n}": 0 for arm in ("exact","exact_l1") for n in (8,16,32)}
            picks["exact_l1_32"]=1
            for k in (0,10):
                rows.append(dict(family=family,active=active,chosen=picks,token_id=family+str(k)))
        result = summarize(rows)
        self.assertEqual(result["sizes"][8]["gain"]["mean"],0)
        self.assertEqual(result["sizes"][32]["gain"]["mean"],-1)
        self.assertEqual(result["gain_change_32_minus_8"]["mean"],-1)
        self.assertEqual(result["sizes"][32]["metadata_headroom"],1.5)
        self.assertEqual(result["sizes"][32]["l1_headroom"],2.5)
