import unittest

try:
    from analysis.kv_question_owner_inputs import prompts
    from analysis.kv_question_owner_report import summarize
except ImportError:
    prompts=None


@unittest.skipIf(prompts is None,"requires scientific Python environment")
class QuestionOwner(unittest.TestCase):
    def test_question_counterbalanced_for_both_prompts(self):
        def prompt(start,q):
            return dict(tokens=list(range(start,start+40))+[8,11,12,99,q],start=41,question=[44])
        ep=dict(target=prompt(100,83),primes=[prompt(200,81),prompt(300,82)],length=2)
        variants={(owner,rel):p for owner,rel,p in prompts(ep)}
        for owner in (0,1):
            same=variants[owner,"same"]
            opposite=variants[1-owner,"opposite"]
            self.assertEqual(same["tokens"][-1],opposite["tokens"][-1])
            self.assertEqual(same["tokens"][:20],ep["target"]["tokens"][:20])
            self.assertEqual(same["tokens"][20:40],ep["primes"][owner]["tokens"][20:40])
            self.assertEqual(same["tokens"][:-1],variants[owner,"opposite"]["tokens"][:-1])
            self.assertNotEqual(same["tokens"],ep["primes"][owner]["tokens"])
        self.assertEqual(len({tuple(p["tokens"]) for p in variants.values()}),6)
