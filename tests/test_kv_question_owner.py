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

    def test_training_savings_and_incremental_verifier_savings(self):
        rows = []
        for relation, costs in (("same", [8, 12]), ("opposite", [11, 9])):
            rows.append(dict(family="article", relation=relation, owner=0, active=costs,
                             chosen={"new_only_exact_16": 0, "new_only_exact_l1_16": 1,
                                     "mixed_exact_16": 0, "mixed_exact_l1_16": 0}))
        summary = summarize(rows, 16)
        numbers = summary["family"]["article"]
        self.assertEqual(numbers["saved_l1"], 1)      # mean 10.5 -> 9.5
        self.assertEqual(numbers["saved_meta"], 0)
        self.assertEqual(numbers["mixed_gain"], 0)    # both mixed models pick worker 0
        self.assertEqual(numbers["new_only_gain"], -1)
        self.assertEqual(numbers["oracle"], 8.5)
        self.assertEqual(summary["l1_training_choice_changes"],
                         {"switched": 2, "fewer_rows": 1, "more_rows": 1, "equal_cost_switches": 0})
        self.assertEqual(summary["to_question_owner"]["mixed_exact_l1_16"], 1)
        self.assertEqual(summarize(rows[:1], 16)["family"]["article"]["saved_l1"], 4)
        self.assertEqual(summarize(rows[1:], 16)["family"]["article"]["saved_l1"], -2)
