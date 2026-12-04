import unittest

from analysis.kv_question_transfer import donor_features, question_tokens, similarity, vocabulary, words_from_text


class QuestionTransfer(unittest.TestCase):
    def test_only_declared_question_span_enters_comparison(self):
        view = dict(tokens=[11,12,13,14,15],question=[1,2])
        changed = dict(view,tokens=[99,12,13,70,72],answers=["unseen answer"])
        self.assertEqual(question_tokens(view),question_tokens(changed))
        self.assertEqual(words_from_text(" Question: WHAT color is snow? "),{"what","color","is","snow"})
        self.assertEqual(words_from_text(" final words?",capped=True),{"final","words"})
        with self.assertRaises(ValueError):
            words_from_text("unmarked text")

    def test_training_idf_and_new_word(self):
        idf,unseen = vocabulary({"one":{"snow","color"},"two":{"snow","city"}})
        self.assertGreater(unseen,idf["color"])
        self.assertGreater(idf["color"],idf["snow"])
        q = {"color","snow"}
        self.assertEqual(similarity(q,q,idf,unseen),1)
        self.assertEqual(similarity(q,{"road"},idf,unseen),0)
        self.assertEqual(similarity(q,{"snow"},idf,unseen),idf["snow"]/(idf["snow"]+idf["color"]))

    def test_interaction_scales_only_the_observed_history(self):
        v=dict(tokens=[7,8,9],start=1)
        a=donor_features(v,v,v,.75,1.,1.,(.5,.5))
        b=donor_features(v,v,v,.75,0.,1.,(.5,.5))
        self.assertEqual(a[6],b[6])
        self.assertEqual(a[8]-b[8],.25)
        self.assertEqual(a[10]-b[10],.5)
