import unittest

try:
    import numpy as np
    from analysis.kv_exact_runs import features
    from analysis.kv_size_input_settings import prompts
except ImportError:
    np=None


@unittest.skipIf(np is None,"requires scientific Python environment")
class InputSettings(unittest.TestCase):
    def test_question_source_and_extended_window(self):
        def prompt(offset, q):
            return dict(tokens=list(range(offset,offset+40))+[8,11,12,99,q],start=41,question=[44])
        base=prompt(100,83)
        ep=dict(owner=0,length=2,target=base,primes=[prompt(200,81),prompt(300,82)],
                donors=[prompt(400,0),prompt(500,0)])
        data=list(prompts(ep,[70]*128))
        self.assertEqual(len(data),22)
        for kind,k,side,q,p in data:
            self.assertEqual(p["tokens"][p["start"]:p["start"]+2],[11,12])
            self.assertEqual([p["tokens"][i] for i in p["question"]],[83 if q=="new" else 82])
            if kind=="extended":
                self.assertEqual(p["start"],169)
                self.assertEqual(p["tokens"][128:169],base["tokens"][:41])
                view=features(ep,p,0,None,1)
                self.assertEqual(view["shift"][0],128)
                self.assertEqual(view["head"][0],0)
            if kind=="standard" and k==40:
                self.assertEqual(features(ep,p,0,None,1)["head"][0],1)
        self.assertEqual(len({tuple(p["tokens"]) for *_,p in data}),18)

    def test_contrasts_pair_by_family_name(self):
        from analysis.kv_size_settings_report import statistics
        first={"article_A":100,"article_B":-100}
        second={"article_B":-101,"article_A":99}
        cells={name:{"sizes":{n:{"family_gains":v} for n in (8,16,32)}}
               for name,v in (("first",first),("second",second))}
        result=statistics(cells,[("first",1),("second",-1)])
        self.assertEqual(result[32]["family_bootstrap_95"],[1,1])
