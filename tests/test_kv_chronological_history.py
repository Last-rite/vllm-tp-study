import unittest

try:
    from analysis.kv_chronological_history import occurrences,episode_positions,roster
    from harness.kv_chronological_pilot import decide
except ImportError:
    occurrences=None


@unittest.skipIf(occurrences is None, "scientific Python environment required")
class ChronologicalTest(unittest.TestCase):
    def test_observations_are_ordered_and_precede_an_action(self):
        msgs=[dict(role="system",text="s"),dict(role="ai",text="init")]
        for i in range(8):
            msgs.extend([dict(role="user",text="same output"),dict(role="ai",text=str(i))])
        msgs.append(dict(role="user",text="same output"))
        ix=occurrences(msgs)["same output"]
        self.assertEqual(ix,list(range(2,18,2)))
        encode=lambda role,text:list(text.encode())
        self.assertEqual(episode_positions(msgs,ix,encode),ix[:7])

    def test_distinct_tasks_and_outputs(self):
        c=[dict(task=t,unit=u) for t,u in (("a","x"),("a","y"),("b","x"))]
        self.assertEqual(roster(c),[dict(task="a",unit="y"),dict(task="b",unit="x")])

    def test_disagreement_falls_back_to_metadata(self):
        fit=dict(metadata=[0]*6,failed=[0]*6+[1],cut=1)
        v={n:dict(tokens=[1,2,3],start=1) for n in ("A","B","A2","B2","Z")}
        r=decide(v,fit,dict(A1=.1,B1=.2,A2=.9,B2=.1))
        self.assertEqual((r["agreement"],r["metadata"],r["latest"],r["averaged"],r["reliable"]),
                         (False,0,1,1,0))

    def test_target_following_action_cannot_change_dispatch(self):
        fit = dict(metadata=[1, 2, 3, 4, 5, 6], failed=[1, 2, 3, 4, 5, 6, 2], cut=100)
        views = {w: dict(tokens=[i, 3, 4], start=2) for i, w in enumerate(("A", "B", "A2", "B2"))}
        fractions = dict(A1=.1, B1=.4, A2=.2, B2=.6)
        views["Z"] = dict(tokens=[1, 3, 4, 5], start=2, question=[3])
        before = decide(views, fit, fractions)
        views["Z"] = dict(tokens=[1, 3, 4, 999, 998], start=2, question=[3, 4])
        self.assertEqual(decide(views, fit, fractions), before)
