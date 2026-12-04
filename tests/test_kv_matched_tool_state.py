from copy import deepcopy
import unittest
from analysis.kv_matched_tool_state import candidate, tail, transformed


class MatchedToolState(unittest.TestCase):
    def base(self):
        start=700
        return dict(task="repo-1",source=[dict(tokens=[w]*start+[9]*(1024-start),start=start) for w in range(4)])

    def test_mirror_and_offsets(self):
        forms={r["condition"]:r for r in transformed(self.base(),0)}
        a,b=forms["changed_A"],forms["changed_B"]
        self.assertEqual(a["views"]["Z"],b["views"]["Z"])
        for w,v in zip("AB","BA"):
            self.assertEqual(a["views"][w],b["views"][v])
            self.assertEqual(a["generations"][w],b["generations"][v])
        s,x=a["views"]["B"],a["views"]["A"]
        lo,hi=s["start"]-128,s["start"]
        self.assertEqual(s["tokens"][:lo],x["tokens"][:lo])
        self.assertEqual(s["tokens"][hi:],x["tokens"][hi:])
        self.assertNotEqual(tail(s),tail(x))
        self.assertEqual(forms["exact"]["views"]["A"],forms["exact"]["views"]["Z"])
        for key,v in forms["short"]["views"].items():
            self.assertEqual(v["start"],928)
            self.assertEqual(v["tokens"],a["views"][key]["tokens"])

    def test_target_cannot_change_origins_or_past(self):
        base=self.base()
        newer=deepcopy(base)
        newer["source"][3]["tokens"][:64]=[12]*64
        for before,after in zip(transformed(base,0),transformed(newer,0),strict=True):
            for k in ("A","B","A2","B2"):
                self.assertEqual(before["views"][k],after["views"][k])
            self.assertEqual(before["generations"],after["generations"])

    def test_chronology_and_insufficient_variation(self):
        views=self.base()["source"]
        self.assertEqual(candidate(views),(0,1,2,3))
        self.assertIsNone(candidate([views[0]]*8))
        self.assertIsNone(candidate([views[0],views[1],views[1],views[3]]))
