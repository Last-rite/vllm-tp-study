import unittest
from copy import deepcopy

import numpy as np

from analysis.kv_absolute_rows import make_entries
from analysis.kv_natural_ambiguity import OUT, calibration, entries, predictions, read


class AmbiguousNaturalRoutes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train=[dict(task=f"training-{i}",w=w,feats=[0.,.3+i/40,0.,0.,.4,i/50,.3,.2],y=.2+i/60)
                   for i in range(15) for w in "AB"]
        cls.table=calibration()[0]

    def test_scoped_history_and_metadata_invariance(self):
        make=lambda x:dict(tokens=[x]*600+[7]*424,start=600)
        e=dict(task="new-example",views={k:make(x) for x,k in enumerate(("A","B","A2","B2","Z"))},length=424)
        a=list(entries(e,[0.,0.]))
        b=list(entries(e,[.4,.9]))
        self.assertEqual(predictions(self.train,a,self.table,True),predictions(self.train,b,self.table,True))
        labels={e["task"]+"/prior"+w:np.zeros(392) for w in "AB"}
        self.assertEqual(a,make_entries([e],"test",labels,0.1))
        newer=deepcopy(e)
        newer["views"]["Z"]["tokens"][600:]=[8]*424
        self.assertEqual(b,list(entries(newer,[.4,.9])))

    def test_committed_cohort_funnel(self):
        d=read(OUT/"cohort.json")
        steps=["arrivals","five_occurrences","length_band","five_full","distinct_origins","nonexact","suffix_close","metadata_close"]
        for key in ("events","tasks"):
            ns=[d["funnel"][k][key] for k in steps]
            self.assertEqual(ns,sorted(ns,reverse=True))
        self.assertEqual(len(d["roster"]),min(48,d["funnel"]["metadata_close"]["tasks"]))
        self.assertEqual(len({r["task"] for r in d["roster"]}),len(d["roster"]))
        for r in d["roster"]:
            self.assertEqual(r["positions"],sorted(set(r["positions"])))
            self.assertEqual(len(r["positions"]),5)
            self.assertLessEqual(abs(r["suffix"][0]-r["suffix"][1]),16)
            self.assertLessEqual(abs(r["metadata_ms"][0]-r["metadata_ms"][1]),.5)
