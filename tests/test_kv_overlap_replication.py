import unittest

try:
    from analysis.kv_overlap_replication_report import deletion_summary
except ImportError:
    deletion_summary = None


@unittest.skipIf(deletion_summary is None, "requires scientific Python environment")
class ReplicationTest(unittest.TestCase):
    def test_article_deletion_and_adverse_contribution(self):
        stats = deletion_summary({"a":8.0, "b":0.0, "c":-2.0, "d":2.0})
        self.assertEqual(stats["leave_one_out"]["a"], 0.0)
        self.assertEqual(stats["range"], [0.0, 10/3])
        self.assertEqual(stats["largest_two"], [("a", 8.0), ("d", 2.0)])
        self.assertEqual([stats[k] for k in ("improved", "tied", "worse")], [2,1,1])
