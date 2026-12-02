import unittest
from analysis.kv_start_survival import inspect_generations


class GenerationAtStart(unittest.TestCase):
    def test_same_key_different_generation_is_unavailable(self):
        generation=['context',('old', 'session'),50]
        elsewhere=generation.copy()
        out=inspect_generations([(9,generation,generation[1],35)],{9:elsewhere})
        self.assertEqual((out['spans'],out['retained'],out['retained_rows']),(1,0,0))

    def test_same_generation_can_receive_feedback_while_waiting(self):
        generation=['context',('new','session'),50]
        out=inspect_generations([(9,generation,('old','session'),35)],{9:generation})
        self.assertEqual((out['retained'],out['newer_feedback'],out['retained_rows']),(1,1,35))
