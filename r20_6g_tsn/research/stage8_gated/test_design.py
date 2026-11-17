import unittest
from dataclasses import replace
from fractions import Fraction as F
from .gating import dominates,candidate_set,simple_choices
from ..stage8c3c.test_structured import fixture,MODEL
from ...structured_rl.optimized_opportunity import OptimizedJointOpportunity

class GateTests(unittest.TestCase):
    def case(self,**kw):
        ob,ctx,_=fixture(**kw);O=OptimizedJointOpportunity(MODEL).calculate(ob,ctx)
        return ob,ctx,O,*candidate_set(MODEL,ob,O,ctx)
    def test_scalar_preference_not_pareto(self):
        self.assertFalse(dominates((F(10),F(0)),(F(1),F(1))))
    def test_equal_vectors_not_deleted(self):self.assertFalse(dominates((F(1),F(2)),(F(1),F(2))))
    def test_exact_small_fraction_dominance(self):self.assertTrue(dominates((F(1)+F(1,10**20),F(2)),(F(1),F(2))))
    def test_h_priority_cannot_be_overridden(self):
        ob,ctx,O,g,v=self.case(deadlines=(19200,61440),attempts=(1,0),z=(1,10**9))
        self.assertEqual([a for a,k in zip(g.actions,g.mask) if k],['A'])
    def test_empty_singleton_idle(self):
        ob,ctx,O,g,v=self.case(deadlines=(7687,),z=(1,))
        self.assertEqual(g.actions,('idle',));self.assertEqual(g.mask,(True,))
    def test_filtered_candidates_have_witness(self):
        ob,ctx,O,g,v=self.case(deadlines=(61440,61440),z=(1,1))
        for j,w in g.witnesses:
            if w:self.assertTrue(all(dominates(g.vectors[i],g.vectors[j]) for i in w))
    def test_h_and_exact_masks_identical(self):
        for ds in ((30720,30720),(19200,61440),(61440,56400,56400)):
            ob,ctx,O,g,v=self.case(deadlines=ds,z=(1,)*len(ds))
            self.assertEqual(g.hard,O.legal_mask);self.assertTrue(all(not m or h for m,h in zip(g.mask,g.hard)))
    def test_all_simple_choices_inside_set(self):
        ob,ctx,O,g,v=self.case();choices=simple_choices(ob,O,ctx,g)
        self.assertTrue(all(g.mask[g.actions.index(a)] for a in choices.values()))
    def test_future_feedback_rejected(self):
        ob,ctx,O,g,v=self.case();bad=replace(ob,tick=ob.tick+1)
        with self.assertRaises(ValueError):candidate_set(MODEL,bad,O,ctx)
    def test_negative_debt_rejected(self):
        ob,ctx,O,g,v=self.case()
        with self.assertRaises(ValueError):replace(ob,flows=(replace(ob.flows[0],Z=F(-1)),*ob.flows[1:]))

if __name__=='__main__':unittest.main()
