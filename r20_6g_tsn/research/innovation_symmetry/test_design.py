import unittest
from fractions import Fraction as F
from .common import classify,greedy


class StructuralTests(unittest.TestCase):
    def test_equal_score_does_not_imply_equal_vector(self):
        r=classify(0,[0,1],[F(0),F(0)],[(F(1),F(0)),(F(0),F(1))],[(F(0),)*2]*2)
        self.assertEqual(r['category'],'scalar_tie_different_X_U')
        self.assertFalse(r['positive_regret'])

    def test_identical_vectors(self):
        r=classify(0,[0,1],[F(1),F(1)],[(F(1),)]*2,[(F(0),)]*2)
        self.assertEqual(r['category'],'identical_X_U')

    def test_strict_fraction_gap_not_rounded_tie(self):
        r=classify(0,[0,1],[F(1),F(1)-F(1,10**20)],[(F(1),)]*2,[(F(0),)]*2)
        self.assertEqual(r['category'],'positive_scalar_regret')
        self.assertFalse(r['high_regret'])

    def test_edf_then_id(self):
        self.assertEqual(greedy([0,1,2],['b','a','idle'],{'a':10,'b':10}),1)
        self.assertEqual(greedy([0,1],['b','a'],{'a':10,'b':9}),0)

    def test_same_candidate_features_force_same_logit(self):
        from rl_training.stage8c4n_learning import Policy,pack,torch
        row=dict(features=[[1.]*27,[1.]*27,[0.]*27],mask=[True]*3)
        x,p,m=pack([row]);policy=Policy(42)
        with torch.no_grad():
            policy.net[-1].weight.fill_(.1)
            z=policy(x,p,m)[0]
        self.assertEqual(float(z[0]),float(z[1]))


if __name__=='__main__':unittest.main()
