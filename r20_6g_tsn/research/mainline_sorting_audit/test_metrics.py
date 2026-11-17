import unittest
import numpy as np
from .common import choice, ce_prob, row_metrics


class MetricCases(unittest.TestCase):
    def test_exact_tie_deadline_then_id(self):
        m = dict(actions=['b','a','idle'], deadlines={'b':2,'a':2}, mask=[True]*3)
        self.assertEqual(choice(np.array([0.,0.,0., *([-np.inf]*6)]), m), 1)

    def test_no_tie_tolerance(self):
        m = dict(actions=['early','late'], deadlines={'early':1,'late':2}, mask=[True]*2)
        self.assertEqual(choice(np.array([0.,1e-15,*([-np.inf]*7)]),m),1)

    def test_illegal_finite_logit_rejected(self):
        m = dict(actions=['a','idle'], deadlines={'a':1}, mask=[True,False])
        with self.assertRaises(AssertionError):
            choice(np.array([0.,0.,*([-np.inf]*7)]),m)

    def test_single_candidate_ce_zero(self):
        for v in (-4.,0.,9.):
            self.assertEqual(ce_prob(np.array([v,*([-np.inf]*8)]),0,1.),(0.,1.))

    def test_point_ce_can_improve_while_rank_worsens(self):
        b = np.array([0.,0.,0.,*([-np.inf]*6)])
        a = np.array([1.,1.1,-1.,*([-np.inf]*6)])
        self.assertLess(ce_prob(a,0,1.)[0],ce_prob(b,0,1.)[0])
        self.assertGreater(a[1],a[0])

    def test_two_candidates_switch_from_target_raises_ce(self):
        b = np.array([0.,0.,*([-np.inf]*7)])
        a = np.array([1.,1.1,*([-np.inf]*7)])
        self.assertGreater(ce_prob(a,0,1.)[0],ce_prob(b,0,1.)[0])

    def test_translation_invariance(self):
        a=np.array([2.,3.,1.,*([-np.inf]*6)])
        self.assertAlmostEqual(ce_prob(a,0,.1)[0],ce_prob(a+4.,0,.1)[0],places=14)

    def test_regret_and_signed_contract_terms(self):
        from fractions import Fraction as F
        m=dict(actions=['cfg/a/0','cfg/b/0','idle'],deadlines={'cfg/a/0':1,'cfg/b/0':2},mask=[True,True,False],
            h_mask=[True,True,False],target=0,guidance=['1','0','0'],config='test',
            record_index=0,input_hash='synthetic',tick=0,last=False,retry=False,
            dominance=None,critical=False,region='high-confidence')
        demo=dict(features=[[0]*27,[1]*27,[2]*27],mask=m['mask'],target=0,weight=1.)
        state=dict(meta=m,demo=demo,flowids=['a'],root=None,
            terms=[([F(2)],[F(-1)]),([F(0)],[F(0)]),([F(0)],[F(0)])])
        conf=dict(high_regret_threshold='1/20',engineering_tolerance={'absolute':1e-10})
        b=np.array([0.,0.,*([-np.inf]*7)]);a=np.array([0.,1.,*([-np.inf]*7)])
        row=row_metrics('synthetic',0,b,a,state,conf)
        self.assertEqual(row['regret_delta'],'1')
        self.assertEqual(row['regret_terms_after']['a'],dict(Z_X='2',Y_U='-1'))
        self.assertTrue(row['zero_to_positive'] and row['high_enter'])

    def test_teacher_multi_optimum_change_has_zero_regret(self):
        from fractions import Fraction as F
        m=dict(actions=['cfg/a/0','cfg/b/0','idle'],deadlines={'cfg/a/0':1,'cfg/b/0':2},mask=[True,True,False],
            h_mask=[True,True,False],target=0,guidance=['1','1','0'],config='test',
            record_index=0,input_hash='synthetic',tick=0,last=False,retry=False,
            dominance=None,critical=False,region='free')
        demo=dict(features=[[0]*27,[1]*27,[2]*27],mask=m['mask'],target=0,weight=.1)
        state=dict(meta=m,demo=demo,flowids=['a'],root=None,
            terms=[([F(1)],[F(0)]),([F(1)],[F(0)]),([F(0)],[F(0)])])
        conf=dict(high_regret_threshold='1/20',engineering_tolerance={'absolute':1e-10})
        row=row_metrics('synthetic',0,np.array([0.,0.,*([-np.inf]*7)]),
            np.array([0.,1.,*([-np.inf]*7)]),state,conf)
        self.assertTrue(row['changed'] and row['teacher_multiple_optima'])
        self.assertEqual(row['regret_after'],'0')


def checks():
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(MetricCases)
    result=unittest.TextTestRunner(verbosity=1).run(suite)
    assert result.wasSuccessful()
    return dict(passed=True,tests=result.testsRun,synthetic_only=True,
                policy_forwards=0,gradients=0,optimizer_step_calls=0)
