import unittest
from fractions import Fraction as F
from dataclasses import replace
from copy import deepcopy
from rl_training.stage8c4e_probe import causal_features,summary,ridge_cv,knn_cv_multi
from r20_6g_tsn.research.stage8c3c.test_structured import fixture
from .replay import future_tape,U_between,public_margin
from .common import *

class CausalTests(unittest.TestCase):
    def test_future_tape_does_not_mutate_trace(self):
        s=read(DEV)[0];before=canonical(s);future_tape(s,{},1);self.assertEqual(canonical(s),before)
    def test_past_attempts_keep_original_result(self):
        s=read(DEV)[0];pid=next(iter(s['private_TB_outcomes']));copy=future_tape(s,{1:pid},3)
        self.assertEqual(copy['private_TB_outcomes'][pid][0],s['private_TB_outcomes'][pid][0])
    def test_zero_replica_identity(self):
        s=read(DEV)[0];self.assertEqual(future_tape(s,{},0),s)
    def test_crn_action_independent(self):
        s=read(DEV)[0];self.assertEqual(future_tape(s,{1:'idle'},2),future_tape(s,{},2))
    def test_fixed_crn_repeat(self):
        s=read(DEV)[0];self.assertEqual(future_tape(s,{},3),future_tape(s,{},3))
    def test_O_targets_excluded_from_features(self):
        ob,ct,op=fixture();f=causal_features(ob,op,ct)
        inflated=tuple(tuple(v+100000 for v in row) for row in op.X)
        bad=replace(op,X=inflated,U=inflated,delta_X=inflated,delta_U=inflated,elapsed_ns=999999,nodes=99999)
        self.assertEqual(f,causal_features(ob,bad,ct))
    def test_causal_feature_physical_dependency(self):
        ob,ct,op=fixture();ob2=replace(ob,packets=(replace(ob.packets[0],deadline=30721),*ob.packets[1:]))
        self.assertNotEqual(causal_features(ob,op,ct),causal_features(ob2,op,ct))
    def test_feature_dimension_292(self):
        ob,ct,op=fixture();self.assertEqual(len(causal_features(ob,op,ct)),292)
    def test_half_open_U_integral(self):
        self.assertEqual(U_between([(2,7),(9,12)],5,10),3)
    def test_U_partition(self):
        seg=[(2,7),(9,12)];self.assertEqual(U_between(seg,0,12),U_between(seg,0,6)+U_between(seg,6,12))
    def test_zero_N_unknown_margin(self):
        ob,_,_=fixture();self.assertEqual(public_margin(ob.flows[0])['category'],'unknown')
    def test_boundary_scale_comes_from_count(self):
        ob,_,_=fixture();v=replace(ob.flows[0],N=5,M=1)
        self.assertEqual(public_margin(v)['margin'],0);self.assertEqual(public_margin(v)['one_packet'],F(1,5))
    def test_boundary_counterexample_objectives_conflict(self):
        d=read(OUT/'boundary_counterexample.json');self.assertNotEqual(d['drift_choice'],d['satisfaction_choice'])
    def test_CV_group_exclusion(self):
        p,folds=knn_cv_multi([[0],[0],[1],[1]],[[0],[0],[1],[1]],['a','a','b','b'])
        self.assertEqual(p,[[1.],[1.],[0.],[0.]]);self.assertTrue(all(f['train']==2 for f in folds))
    def test_ridge_CV_no_self_labels(self):
        p,_=ridge_cv([[0],[0],[1],[1]],[[0],[0],[1],[1]],['a','a','b','b'])
        self.assertEqual(p,[[1.],[1.],[0.],[0.]])
    def test_sign_baseline_must_be_reported(self):
        r=summary([1,1,1],[1,1,1]);self.assertEqual(r['majority_sign_baseline'],1.)
    def test_zero_label_has_no_fake_sign_score(self):
        r=summary([0,0],[0,0]);self.assertIsNone(r['nonzero_sign_accuracy']);self.assertIsNone(r['EV'])
    def test_reader_forbids_heldout(self):
        with self.assertRaises(PermissionError):read(OUT/'certification_do_not_open.json')
    def test_replay_scope_frozen(self):
        d=read(OUT/'replay_receipt.json');self.assertEqual(d['roots'],35);self.assertEqual(d['executor_replays'],1248)
        self.assertEqual(d['root_equality_checks'],1248);self.assertEqual(d['policy_updates'],0)
    def test_residual_decomposition_same_units(self):
        for r in read(OUT/'paired_labels.json'):
            for ch in ('Z','Y'):
                for j,q in enumerate(r['QO_delta'][ch]):
                    if q is None:continue
                    lhs=F(r['cost_delta'][ch]['long'][j])-F(q)
                    rhs=F(r['after_cut'][ch][j])+F(r['short_model_mismatch'][ch][j])
                    self.assertEqual(lhs,rhs)
    def test_reference_horizon_matches_cut(self):
        for r in read(OUT/'roots.json'):self.assertEqual(r['QO_reference_end'],r['cut']);self.assertLessEqual(r['cut'],r['horizon'])
    def test_single_frozen_controller_credit_scope(self):
        d=read(OUT/'credit_actual_A5.json');self.assertEqual(d['policy_updates'],0)
        self.assertTrue(all(r['last_delay_ticks']>=0 and r['first_delay_ticks']>=r['last_delay_ticks'] for r in d['rows']))

if __name__=='__main__':unittest.main()
