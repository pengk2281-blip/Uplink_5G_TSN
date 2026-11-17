"""Causal/structural/safety tests, never fitting a policy or reading held-out."""
import inspect
import unittest
from copy import deepcopy
from dataclasses import replace
from fractions import Fraction as F
from pathlib import Path
from rl_training.stage8c4f_approximator import public_state,samples,Fitted,np,MODEL
from r20_6g_tsn.research.stage8c3c.test_structured import fixture
from r20_6g_tsn.baselines.base_scheduler import FeedbackObservation
from .common import *
from .experiment import build_row,rows_pred
from .safety import top1_certificate,guidance_bound,empirical_fallback

class ApproximationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=read(OUT/'dataset.json');cls.rows=cls.data['development']+cls.data['teacher']+cls.data['supplement']
        cls.shape=samples(cls.rows,'O1');cls.fit=Fitted.load_diagnostic(OUT/'supervised_O1_diagnostic.pt',cls.shape)
    def test_reader_forbids_certification(self):
        with self.assertRaises(PermissionError):read(ROOT/'artifacts/stage8c3c/certification_traces.json')
    def test_protocol_identity(self):
        self.assertEqual(sha(ROOT/'docs/STAGE8C4F_PROTOCOL.md'),read(OUT/'entry.json')['protocol_sha'])
    def test_existing_files_identity(self):self.assertEqual(changes(),[])
    def test_source_has_no_future_or_target_feature_reads(self):
        source=inspect.getsource(public_state)
        self.assertNotIn('op.X',source);self.assertNotIn('op.U',source);self.assertNotIn('root_q',source)
        self.assertNotIn('private_TB_outcomes',source)
    def test_future_packet_rejected(self):
        ob,ct,_=fixture()
        with self.assertRaises(ValueError):
            # The immutable Observation rejects this before helper execution.
            bad=replace(ob,packets=(replace(ob.packets[0],generation=ct.tick+1),ob.packets[1]))
            public_state(bad,ct)
    def test_future_feedback_rejected(self):
        ob,ct,_=fixture();ct=replace(ct,feedback_history=(FeedbackObservation('A',ct.tick+1,1,True),))
        with self.assertRaises(ValueError):public_state(ob,ct)
    def test_stale_observation_rejected(self):
        ob,ct,_=fixture()
        with self.assertRaises(ValueError):public_state(replace(ob,tick=ct.tick+1),ct)
    def test_over_eight_not_silent_truncation(self):
        ob,ct,_=fixture();ct=replace(ct,candidates=ct.candidates*5)
        with self.assertRaises(ValueError):public_state(ob,ct)
    def test_public_H_464_same_as_frozen(self):
        self.assertEqual(len(self.data['teacher']),464)
        # Dataset construction checked all 464; also independently recompute a
        # difficult last-retry case without a teacher-coordinate feature.
        ob,ct,op=fixture(deadlines=(19200,61440),attempts=(1,0),z=(1,10**9))
        s=public_state(ob,ct);self.assertEqual(s['mask'],op.legal_mask);self.assertEqual(s['H'],op.H)
    def test_no_training_validation_group_overlap(self):
        for r in read(OUT/'comparison.json')['results']:
            for fold in r['fits']:
                self.assertFalse(set(fold['fit_groups'])&set(fold['validation_groups']))
                self.assertEqual(fold['geometry_overlap'],0)
    def test_teacher_repeat_geometry_grouped(self):
        by={}
        for r in self.data['teacher']:
            by.setdefault(r['geometry'],set()).add(r['group'])
        self.assertTrue(all(len(v)==1 for v in by.values()))
    def test_O1_features_independent_of_VQ(self):
        a=self.data['development'][0];b=deepcopy(a)
        b['features']['Z']=[99999]*len(b['features']['Z']);b['features']['Y_T']=[99999]*len(b['features']['Y_T'])
        x,y=samples([a],'O1'),samples([b],'O1')
        for k in ('flat','pad','local'):self.assertTrue(np.array_equal(x[k],y[k]))
    def test_O1_predictions_debt_invariant(self):self.assertTrue(read(OUT/'mechanism.json')['O_debt_invariant'])
    def test_forward_needs_no_teacher_labels(self):
        original=self.data['development'][0];clean=deepcopy(original)
        del clean['target'];del clean['G']
        p=rows_pred(self.fit,[original],'O1')[original['id']]
        q=rows_pred(self.fit,[clean],'O1')[clean['id']]
        self.assertTrue(np.array_equal(p,q))
    def test_guidance_changes_with_debt(self):self.assertTrue(read(OUT/'mechanism.json')['guidance_changes_with_debt'])
    def test_permutation_equivariance(self):self.assertTrue(read(OUT/'mechanism.json')['flow_permutation_equivariant'])
    def test_prediction_finite(self):self.assertTrue(np.isfinite(self.fit.predict(self.shape)).all())
    def test_X_clipped_to_known_packet_count(self):
        rr=self.data['development'][:3];p=rows_pred(self.fit,rr,'O1')
        for r in rr:
            self.assertTrue((p[r['id']][:,:,0]>=0).all())
            self.assertTrue((p[r['id']][:,:,0]<=np.array(r['features']['counts'])).all())
    def test_time_channel_mask_preserved(self):
        rr=self.data['development'][:3];p=rows_pred(self.fit,rr,'O1')
        for r in rr:self.assertTrue((p[r['id']][:,np.logical_not(r['features']['time_masks']),1]==0).all())
    def test_save_load_identical(self):self.assertTrue(read(OUT/'mechanism.json')['checkpoint_save_load_equal'])
    def test_certificate_strict_margin(self):
        self.assertEqual(top1_certificate([2,1],[.49,.49],[0,1]),(0,True))
        self.assertEqual(top1_certificate([2,1],[.5,.5],[0,1]),(0,False))
    def test_nonuniform_bound(self):self.assertEqual(top1_certificate([3,1],[1.5,.2],[0,1]),(0,True))
    def test_bound_counterexample(self):
        # If the claimed envelope is not valid, a positive gap cannot certify.
        selected,safe=top1_certificate([2,1],[.1,.1],[0,1])
        self.assertTrue(safe);self.assertNotEqual(selected,max(range(2),key=[0,3].__getitem__))
    def test_guidance_error_units(self):self.assertAlmostEqual(guidance_bound([2,3],[4,0],.1,.2),1.3)
    def test_invalid_bounds(self):
        with self.assertRaises(ValueError):guidance_bound([1],[-1],.1,.1)
        with self.assertRaises(ValueError):top1_certificate([1],[-1],[0])
    def test_fallback_cannot_use_truth(self):
        self.assertEqual(tuple(inspect.signature(empirical_fallback).parameters),('scores','legal','envelope'))
        self.assertTrue(empirical_fallback([1,.9],[0,1],.1))
        self.assertFalse(empirical_fallback([1,.9],[0],.1))
    def test_core_H_legality_preserved(self):self.assertTrue(read(OUT/'mechanism.json')['H_legal_100'])
    def test_raw_failure_cannot_hidden_by_fallback(self):
        m=read(OUT/'mechanism.json');self.assertLess(m['core_raw_optimal'],m['named_case_count'])
        self.assertEqual(m['core_hybrid_optimal'],m['named_case_count'])
    def test_nonlocal_response_not_fidelity_claim(self):
        a=read(OUT/'externality_audit.json');self.assertEqual(a['active_exact_coordinates'],2)
        self.assertFalse(a['externality_fidelity_passed'])
    def test_fixed_supervised_budget(self):
        for r in read(OUT/'comparison.json')['results']:
            for f in r['fits']:
                self.assertEqual(f['policy_updates'],0)
                self.assertEqual(f['supervised_updates'],0 if r['model']=='B0' else 240)
    def test_miss_resolution(self):
        r=read(OUT/'resolution.json');g={v['N']:v for v in r['miss_grids']}
        self.assertEqual(g[8]['miss_grid_percent'],12.5);self.assertEqual(g[8]['max_miss_at_epsilon_01'],0)
        self.assertEqual(g[100]['miss_grid_percent'],1);self.assertEqual(g[100]['max_miss_at_epsilon_01'],10)
    def test_time_resolution_not_report_quantization(self):
        r=read(OUT/'resolution.json');self.assertLess(r['one_tick_ns'],125000)
        self.assertTrue(all(h['cycle_is_not_quantization_unit'] for h in r['availability']))
    def test_prospective_versions_preserved(self):
        rec=read(OUT/'prospective_v2_final_freeze.json');self.assertEqual(sha(REPO/rec['path']),rec['sha256'])
        p=read(REPO/rec['path']);self.assertEqual(p['episodes_per_seed'],6);self.assertEqual(p['policy_seeds'],[42,7])
        self.assertFalse(p['training_authorized']);self.assertEqual(p['horizon_ms'],1280)
        self.assertTrue(all(s.get('transient_B_packet_count',100)>=100 for s in p['scenarios']))

if __name__=='__main__':unittest.main()
