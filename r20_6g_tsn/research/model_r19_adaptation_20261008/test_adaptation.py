"""Standards worksheet, scope guards, physical equivalence and privilege checks."""
from copy import deepcopy
from dataclasses import asdict, replace
from fractions import Fraction as F
import unittest
from .build import BASE, OUT, PROFILE, REGISTRY, MIXED, read, sha
from ...model.config import load_model_config as load_historical
from ...model.r19_adapter import load_r19_model_config, _check_equivalence
from ...model.event_engine import Simulator
from ...model.traffic import PacketSpec
from ...parameters import validate_study

class AdaptationTests(unittest.TestCase):
    def setUp(self):
        self.old=load_historical(require_verified_gates=False); self.new=load_r19_model_config(require_review=False)
        self.profile=read(PROFILE); self.mixed=read(MIXED)

    def test_all_81_values_preserved_but_new_profile_binding(self):
        old=read(BASE/'configs/study_profile.json')
        self.assertEqual(len(self.profile['parameters']),81)
        self.assertEqual({k:v['value'] for k,v in old['parameters'].items()},
                         {k:v['value'] for k,v in self.profile['parameters'].items()})
        a,b=asdict(self.old),asdict(self.new)
        self.assertNotEqual(a.pop('profile_sha256'),b.pop('profile_sha256'))
        self.assertEqual(a,b)

    def test_actual_published_sources_and_provenance_validate(self):
        mapping=read(OUT/'adaptation_map.json')
        self.assertEqual(len(mapping['source_documents']),6)
        for source in mapping['source_documents']:
            self.assertEqual(sha(BASE.parent/source['path']),source['sha256'])
        result=validate_study(self.profile,read(REGISTRY))
        self.assertTrue(result['valid'],result['errors'])
        self.assertTrue(result['parameter_fields_complete'])
        self.assertFalse(result['pending_required'])

    def test_no_selected_R16_NR_component_left(self):
        p=self.profile['parameters']
        self.assertFalse(any((v['source_id'] or '').startswith('STD_NR_') for v in p.values()))
        self.assertEqual(p['modulation_order']['version'],'19.5.0')
        self.assertEqual(p['tb_crc_bits']['version'],'19.4.0')
        self.assertEqual(p['duplex']['evidence_type'],'research_assumption')
        self.assertEqual(p['scenario']['version'],'20.0.0')

    def test_independent_R19_clock_and_capacity_worksheet(self):
        # Transcribed standard constants, not the historical timebase helpers.
        tc=F(1,480000*4096); tick_seconds=64*tc
        resolution=F(1,1000)/tick_seconds
        self.assertEqual(resolution,self.new.ticks_per_ms)
        useful=2048//2; cp=144//2; long_cp=cp+16
        symbols=(useful+long_cp,)+(useful+cp,)*13
        self.assertEqual(symbols,self.new.symbol_lengths)
        self.assertEqual(sum(symbols)/resolution,F(1,2))
        prep=(F(11,2)+1)*(useful+cp)
        self.assertEqual(prep,self.new.preparation_ticks)
        starts=(sum(symbols[:7]),sum(symbols)+sum(symbols[:5]))
        self.assertEqual(starts,tuple(w.start_tick for w in self.new.windows))
        budget=F(12*(12*2-6)*4)*F(434,1024)
        self.assertEqual(budget.numerator//budget.denominator-16,350)
        self.assertEqual([w.budget_bits for w in self.new.windows],[350,350])
        self.assertEqual(self.new.pdu_bits(20),256)
        self.assertEqual(self.new.cqf_cycle_bits,12500)

    def test_R19_optional_features_cannot_silently_change_bound(self):
        for key in ('sbfd_enabled','multi_panel_sTx_2Panel','dmrs_TypeEnh','ntn_enabled',
                    'inter_slot_cover_code_enabled','other_mcs_table_selectors_enabled'):
            with self.subTest(key=key):
                altered=deepcopy(self.profile);altered['r19_applicability'][key]=True
                with self.assertRaises(ValueError):_check_equivalence(altered,self.mixed)
        for key,value in [('transport_blocks_per_pusch',2),('mcs_table','5.1.3.1-2'),
                          ('pusch_repetition_type','B')]:
            altered=deepcopy(self.profile);altered['r19_applicability'][key]=value
            with self.assertRaises(ValueError):_check_equivalence(altered,self.mixed)

    def test_numerical_or_mixed_contract_change_requires_separate_review(self):
        altered=deepcopy(self.profile);altered['parameters']['max_attempts']['value']=1
        with self.assertRaises(ValueError):_check_equivalence(altered,self.mixed)
        mixed=deepcopy(self.mixed);mixed['settings']['receiver_delay_ticks']=0
        with self.assertRaises(ValueError):_check_equivalence(self.profile,mixed)

    def test_study_parameters_not_relabelled_normative(self):
        p=self.profile['parameters']
        for key in ('tb_error_probability','ack_delay_ms','decode_delay_ms','ue_preparation_ms',
                    'max_attempts','available_rb_budget','ul_resource_calendar','capacity_mapping'):
            self.assertEqual(p[key]['evidence_type'],'research_assumption')
        self.assertEqual(p['cqf_cycle_ms']['evidence_type'],'legacy_reused')
        self.assertEqual(self.mixed['settings'],read(BASE/'configs/stage8c3c.json'))
        self.assertEqual(self.mixed['provenance']['A.payload_period_survival']['version'],'19.2.0')
        self.assertEqual(self.mixed['provenance']['tsn_integration']['version'],'19.9.0')

    def test_original_three_outcome_cases_have_identical_events(self):
        for outcomes in ((True,),(False,True),(False,False)):
            with self.subTest(outcomes=outcomes):
                simulations=[]
                for config in (self.old,self.new):
                    s=Simulator(config,{'p':outcomes});s.add_trace([PacketSpec('p',0,30720)])
                    result=s.run();simulations.append((s,result))
                a,b=simulations
                self.assertEqual(a[0].log,b[0].log)
                self.assertEqual(a[1],b[1])
                self.assertEqual(asdict(a[0].packets['p']),asdict(b[0].packets['p']))

    def test_original_CQF_boundary_cases_identical(self):
        for entry in (26879,26880,26881):
            runs=[]
            for config in (self.old,self.new):
                s=Simulator(config);s.add_gateway_trace([PacketSpec('p',0,30720)],{'p':entry})
                s.run();runs.append(s)
            self.assertEqual(runs[0].log,runs[1].log)
            self.assertEqual(runs[0].packets['p'].on_time,entry==26879)

    def test_deployment_feature_permissions_are_deliberate_ablations(self):
        from ..stage8c3c.test_structured import fixture
        from ..stage8c4n.structure import safety, features
        obs,ctx,_=fixture(z=(1,2))
        changed=replace(obs,flows=(replace(obs.flows[0],Z=F(100)),obs.flows[1]))
        for method in ('B1','B2','B3','B4','B5','B6'):
            view=safety(self.new,obs,ctx,use_dominance=method not in ('B1','B2'))
            x,mask=features(self.new,obs,ctx,view,method)
            # Feature extraction accepts only model/public observation/context/safety;
            # exact O and the realized future tape are not arguments.
            y,_=features(self.new,changed,ctx,view,method)
            self.assertEqual([r[:16] for r in x],[r[:16] for r in y])
            if method in ('B1','B2'):self.assertEqual(x,y)
            else:self.assertNotEqual(x,y)
            self.assertEqual(len(mask),len(view.actions))
        v=safety(self.new,obs,ctx)
        self.assertEqual(features(self.new,obs,ctx,v,'B4'),features(self.new,obs,ctx,v,'B5'))
        self.assertEqual(features(self.new,obs,ctx,v,'B4'),features(self.new,obs,ctx,v,'B6'))

if __name__=='__main__':unittest.main()
