import unittest
from r20_6g_tsn.tests.test_jf_r20_channel_aware_profile_formal_stage1_v1 import ChannelAwareProfileFormalStage1Test
from r20_6g_tsn.research import jf_r20_channel_aware_profile_runtime_repaired_v2 as R
from r20_6g_tsn.research import jf_r20_channel_aware_profile_comparator_repaired_v2 as C

class RepairedRuntimeTest(ChannelAwareProfileFormalStage1Test):
    def simulate(self, method):
        return R.simulate_replay('JF_PREDICTION_V2_TECH',7,method,'POISSON10',self.formal,self.protocol,self.amendment,self.srs_population,self.link,self.recurrent,self.metadata,self.curves,self.prior_sinr,self.prior_probabilities)

    def test_population_units(self):
        p=R.SOURCE.beta_subframe_probabilities(3,4,1000)
        counts=tuple(10000*x for x in p)
        self.assertAlmostEqual(sum(counts),10000)
        self.assertAlmostEqual(C._source_event_report_mean(counts,400),9.265242432697624)

    def test_future_reports_preserve_generation_and_deadline(self):
        t=10
        rows=C._sample_transition((),C.action_vectors(self.protocol)[0],0.5,t,self.protocol,'TECH',7,(),10,self.prior_probabilities)
        self.assertTrue(rows)
        for item in rows:
            self.assertEqual(item.generation_epoch,t+1)
            self.assertEqual(item.deadline_tick,(t+3)*30720)
            ready=(t+1)*30720+15360+int(self.recurrent['fixed_model']['response_delay_ticks'])
            self.assertGreater(ready,(t+1)*30720+17568)
            self.assertLess(ready,(t+2)*30720+17568)

    def test_one_epoch_action_lead(self):
        _,d=self.simulate(R.method_spec('mpc'))
        for a,b in zip(d['decision_log'],d['decision_log'][1:]):
            self.assertEqual(a['selected_for_next'],b['applied'])

if __name__=='__main__':
    unittest.main()
