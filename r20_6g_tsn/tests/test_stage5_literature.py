import ast
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace
import unittest
from r20_6g_tsn.baselines.fdrs import QueueMatrix, FDRS
from r20_6g_tsn.baselines.joint_flow.original_policy_logic import aos_gate_allows
from r20_6g_tsn.baselines.joint_flow.r20_adapter import audit_gateway


class LiteratureComponentTests(unittest.TestCase):
    def test_matrix_shape_and_units(self):
        m=QueueMatrix.empty(('e0','e1'),30720,3840)
        self.assertEqual((len(m.rows),m.horizon),(2,8))
        self.assertEqual(m.unit,'abstract_packet_size_units')

    def test_matrix_nonintegral_horizon_is_not_silently_rounded(self):
        with self.assertRaises(ValueError):
            QueueMatrix.empty(('e0',),36864,3840)

    def test_matrix_shape_invalid(self):
        with self.assertRaises(ValueError):
            QueueMatrix(('e0',),3,((1,2),))

    def test_matrix_negative_invalid(self):
        with self.assertRaises(ValueError):
            QueueMatrix(('e0',),3,((1,-1,0),))

    def test_printed_equation_right_shift(self):
        m=QueueMatrix(('e0',),3,((1,2,3),))
        self.assertEqual(m.advance(((0,0,0),),convention='literal_equation_3').rows,((0,1,2),))

    def test_semantic_adapter_left_shift_is_explicit(self):
        m=QueueMatrix(('e0',),3,((1,2,3),))
        self.assertEqual(m.advance(((0,0,0),),convention='semantic_tau_plus_m_adapter').rows,((2,3,0),))

    def test_no_implicit_equation_repair(self):
        m=QueueMatrix(('e0',),3,((1,2,3),))
        with self.assertRaises(ValueError):
            m.advance(((0,0,0),),convention='auto')

    def test_matrix_increment_update(self):
        m=QueueMatrix(('e0',),3,((1,2,3),))
        self.assertEqual(m.advance(((4,5,6),),convention='literal_equation_3').rows,((4,6,8),))

    def test_observed_route_reservation(self):
        m=QueueMatrix.empty(('e0','e1'),30720,3840)
        m=m.reserve_observed((('e0',1),('e1',2)),size_units=2,observed_tick_index=0)
        self.assertEqual(m.rows[0][1],2)
        self.assertEqual(m.rows[1][2],2)

    def test_multiple_packets_sum_sizes_not_counts(self):
        m=QueueMatrix.empty(('e0',),30720,3840)
        for size in (1,2):
            m=m.reserve_observed((('e0',0),),size_units=size,observed_tick_index=0)
        self.assertEqual(m.rows[0][0],3)

    def test_matrix_future_unobserved_update_rejected(self):
        m=QueueMatrix.empty(('e0',),30720,3840)
        with self.assertRaises(ValueError):
            m.reserve_observed((('e0',0),),size_units=1,observed_tick_index=1)

    def test_matrix_horizon_conflict_not_hidden(self):
        m=QueueMatrix.empty(('e0','e1'),30720,3840)
        with self.assertRaises(ValueError):
            m.reserve_observed((('e0',7),('e1',8)),size_units=1,observed_tick_index=0)

    def test_matrix_unknown_route(self):
        m=QueueMatrix.empty(('e0',),30720,3840)
        with self.assertRaises(ValueError):
            m.reserve_observed((('e1',0),),size_units=1,observed_tick_index=0)

    def test_matrix_immutable(self):
        m=QueueMatrix.empty(('e0',),30720,3840)
        with self.assertRaises(FrozenInstanceError):
            m.tick_index=1

    def test_fdrs_cannot_be_mislabelled_fixed_sort(self):
        # Original DRQN decision, priority/tie-break and retry handling are not known.
        with self.assertRaisesRegex(NotImplementedError,'DRQN/QMIX'):
            FDRS().select(None)

    def test_aos_gate_equal_deadline(self):
        self.assertTrue(aos_gate_allows(age_ticks=26880,hop_count=1,cycle_ticks=3840,deadline_duration_ticks=30720))

    def test_aos_gate_one_tick_late(self):
        self.assertFalse(aos_gate_allows(age_ticks=26881,hop_count=1,cycle_ticks=3840,deadline_duration_ticks=30720))

    def test_aos_uses_all_hops(self):
        self.assertFalse(aos_gate_allows(age_ticks=26880,hop_count=2,cycle_ticks=3840,deadline_duration_ticks=30720))

    def test_aos_unit_validation(self):
        with self.assertRaises(ValueError):
            aos_gate_allows(age_ticks=1.0,hop_count=1,cycle_ticks=3840,deadline_duration_ticks=30720)

    def test_aos_predicate_is_not_actual_CQF_guarantee(self):
        result=audit_gateway(generation_tick=0,enqueue_tick=26880,deadline_tick=30720,
                             cycle_ticks=3840,delivery_tick=34560)
        self.assertTrue(result['paper_predicate_allows'])
        self.assertFalse(result['actual_on_time'])
        self.assertEqual(result['paper_optimistic_delivery_tick'],30720)

    def test_paper_component_matches_original_R16_function(self):
        # Extract ONLY the original pure predicate to avoid importing its simulator/RL.
        root=Path(__file__).resolve().parents[2]
        source=(root/'reproduction/core/simulation_v4.py').read_text(encoding='utf-8-sig')
        node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='paper_aos_gate_allows')
        node.returns=None
        for arg in node.args.args:
            arg.annotation=None
        module=ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[]))
        namespace={}
        exec(compile(module,'original_R16_pure_predicate','exec'),namespace)
        original=namespace['paper_aos_gate_allows']
        for generation_slot in (0,2):
            for slot in (generation_slot,generation_slot+6,generation_slot+7,generation_slot+8):
                for hops in (1,2):
                    for deadline_ms in (1,2):
                        flow=SimpleNamespace(generation_time=generation_slot*.125,path=list(range(hops+1)),
                                             hop_count=hops,deadline=deadline_ms)
                        old=original(SimpleNamespace(slot_duration_ms=.125),flow,slot)
                        new=aos_gate_allows(age_ticks=(slot-generation_slot)*3840,hop_count=hops,
                                            cycle_ticks=3840,deadline_duration_ticks=deadline_ms*30720)
                        self.assertEqual(new,old)


if __name__=='__main__':
    unittest.main()
