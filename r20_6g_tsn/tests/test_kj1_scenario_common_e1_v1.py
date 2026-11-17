import copy
from dataclasses import replace
import itertools
import pickle
from pathlib import Path
import types
from types import SimpleNamespace
import unittest

from r20_6g_tsn.research import kj1_scenario_common_e1_v1 as M

R,C,S=M.R,M.C,M.S


def rows():
    return tuple(C.SourceMessage(u,cls,g*R.MS,cls,bytes(range(20))) for u,cls,g in
                 ((0,'A0',0),(1,'A1',1),(2,'B0',0),(3,'B1',2),(10,'E2',1)))


def run_episode(episode):
    while not episode.complete: episode.step()
    return episode.result()


def exhaustive(weights,limit):
    best=0.
    for count in range(1,limit+1):
        for ids in itertools.combinations(range(len(weights)),count):
            for slots in itertools.permutations(range(len(weights[0])),count):
                best=max(best,sum(weights[i][j] for i,j in zip(ids,slots)))
    return best


class CommonE1Tests(unittest.TestCase):
    def test_source_sampler_and_complete_denominator_are_reproducible(self):
        a=M.generate_source('technical_sampler_only')
        b=M.generate_source('technical_sampler_only')
        self.assertEqual(a,b)
        receipt=S.complete_source_receipt(a,1005*R.MS)
        self.assertEqual(receipt['counts'],S.EXPECTED_COUNTS)
        self.assertTrue(all(0<s.generation_tick<999*R.MS for s in a if s.class_id=='E2'))
        self.assertNotEqual(a,M.generate_source('different_technical_sampler'))

    def test_matching_beats_greedy_counterexample_and_agrees_with_exhaustive(self):
        for values in ((.9,.8,.8,0.),(1.,1.,0.,0.),(0.,0.,0.,0.),(.2,.5,.9,.6)):
            matrix=[list(values[:2]),list(values[2:])]
            for limit in (1,2):
                pairs=M.maximum_weight_matching(matrix,limit)
                self.assertLessEqual(len(pairs),limit)
                self.assertEqual(len({i for i,j in pairs}),len(pairs))
                self.assertEqual(len({j for i,j in pairs}),len(pairs))
                self.assertAlmostEqual(sum(matrix[i][j] for i,j in pairs),exhaustive(matrix,limit))
        matrix=[[.9,.8],[.8,0.]]
        self.assertEqual(set(M.maximum_weight_matching(matrix,2)),{(0,1),(1,0)})

    def test_three_by_three_assignment_matches_exhaustive(self):
        for seed in range(8):
            matrix=[[(i*7+j*11+seed*3)%13/13 for j in range(3)] for i in range(3)]
            pairs=M.maximum_weight_matching(matrix,2)
            self.assertAlmostEqual(sum(matrix[i][j] for i,j in pairs),exhaustive(matrix,2))

    def test_delta_transport_equals_public_port_and_detaches_data(self):
        e=M.CommonEpisode(rows(),phase=0,policy='FIFO',horizon=6*R.MS,scope='technical_subset')
        e.runtime.advance(R.MS)
        expected=S.ControllerPort(e.runtime).observation()['feedback']
        actual=e.port.drain()
        self.assertEqual(tuple(expected),actual)
        self.assertFalse(e.port.drain())
        self.assertTrue(actual)
        actual[0][1]['ue']=9999
        self.assertNotEqual(e.runtime._public[0][1]['ue'],9999)
        self.assertTrue(all(ready<R.MS for ready,row in expected))

    def test_public_resource_gate_matches_actual_small_and_full_admission(self):
        law,endpoint=M.binding(scope='technical_subset')
        p=M.PublicState(law,endpoint,4*R.MS)
        rt=S.ScenarioRuntime(endpoints=endpoint,law=law,horizon_end_tick=4*R.MS,
                             gateway_policy='causal_fifo',mode='IDEAL_STRUCTURE')
        rt.register_sources([]);rt.advance(0)
        count=0
        for row in p.rows():
            g=p.grant(50+count,row)
            if p.legal(g):
                S.ControllerPort(rt).submit(g);p.commit(g);count+=1
        self.assertGreater(count,0)
        self.assertEqual(dict(p.ledger.controls),dict(rt.ledger.controls))
        self.assertEqual(p.ledger.grants,rt.ledger.grants)
        self.assertFalse(p.legal(replace(p.ledger.grants[0],grant_id='overlap',ue=9000)))

    def test_public_support_uses_availability_not_N2(self):
        law,endpoint=M.binding(scope='technical_subset');p=M.PublicState(law,endpoint,6*R.MS)
        u=10;sl,sy=p._cells[(u//2)//12]
        sr_sent=R.span(2,sl,sy,1)[0];ready=R.span(2,sl,sy,1)[1]+R.DECODE
        p.observe(ready+1,((ready,{'ue':u,'kind':'SR','epoch_observed':2}),))
        self.assertEqual((p.ue(u).lo,p.ue(u).hi),(max(1,(sr_sent-2*R.MS)//R.MS+1),sr_sent//R.MS))
        self.assertEqual(p.law.assembly_lead_ticks,0)

    def test_repeated_sr_does_not_invent_a_new_source(self):
        law,ep=M.binding(scope='technical_subset');p=M.PublicState(law,ep,10*R.MS)
        for epoch in (2,4):
            sl,sy=p._cells[(10//2)//12];ready=R.span(epoch,sl,sy,1)[1]+R.DECODE
            p.observe(ready+1,((ready,{'ue':10,'kind':'SR','epoch_observed':epoch}),))
        self.assertEqual(p.ue(10).hi,2)
        self.assertEqual(len(p.ue(10).request_times),2)

    def test_zero_bsr_clears_demand_but_does_not_prove_protocol_completion(self):
        law,ep=M.binding(scope='technical_subset');p=M.PublicState(law,ep,6*R.MS)
        p.tick=2*R.MS
        row=next(row for row in p.rows() if row[4]==12 and row[2]==4)
        g=p.grant(10,row);p.commit(g);p.ue(10).positive_bsr=True
        ready=g.interval[1]+R.DECODE
        record=dict(ue=10,kind='PUSCH',grant_id=g.grant_id,crc='OK',bsr=({'lcg':1,'lower_bytes':0},),
                    rlc=(),complete_protocols=(),pid=g.pid,receive_tick=ready)
        p.observe(ready+1,((ready,record),))
        self.assertFalse(p.ue(10).positive_bsr);self.assertFalse(p.ue(10).completed)

    def test_all_three_policies_use_same_endpoint_and_preserve_periodic_fixture(self):
        for phase in (0,1920):
            for policy in ('FIFO','DEADLINE','MATCH'):
                with self.subTest(phase=phase,policy=policy):
                    e=M.CommonEpisode(rows(),phase=phase,policy=policy,horizon=6*R.MS,scope='technical_subset')
                    result=run_episode(e)
                    self.assertEqual(sum(x['generated'] for x in result['summary']['classes'].values()),5)
                    self.assertTrue(all(result['summary']['classes'][c]['timely']==1 for c in ('A0','A1','B0','B1')))
                    self.assertEqual(result['training_updates'],0)
                    self.assertEqual(result['timely'],sum(v[1] for v in e.journal.values()))
                    self.assertEqual(e.public.shadow._finishes,e.runtime._cqf._finishes)

    def test_checkpoint_continuation_preserves_actions_reward_and_VQ(self):
        e=M.CommonEpisode(rows(),phase=1920,policy='MATCH',horizon=6*R.MS,scope='technical_subset')
        for _ in range(8): e.step()
        recovered=pickle.loads(pickle.dumps(e))
        a,b=run_episode(e),run_episode(recovered)
        for key in ('grant_sha256','private_journal_sha256','debt_sha256','timely','runtime_costs'):
            self.assertEqual(a[key],b[key],key)

    def test_private_births_do_not_change_actor_before_public_evidence(self):
        versions=[]
        for g in (1,2):
            source=C.SourceMessage(10,'E2',g*R.MS,'hidden',bytes(range(20)))
            e=M.CommonEpisode([source],phase=0,policy='DEADLINE',horizon=6*R.MS,scope='technical_subset')
            e.runtime.advance(R.MS)
            e.public.observe(R.MS,e.port.drain())
            versions.append((e.public.ues,e.public.candidates(),e.policy.choose(e.public)))
        self.assertEqual(*versions)

    def test_forecast_reconstructs_only_public_received_frames(self):
        law,ep=M.binding(1920,'technical_subset');p=M.PublicState(law,ep,1005*R.MS)
        records=[]
        for u in range(10,14):
            g=R.Grant(f'E1:{u}',u,999,1,4,(u-10)*12,12,1,0,999,'first',1)
            p.grants[g.grant_id]=g
            ready=g.interval[1]+R.DECODE
            records.append((ready,dict(ue=u,kind='PUSCH',grant_id=g.grant_id,crc='OK',
                bsr=(),rlc=(),complete_protocols=((4,0),),pid=1,receive_tick=ready)))
        p.observe(ready+1,records)
        self.assertEqual(len(p.arrivals),4)
        p.observe(ready+2000,())
        self.assertEqual(len(p.shadow._arrived),4)
        predicted=p.forecast_finish(ready+3000)
        self.assertGreater(predicted,ready+3000+R.DECODE+R.FORWARD)
        self.assertFalse(hasattr(p,'runtime'))

    def test_private_reward_does_not_pay_a_future_planned_finish(self):
        e=M.CommonEpisode(rows(),phase=0,policy='FIFO',horizon=6*R.MS,scope='technical_subset')
        e.runtime.advance(R.span(0,1,2)[1]+R.DECODE+R.FORWARD)
        e.settle()
        self.assertFalse(e.journal)
        e.runtime.advance(R.MS);e.settle()
        self.assertTrue(e.journal)
        self.assertTrue(all(f<=e.runtime.tick for f,ok in e.journal.values()))

    def test_control_points_preserve_SSB_and_horizon(self):
        points=M.control_points(21*R.MS)
        self.assertEqual(len(points),21*3-2)
        self.assertEqual(points[0],0)
        self.assertTrue(all(p<21*R.MS for p in points))

    def test_ideal_empty_feedback_retires_stale_BSR_without_faking_delivery(self):
        law,ep=M.binding(scope='technical_subset');p=M.PublicState(law,ep,6*R.MS)
        p.tick=2*R.MS
        row=next(row for row in p.rows() if row[4]==12 and row[2]==4)
        g=p.grant(10,row);p.commit(g)
        state=p.ue(10);state.positive_bsr=True
        cutoff=p.law.assembly(g.interval[0]).tick
        state.request_times=(cutoff-1,cutoff+1)
        ready=g.interval[1]+R.DECODE
        record=dict(ue=10,kind='PUSCH',grant_id=g.grant_id,crc='FAIL_OR_DTX',bsr=(),rlc=(),
                    complete_protocols=(),pid=g.pid,receive_tick=ready)
        p.observe(ready+1,((ready,record),))
        self.assertFalse(state.positive_bsr)
        self.assertFalse(state.completed)
        self.assertEqual(state.request_times,(cutoff+1,))
        state.request_times=()
        self.assertNotIn(10,p.candidates())

    def test_cost_repair_preserves_all_policy_actions_on_saved_public_state(self):
        base=Path(__file__).resolve().parents[1]/'artifacts/kj1_scenario_common_e1_v1_20261102'
        original=(base/'code.before_cost_repair.py').read_text(encoding='utf-8')
        original=original[original.index('class CausalPolicy:'):original.index('class CommonEpisode:')]
        namespace=dict(vars(M));exec(compile(original,'preserved_original_policy','exec'),namespace)
        for name in ('FIFO','DEADLINE','MATCH'):
            a=pickle.loads((base/'engineering_public_snapshot.pkl').read_bytes());b=copy.deepcopy(a)
            old,new=namespace['CausalPolicy'](name),M.CausalPolicy(name)
            for _ in range(8):
                ga,gb=old.choose(a),new.choose(b)
                self.assertEqual(ga,gb,name)
                if ga is None: break
                a.commit(ga);b.commit(gb)

    def test_indexed_legality_matches_original_ledger_across_bound_menu(self):
        law,ep=M.binding(scope='technical_subset');p=M.PublicState(law,ep,8*R.MS)
        comparisons=0
        for tick in M.control_points(4*R.MS):
            p.observe(tick,())
            for u in (0,1,2,3,10,11):
                for row in p.rows():
                    for pid in (0,1,2):
                        g=p.grant(u,row,pid=pid)
                        self.assertEqual(p.legal(g),p.legal_reference(g),(tick,u,row,pid))
                        comparisons+=1
            for row in p.rows():
                g=p.grant(10,row)
                if p.legal(g): p.commit(g);break
        self.assertGreater(comparisons,1000)

    def test_active_timer_index_preserves_RLC_expiry(self):
        law,ep=M.binding(scope='technical_subset')
        old=S.ProfiledRx(5*R.MS,S.ProfiledGateway(ep),ep)
        entity=C.V3.RlcUmRx(5*R.MS)
        entity.receive(M.B.UmPdu(2,0,1,bytes(22)).encode(),0)
        entity.receive(M.B.UmPdu(2,2,1,bytes(22)).encode(),10)
        old.rlc[10,4]=entity
        new=M.ActiveTimerRx.promote(copy.deepcopy(old))
        old.advance(10*R.MS+50);new.advance(10*R.MS+50)
        self.assertEqual(vars(old.rlc[10,4]),vars(new.rlc[10,4]))
        self.assertFalse(new.active_rlc)

    def test_indexed_executor_matches_saved_original_continuation(self):
        base=Path(__file__).resolve().parents[1]/'artifacts/kj1_scenario_common_e1_v1_20261102'
        data=(base/'engineering_runtime_snapshot.pkl').read_bytes()
        a,b=pickle.loads(data),pickle.loads(data)
        a.public.legal=types.MethodType(M.PublicState.legal_reference,a.public)
        b.runtime._rx=M.ActiveTimerRx.promote(b.runtime._rx)
        for _ in range(3): a.step();b.step()
        self.assertEqual(a.grant_log,b.grant_log)
        self.assertEqual(a.runtime._public,b.runtime._public)
        self.assertEqual(a.runtime.trace,b.runtime.trace)
        self.assertEqual(a.runtime.costs,b.runtime.costs)
        self.assertEqual(a.journal,b.journal)
        self.assertEqual(a.public.debt.snapshot(),b.public.debt.snapshot())

    def test_lifetime_indices_preserve_full_predicate_and_execution(self):
        base=Path(__file__).resolve().parents[1]/'artifacts/kj1_scenario_common_e1_v1_20261102'
        data=(base/'lifetime_runtime_snapshot.pkl').read_bytes()
        a,b=pickle.loads(data),pickle.loads(data)
        def full_candidates(state):
            pending={g.ue for g in state.active}
            return tuple(u for u,s in sorted(state.ues.items()) if u not in pending and
                         (s.request_times or s.positive_bsr and not s.completed))
        a.public.candidates=types.MethodType(full_candidates,a.public)
        a.retire_intervals=lambda:None
        for _ in range(3):
            self.assertEqual(full_candidates(b.public),b.public.candidates())
            a.step();b.step()
        self.assertEqual(a.grant_log,b.grant_log)
        self.assertEqual(a.runtime._public,b.runtime._public)
        self.assertEqual(a.runtime.trace,b.runtime.trace)
        self.assertEqual(a.journal,b.journal)
        self.assertEqual(a.runtime._actual_intervals,b.retired_interval_history+b.runtime._actual_intervals)


if __name__=='__main__': unittest.main()
