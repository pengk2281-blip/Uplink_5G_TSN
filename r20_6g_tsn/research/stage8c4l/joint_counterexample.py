"""Retained small teacher geometry migrated to frozen exact O, no training."""
from fractions import Fraction as F
from .common import write
from .geometry import evaluate,best
from ...structured_rl.contracts import make_contract
from ...structured_rl.observer import PublicPacket,FlowView,Observation
from ...structured_rl.optimized_opportunity import OptimizedJointOpportunity
from ...baselines.base_scheduler import Candidate,Context
from ...model.config import load_model_config
from ..stage8c4k.counterexamples import debt

def main():
    m=load_model_config(require_verified_gates=False);origin=3072000;rows=[];strict=[]
    histories=([0,0]+[1]*8,[0]*5,[1]*5)
    states=tuple((len(h),sum(h),debt(h)) for h in histories)
    for third,strict_history in [(d,False) for d in (30720,42240,49920,56400,61440)]+[(d,True) for d in (49920,61440)]:
        dd=(61440,56400,third);pp=tuple(PublicPacket(chr(65+i),chr(65+i),origin,origin+d,
            origin+m.preparation_ticks) for i,d in enumerate(dd))
        op=next(q for q in m.opportunities(origin+7688) if q.start_tick==origin+7688)
        cc=tuple(Candidate(p.packet_id,p.flow_id,p.flow_id,p.generation,p.deadline,p.ready,0,256) for p in pp)
        ct=Context(op.start_tick,op.opportunity_id,op.end_tick,op.rb_indices,op.budget_bits,cc,(),len(pp),())
        ss=states if strict_history else ((5,2,F(8,5)),)*3
        ff=tuple(FlowView(make_contract(p.flow_id),z,None,origin,None,None,1,True,n,k,0,F(0)) for p,(n,k,z) in zip(pp,ss))
        obs=Observation(ct.tick,ff,pp,tuple(p.packet_id for p in cc),m.cqf_phase_ticks,len(pp))
        O=OptimizedJointOpportunity(m).calculate(obs,ct);v=evaluate(obs,O,m)
        ranked=sorted((v['P2'][j] for j,ok in enumerate(O.legal_mask) if ok),reverse=True)
        row=dict(third_deadline=third,Z=[f.Z for f in ff],N=[f.N for f in ff],M=[f.M for f in ff],
            H=O.H,mask=O.legal_mask,X=O.X,PCI=v['PCI'],P2=v['P2'],action=best(v['P2'],O,ct),
            top_gap=ranked[0]-ranked[1] if len(ranked)>1 else None)
        (strict if strict_history else rows).append(row)
    out=dict(rows=rows,changed_joint_X=len({tuple(tuple(r) for r in v['X']) for v in rows})>1,
        changed_P2_pressure=len({v['P2'] for v in rows})>1,changed_choice=len({v['action'] for v in rows})>1,
        fixed_history=True,teacher_scope='retained three-packet finite timing diagnostic, not added business/evaluation config',
        exact_frozen_O=True,DP_Q_input=False,future_truth_input=False,policy_updates=0)
    assert out['changed_joint_X'] and out['changed_P2_pressure']
    # The equal-history example includes tied scores. Do not attribute its EDF
    # tie-breaking to O. A second, fixed *valid* history vector isolates a strict
    # O-driven preference change while every flow's H and legality stay equal.
    assert strict[0]['H']==strict[1]['H'] and strict[0]['mask']==strict[1]['mask']
    assert strict[0]['action']!=strict[1]['action'] and all(r['top_gap']>0 for r in strict)
    out.update(equal_history_choice_may_use_EDF_ties=True,strict_fixed_history_rows=strict,
        strict_histories=histories,strict_H_unchanged=True,strict_unique_top_changed=True,
        refinement_reason='exclude EDF/H tie-breaking as cause of the claimed opportunity preference change')
    write('joint_counterexample.json',out);print('Actual exact O counterexample',out['changed_choice'],flush=True)
if __name__=='__main__':main()
