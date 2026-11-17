"""Post-fit diagnostics and pre-policy sample-count correction, no refitting."""
from dataclasses import replace
from fractions import Fraction as F
from statistics import mean
from copy import deepcopy
from r20_6g_tsn.structured_rl.opportunity import JointOpportunity
from r20_6g_tsn.research.stage8c3c.test_structured import fixture
from rl_training.stage8c4f_approximator import Fitted,samples,MODEL,np
from .experiment import build_row,rows_pred
from .common import *

def main():
    d=read(OUT/'dataset.json');fit=Fitted.load_diagnostic(OUT/'supervised_O1_diagnostic.pt',samples(d['development']+d['teacher']+d['supplement'],'O1'))
    ob,ct,op=fixture(deadlines=(61440,56400,56400),z=(F(11,10),1,1))
    ob2=replace(ob,packets=(*ob.packets[:2],replace(ob.packets[2],ready=50000)),candidate_ids=tuple(p.packet_id for p in ct.candidates if p.packet_id!='C'))
    ct2=replace(ct,candidates=tuple(p for p in ct.candidates if p.packet_id!='C'));op2=JointOpportunity(MODEL).calculate(ob2,ct2)
    r1=build_row('ext/1','ext',ob,ct,op);r2=build_row('ext/2','ext',ob2,ct2,op2);pred=rows_pred(fit,[r1,r2],'O1');coords=[]
    for a in op2.action_ids:
        j1=op.action_ids.index(a);j2=op2.action_ids.index(a)
        td=np.array(r2['target'][j2])-np.array(r1['target'][j1]);pd=pred['ext/2'][j2]-pred['ext/1'][j1]
        for f in range(2):coords.append(dict(action=a,flow=op.flow_ids[f],exact_delta_X=float(td[f,0]),
            predicted_delta_X=float(pd[f,0]),exact_delta_U_over_T=float(td[f,1]),predicted_delta_U_over_T=float(pd[f,1]),
            nonzero_exact=bool(abs(td[f,0])>1e-8),correct_direction=bool(td[f,0]*pd[f,0]>0) if abs(td[f,0])>1e-8 else None))
    active=[r for r in coords if r['nonzero_exact']]
    write('externality_audit.json',dict(first_two_packets_and_local_flows_unchanged=True,coordinates=coords,
        active_exact_coordinates=len(active),correct_nonzero_direction=sum(r['correct_direction'] for r in active),
        externality_fidelity_passed=bool(active and all(r['correct_direction'] for r in active)),
        explicit_negative_result='Nonlocal response alone is insufficient. In this preregistered third-flow readiness perturbation the model reverses both true nonzero target-flow X changes.',
        supervised_refits=0))
    # Keep v1 byte-identical. Correct only the prospective recovery-count design
    # BEFORE any new policy/episode, with explicit immutable version history.
    oldpath=ROOT/'configs/STAGE8C4F_PROSPECTIVE_DEV_V2.json';v1=read(oldpath);v2=deepcopy(v1)
    v2['id']='PROSPECTIVE-DEVELOPMENT-V2-RESOLUTION-v2';v2['previous_version_sha256']=sha(oldpath)
    for s in v2['scenarios']:
        if 'recovery' in s['id']:
            s['recovery_burst_interval_ticks']=[320*30720,832*30720]
            s['arrival_rule']='Primary flows use fixed Class A/B periods over the full horizon. B1 and B2 use their unchanged 4ms Class B period ONLY during [320ms,832ms); each contributes 128 packets. No outcome-driven arrivals.'
            s['transient_B_packet_count']=128
    v2['generation_rule']='Per-flow fixed phase+integer k*period while generation<H. Recovery B1/B2 activate [320ms,832ms) at 4ms period; primary A0/B0 continue. Stable scenario/flow/k packet IDs.'
    v2['resolution_correction_reason']='v1 320ms burst produced only 80 transient B packets (1.25pp grid). 512ms produces 128 (.78125pp), meeting the predeclared <=1pp grid. No model or policy result motivated this correction.'
    v2['all_declared_flows_N_at_least_100']=True
    newpath=ROOT/'configs/STAGE8C4F_PROSPECTIVE_DEV_V2_FINAL.json'
    if newpath.exists():raise FileExistsError('V2 final already frozen')
    newpath.write_text(__import__('json').dumps(encode(v2),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    write('prospective_v2_final_freeze.json',dict(path=newpath.relative_to(REPO).as_posix(),sha256=sha(newpath),
        draft_sha256=sha(oldpath),draft_preserved=True,old_development_sha=sha(DEV),
        reason=v2['resolution_correction_reason'],policy_updates=0,generated=False,certification_replaced=False))
    print('Cross-flow audit:',len(active),'true nonzero coordinates,',sum(r['correct_direction'] for r in active),'correct; prospective final counts frozen',flush=True)

if __name__=='__main__':main()
