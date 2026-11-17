from dataclasses import asdict
from pathlib import Path
from time import monotonic
from .runtime import trial,validate,accepted
from .common import *
from ..g8_public_contract_rule_v1.run import rational
from ...model.config import load_model_config


def main():
    assert not OUT.exists()
    stopped=BASE/'artifacts/g8_readonly_closure_v1/decision.json'
    assert read(stopped)['stop_condition_triggered']
    frozen={}
    paths=[OLD,PROTO,stopped,S0/'delivery_manifest.json',S0/'cases.json',
           BASE/'artifacts/g8_causal_planning_v1/delivery_manifest.json',
           BASE/'artifacts/g8_causal_planning_v1/runs/causal_joint12/tape0.json',
           BASE/'artifacts/g8_causal_planning_v1/runs/causal_joint12/tape39.json',
           BASE/'research/g8_load_drift_v1/runtime.py',BASE/'research/g8_causal_planning_v1/runtime.py',
           BASE/'research/g8_planning_value_v1/model.py',BASE/'research/g8_planning_value_v1/review.py',
           BASE/'research/g8_continuation_attribution_v1/public_dp.py',
           BASE/'configs/study_profile.json',BASE/'configs/migration_profile.json',BASE/'parameters.py',
           *sorted(Path(__file__).parent.glob('*.py'))]
    paths += [BASE/'artifacts/g8_load_drift_v1/runs/recent'/f'tape{i}.json' for i in range(40)]
    paths += list((BASE/'model').glob('*.py'))+list((BASE/'structured_rl').glob('*.py'))
    for p in paths:frozen[p.relative_to(ROOT).as_posix()]=sha(p)
    s0=read(S0/'delivery_manifest.json')['bindings']
    for name,digest in s0.items():assert sha(ROOT/name)==digest
    write(OUT/'entry.json',dict(bindings=frozen,physical_model=rational(asdict(load_model_config(require_verified_gates=False))),
        new_training=False,old_branch_remains_stopped=True,planned_complete_runs=146,old_development=40,new_development=16,
        train_gate_frozen_before_results=True))
    started=monotonic();tapes=read(OLD);new=[];uniforms=[]
    for i in range(16):
        t,u=fresh(tapes[0],i);assert t['packets']==tapes[0]['packets'];new.append(t);uniforms.append(u)
    write(OUT/'fresh_tapes.json',new);write(OUT/'fresh_uniform64.json',uniforms)
    records=[];completed=0
    def execute(tape,group,index,method,source=None,case=None):
        nonlocal completed
        assert monotonic()-started<900,'S1 resource limit'
        tr=trial(tape,method,source,case)
        path=OUT/'runs'/group/method/f'tape{index}.json.gz';store(path,tr)
        records.append(record(group,index,method,path));completed+=1
        return tr
    for i in (0,39):
        tr=execute(tapes[i],'wrapper',i,'disabled')
        old=load(BASE/'artifacts/g8_load_drift_v1/runs/recent'/f'tape{i}.json')
        assert all(tr[k]==old[k] for k in ('metrics','packet_outcomes','actual_decodes','radio_attempts'))
        assert [(r['tick'],r['action']) for r in tr['actions']]==[(r['tick'],r['action']) for r in old['actions']]
    for i in range(40):
        records.append(record('old',i,'recent',BASE/'artifacts/g8_load_drift_v1/runs/recent'/f'tape{i}.json',True))
    for group,tt,methods in (('old',tapes,('EDF','coin')),('fresh',new,('recent','EDF','coin'))):
        for method in methods:
            for i,tape in enumerate(tt):
                execute(tape,group,i,method)
                if (i+1)%8==0:print(dict(group=group,method=method,done=i+1,complete=completed,seconds=monotonic()-started),flush=True)
    plans={i:read(BASE/'artifacts/g8_causal_planning_v1/runs/causal_joint12'/f'tape{i}.json')['planning_records'] for i in (0,39)}
    for case in read(S0/'cases.json'):
        i=case['index'];pid=case['plan_id'];source=plans[i][pid]
        for method in ('reference','candidate'):
            execute(tapes[i],f'model_plan{pid}',i,method,source,case)
        print(dict(model_index=i,model_plan=pid,complete=completed),flush=True)
    assert completed==142
    sample=next(r for r in load(OUT/'runs/old/EDF/tape0.json.gz')['actions'] if r['intervention'])
    data={k:sample[k] for k in ('tick','observation','context','history','actions','legal')}
    data.update(decision=sample['decision'],baseline_action=sample['baseline_action'],window_slot=0,public_session_end=tapes[0]['horizon_ticks'])
    validate(data)
    try:accepted(data,'__illegal__')
    except AssertionError:illegal_rejected=True
    else:raise AssertionError('illegal action accepted')
    from copy import deepcopy
    bad=deepcopy(data);bad['history'].append(dict(generation=bad['tick']+1))
    try:validate(bad)
    except AssertionError:future_rejected=True
    else:raise AssertionError('future information accepted')
    write(OUT/'records.json',rational(records))
    write(OUT/'execution.json',dict(completed=True,new_complete_runs=completed,remaining_fixed_review_replays=4,
        illegal_action_rejected=illegal_rejected,future_information_rejected=future_rejected,
        new_training_updates=0,seconds=monotonic()-started))
    for name,digest in frozen.items():assert sha(ROOT/name)==digest
    print(read(OUT/'execution.json'),flush=True)


if __name__=='__main__':main()
