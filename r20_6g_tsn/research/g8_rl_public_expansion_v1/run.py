from dataclasses import asdict
from pathlib import Path
from time import monotonic
from copy import deepcopy
from .common import *
from .model import PublicExpansion,RemainingWindow
from .runtime import trial
from ..g8_legal_choice_review_v1.run import from_packets
from ..g8_rl_real_interface_v1.runtime import validate,accepted
from ..g8_relation_table_v1_2.run import restore
from ..g8_planning_value_v1.model import Window
from ...model.config import load_model_config
from ..stage8c4g.exact import calendar_after


def main():
    assert not OUT.exists()
    stopped=BASE/'artifacts/g8_readonly_closure_v1/decision.json'
    assert read(stopped)['stop_condition_triggered']
    parent=SOURCE/'delivery_manifest.json';old=read(parent)['bindings']
    for name,digest in old.items():assert sha(ROOT/name)==digest
    bindings=dict(old)
    for p in (parent,PROTO,stopped,*Path(__file__).parent.glob('*.py')):
        bindings[p.relative_to(ROOT).as_posix()]=sha(p)
    write(OUT/'entry.json',dict(bindings=bindings,old_branch_remains_stopped=True,new_training_updates=0,
        planned_full_executions=68,gate_revision='logical scope audit plus actual repair, not probe success required'))
    model=load_model_config(require_verified_gates=False);tapes=read(BASE/'artifacts/g8_load_drift_preflight_v1/tapes.json')
    fresh=read(SOURCE/'fresh_tapes.json');started=monotonic();snapshots=[]
    for r in read(SOURCE/'records.json'):
        if r['group'] not in ('old','fresh'):continue
        tr=load(ROOT/r['path']);start=next(j for j,q in enumerate(tr['actions']) if q['tick']>=32*model.ticks_per_ms and sum(q['legal'])>=2)
        last=tr['actions'][start+11]['tick'];expander=PublicExpansion(model);original=None
        for j in range(start,start+12):
            row=tr['actions'][j];data=request(row,j,start,tapes[0]['horizon_ticks'])
            obs,ctx,view,ff,event=expander.update(data,last)
            if original is None:
                p=Window(model,obs,ctx,ff,12,tapes[0]['horizon_ticks'])
                original={(q.flow_id,q.generation) for q in p.pp}
            old_missing=[q.packet_id for q in ctx.candidates if (q.flow_id,q.generation_tick) not in original]
            snapshots.append(dict(group=r['group'],index=r['index'],method=r['method'],decision=j,
                frozen_model_missing_candidates=old_missing,event=event))
        if len(snapshots)%384==0:print(dict(snapshot_roots=len(snapshots)),flush=True)
    assert len(snapshots)==2016
    write(OUT/'public_snapshot_replay.json',snapshots)
    # Deliberately invalid requests are isolated from real executions.
    tr=load(ROOT/next(r['path'] for r in read(SOURCE/'records.json') if r['group']=='old' and r['method']=='EDF' and r['index']==0))
    start=tr['intervention_start'];data=request(tr['actions'][start],start,start,tapes[0]['horizon_ticks']);negative={}
    bad=deepcopy(data);bad['history'].append(dict(generation=bad['tick']+1))
    try:PublicExpansion(model).update(bad,tr['actions'][start+11]['tick'])
    except AssertionError:negative['future_history']=True
    else:raise AssertionError('future accepted')
    bad=deepcopy(data);bad['private_outcomes']={}
    try:validate(bad)
    except AssertionError:negative['unknown_private_field']=True
    else:raise AssertionError('private field accepted')
    bad=deepcopy(data);bad['legal']=[not x for x in bad['legal']]
    try:PublicExpansion(model).update(bad,tr['actions'][start+11]['tick'])
    except AssertionError:negative['stale_H']=True
    else:raise AssertionError('stale H accepted')
    try:accepted(data,'__illegal__')
    except AssertionError:negative['illegal_action']=True
    else:raise AssertionError('illegal action accepted')
    write(OUT/'negative_tests.json',negative)
    rows=[];count=0
    def execute(tape,group,index,disabled=False,start=None):
        nonlocal count
        assert monotonic()-started<900,'S1b total resource limit'
        path=OUT/'runs'/group/f'tape{index}.json.gz'
        trace=trial(tape,OUT/'graphs'/group/f'tape{index}',disabled,start)
        store(path,trace);count+=1;values=from_packets(trace['packet_outcomes'],trace['metrics'])
        rows.append(dict(group=group,index=index,path=path.relative_to(ROOT).as_posix(),sha256=sha(path),
            values={k:values[k] for k in KEYS},seconds=trace['seconds']))
        return trace
    for i in (0,39):
        trace=execute(tapes[i],'disabled',i,True)
        oldtrace=load(BASE/'artifacts/g8_load_drift_v1/runs/recent'/f'tape{i}.json')
        assert all(trace[k]==oldtrace[k] for k in ('metrics','packet_outcomes','actual_decodes','radio_attempts'))
        assert [r['action'] for r in trace['actions']]==[r['action'] for r in oldtrace['actions']]
    for group,tt in (('old',tapes),('fresh',fresh)):
        for i,tape in enumerate(tt):
            execute(tape,group,i)
            if (i+1)%4==0:print(dict(group=group,completed=i+1,new_complete=count,seconds=monotonic()-started),flush=True)
    for i in (0,39):
        plans=read(BASE/'artifacts/g8_causal_planning_v1/runs/causal_joint12'/f'tape{i}.json')['planning_records']
        for plan in plans:
            execute(tapes[i],f'root{plan["plan_id"]}',i,start=plan['decision'])
            print(dict(root_index=i,root_plan=plan['plan_id'],new_complete=count),flush=True)
    assert count==64
    write(OUT/'records.json',rational(rows))
    for name,digest in bindings.items():assert sha(ROOT/name)==digest
    write(OUT/'execution.json',dict(passed=True,snapshot_roots=2016,new_complete_executions=64,
        fixed_review_replays_remaining=4,new_training_updates=0,seconds=monotonic()-started))
    print(read(OUT/'execution.json'),flush=True)


if __name__=='__main__':main()
