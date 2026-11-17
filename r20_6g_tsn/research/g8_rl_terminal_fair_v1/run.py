"""Registered one-shot 2700-execution terminal comparison. No automatic retry."""
import json
import os
import threading
import traceback
from collections import Counter
from copy import deepcopy
from time import monotonic,time
import numpy as np
import torch
from .common import (BASE,ROOT,OUT,PARENT,PROTO,REPORT,PARENT_SHA,SEEDS,ARMS,METHODS,
    Budget,read,write,store,load,sha,sha256,plain,verify_parent)
from .runtime import trial
from .learn import Learner,train_bc,load_networks
from .analysis import complete_analysis,make_report
from ..g8_rl_exploratory_learning_v2.common import Networks,parameter_hash
from ..g8_rl_exploratory_learning_v2.audit import audit_trace
from ..g8_rl_unified_acceptance_v1.core import COST_KEYS,cost_delta
from ...model.config import load_model_config

def canonical_gate(tr):
    return dict(metrics=tr['metrics'],packet_outcomes=tr['packet_outcomes'],actual_decodes=tr['actual_decodes'],
        radio_attempts=tr['radio_attempts'],learning=tr['learning'],public_wire=tr['public_wire'],
        public_terminal_dto=tr['public_terminal_dto'],public_terminal_values=tr['public_terminal_values'],
        actor_hash=tr['actor_hash'],actions=[{k:v for k,v in r.items() if k!='online_ns'} for r in tr['actions']])

def confirmation(template,index):
    tape=deepcopy(template);tape['id']=f'terminal-fair-v1/confirmation/{index}';threshold=(1<<64)//10
    tape['private_TB_outcomes']={p['packet_id']:[int.from_bytes(sha256(
        f'terminal-fair-v1|confirmation|{index}|{p["packet_id"]}|{attempt}'.encode()).digest()[:8],'big')>=threshold
        for attempt in (0,1)] for p in tape['packets']}
    return tape

def evaluation_seed(seed,rep,split,index):
    return int.from_bytes(sha256(f'terminal-fair-v1|action-evaluation|{seed}|{rep}|{split}|{index}'.encode()).digest()[:8],'big')

def main():
    assert not OUT.exists();torch.set_num_threads(1)
    preparation=monotonic();bindings=verify_parent()
    source_paths=[PROTO,*sorted(__import__('pathlib').Path(__file__).parent.glob('*.py')),
        BASE/'research/g8_rl_unified_acceptance_v1/core.py',BASE/'research/g8_rl_exploratory_learning_v2/common.py',
        BASE/'research/g8_rl_exploratory_learning_v2/audit.py',BASE/'structured_rl/observer.py',
        BASE/'structured_rl/receiver.py',BASE/'structured_rl/adapter.py',
        BASE/'research/stage8c4h/runtime.py',BASE/'research/stage8c4j/runtime.py',
        BASE/'research/g8_load_drift_v1/runtime.py',BASE/'research/g8_public_contract_rule_v1/leaves.py',
        BASE/'research/g8_within_run_drift_v1/runtime.py']
    sources={p.relative_to(ROOT).as_posix():sha(p) for p in source_paths}
    write(OUT/'source_seal.json',dict(sources=sources,protocol_sha256=sha(PROTO),before_first_execution=True,
        parent_manifest_sha256=PARENT_SHA,confirmation_generated=False))
    write(OUT/'entry.json',dict(parent_manifest_sha256=PARENT_SHA,sources=sources,
        explicit_user_authorization='Execute registered terminal comparison, maximum 2700 new starts and 120 minutes, failures counted.',
        old_real_task_starts=578,new_execution_cap=2700,runtime_cap_seconds=7200,start_cutoff_seconds=7140,
        seeds=SEEDS,methods=METHODS,arms=ARMS,primary='R_VQ',BC_models=3,old_branch_stopped=True,
        prelaunch_verification_seconds=monotonic()-preparation,
        source_preparation_wall_seconds_lower_bound=time()-min(p.stat().st_mtime for p in __import__('pathlib').Path(__file__).parent.glob('*.py'))))
    budget=Budget();write(OUT/'clock.json',dict(started_monotonic=budget.started))
    def watchdog():
        p=OUT/'watchdog_stop.json'
        p.write_text(json.dumps(dict(hard_stop=True,elapsed_seconds=budget.elapsed(),new_started=budget.count,
            old_started=578,automatic_retry=False)),encoding='utf-8')
        os._exit(124)
    timer=threading.Timer(7200,watchdog);timer.daemon=True;timer.start()
    stage='public_ingress_gate';records=[];learners={};seals=[];failure=None;result=None;model_results=[]
    physical_model=load_model_config(require_verified_gates=False)
    def execute(label,tape,kind,nets=None,arm='VQ',greedy=True,eval_seed=None,metadata=None):
        meta=metadata or {};number=budget.begin(label,meta)
        p=OUT/'runs'/f'{number:04d}.json.gz'
        tr,values,evidence=trial(tape,kind,nets,arm,greedy,eval_seed,OUT/'partial'/f'{number:04d}.json.gz')
        tr['execution_metadata']=meta
        # Save the realized trajectory before the independent audit so a failing run is retained.
        store(p,tr)
        judge,checks=audit_trace(tr,tape,physical_model,None if kind=='recent' else arm)
        assert all(values[k]==judge[k] for k in COST_KEYS),'public reward / independent judge mismatch'
        budget.check()
        agreement=Counter()
        if kind=='BC':
            for r in tr['learning']:
                if sum(r['mask'])>1:
                    agreement['multi_H_rows']+=1
                    agreement['greedy_teacher_matches']+=r['greedy_index']==r['teacher_index']
                    agreement['actual_teacher_matches']+=r['chosen']==r['teacher_index']
        row=dict(count=number,label=label,path=p.relative_to(ROOT).as_posix(),sha256=sha(p),metadata=meta,
            values=values,actor_hash=tr['actor_hash'],public_ingress=evidence,checks=checks,
            teacher_agreement=dict(agreement),seconds=tr['seconds'])
        write(OUT/'completed'/f'{number:04d}.json',row);records.append(row)
        return tr,values,row
    try:
        trains=read(BASE/'artifacts/g8_rl_exploratory_learning_v1/private_train_tapes.json')
        assert len(trains)==32 and all(t['horizon_ticks']==64*30720 and len(t['packets'])==78 for t in trains)
        assert all(t['packets']==trains[0]['packets'] for t in trains)
        first=None;gate_rows=[]
        for slot,(index,greedy) in enumerate(((0,True),(0,True),(0,False),(31,False)),1):
            nets=Networks(42);initial=parameter_hash(nets.actor)
            tr,v,r=execute(f'gate/{slot}',trains[index],'RL',nets,'VQ',greedy,
                metadata=dict(kind='gate',slot=slot,index=index,split='train',mode='greedy' if greedy else 'sampled'))
            assert initial==parameter_hash(nets.actor)
            if slot==1:first=plain(canonical_gate(tr))
            if slot==2:assert first==plain(canonical_gate(tr)),'canonical repeated greedy mismatch'
            gate_rows.append(dict(count=r['count'],public_ingress=r['public_ingress'],values=v,actor_hash=initial))
            print(dict(phase=stage,slot=slot,new_starts=budget.count,elapsed_seconds=budget.elapsed()),flush=True)
        write(OUT/'public_ingress_gate.json',dict(passed=True,episodes=gate_rows,canonical_repeat_passed=True,
            optimizer_updates=0,public_source_chain='actual serialized released payloads and independently replayed consumer'))
        assert budget.count==4
        first=None;tr=None
        stage='training_references_and_demonstrations';baseline={};demos=[]
        for i,tape in enumerate(trains):
            _,v,_=execute(f'reference/train/{i}',tape,'recent',metadata=dict(kind='reference',rule='recent',split='train',index=i))
            baseline[i]=v
            tr,_,_=execute(f'demo/train/{i}',tape,'EC4',metadata=dict(kind='demo',rule='EC4',split='train',index=i))
            demos.extend(tr['learning'])
            if (i+1)%8==0:print(dict(phase=stage,cases=i+1,new_starts=budget.count,elapsed_seconds=budget.elapsed()),flush=True)
        assert budget.count==68 and len(demos)==384
        write(OUT/'training_reference_values.json',baseline)
        learners={f'{method}_{arm}_seed{seed}':Learner(method,arm,seed) for seed in SEEDS for method in METHODS for arm in ARMS}
        for seed in SEEDS:
            assert len({l.initial_actor for l in learners.values() if l.seed==seed})==1
            assert len({l.initial_critic for l in learners.values() if l.seed==seed})==1
        def segment(learner,last):
            batch=[]
            for episode in range(learner.episodes+1,last+1):
                if not batch:learner.prepare_batch(budget.count)
                i=(episode-1)%32
                tr,v,r=execute(f'train/{learner.id}/{episode}',trains[i],'RL',learner.nets,learner.arm,False,
                    metadata=dict(kind='training',id=learner.id,method=learner.method,arm=learner.arm,seed=learner.seed,
                        episode=episode,split='train',index=i,mode='sampled',update=len(learner.logs)+1))
                assert r['actor_hash']==learner.commitment['actor_hash']
                batch.append(dict(costs=np.asarray([float(x) for x in cost_delta(v,baseline[i])]),
                    learning=tr['learning'],receipt=r['public_ingress']['public_dto_sha256']))
                learner.episodes=episode
                if len(batch)==8:
                    learner.update(batch,budget);batch=[]
                    write(OUT/'updates'/learner.id/f'{len(learner.logs):02d}.json',learner.logs[-1])
                    print(dict(phase=stage,id=learner.id,episode=episode,accepted=learner.logs[-1]['accepted'],
                        new_starts=budget.count,elapsed_seconds=budget.elapsed()),flush=True)
            assert not batch
        stage='technical16'
        for learner in learners.values():segment(learner,16)
        mechanism=[]
        for learner in learners.values():
            assert learner.episodes==16 and len(learner.logs)==2 and learner.commitment is None
            assert all(np.isfinite(r[k]) for r in learner.logs for k in ('loss','actor_gradient_norm','critic_gradient_norm','critic_mse'))
            seal=learner.save('episode16')
            mechanism.append(dict(id=learner.id,passed=True,accepted_updates=sum(r['accepted'] for r in learner.logs),seal=seal))
        assert budget.count==260
        write(OUT/'technical16_gate.json',dict(passed=True,models=mechanism,new_starts=budget.count,
            no_gain_or_actor_change_requirement=True,confirmation_generated=False))
        stage='training64'
        for learner in learners.values():segment(learner,64)
        for learner in learners.values():seals.append(learner.save('final64'))
        assert budget.count==836
        stage='BC_training'
        for seed in SEEDS:
            seals.append(train_bc(seed,demos,budget))
            print(dict(phase=stage,seed=seed,new_starts=budget.count,elapsed_seconds=budget.elapsed()),flush=True)
        assert len(seals)==15 and budget.optimizer_counts=={'RL_actor':96,'RL_critic':96,'BC_actor':768}
        for name,digest in sources.items():assert sha(ROOT/name)==digest,name
        write(OUT/'weights_seal.json',dict(models=seals,source_hashes=sources,new_starts=budget.count,
            confirmation_generated=False,all_final_weights=True))
        stage='confirmation_generation'
        confirms=[confirmation(trains[0],i) for i in range(32)]
        write(OUT/'private_confirmation_tapes.json',confirms)
        write(OUT/'confirmation_generation.json',dict(after_weights_seal_sha256=sha(OUT/'weights_seal.json'),
            source_seal_sha256=sha(OUT/'source_seal.json'),cases=32,namespace='terminal-fair-v1/confirmation',
            new_starts=budget.count,elapsed_seconds=budget.elapsed()))
        stage='confirmation_rules'
        for i,tape in enumerate(confirms):
            for rule,kind in (('recent','recent'),('EC4','EC4')):
                execute(f'rule/confirmation/{rule}/{i}',tape,kind,
                    metadata=dict(kind='rule_evaluation',rule=rule,split='confirmation',index=i))
            if (i+1)%8==0:print(dict(phase=stage,cases=i+1,new_starts=budget.count,elapsed_seconds=budget.elapsed()),flush=True)
        assert budget.count==900
        stage='fixed_policy_evaluation'
        for seal in seals:
            nets=load_networks(seal)
            for split,tapes,ids in (('train',trains,range(8)),('confirmation',confirms,range(32))):
                for i in ids:
                    for mode,greedy,rep in (('greedy',True,0),('sample1',False,1),('sample2',False,2)):
                        execute(f'eval/{seal["id"]}/{split}/{i}/{mode}',tapes[i],
                            'BC' if seal['method']=='BC' else 'RL',nets,seal['arm'],greedy,
                            None if greedy else evaluation_seed(seal['seed'],rep,split,i),
                            metadata=dict(kind='evaluation',id=seal['id'],method=seal['method'],arm=seal['arm'],
                                seed=seal['seed'],split=split,index=i,mode=mode,replicate=rep))
                    if (i+1)%8==0:print(dict(phase=stage,id=seal['id'],split=split,cases=i+1,
                        new_starts=budget.count,elapsed_seconds=budget.elapsed()),flush=True)
            assert parameter_hash(nets.actor)==seal['actor_hash']
        assert budget.count==2700 and len(records)==2700
        stage='statistics_and_final_checks'
        result,model_results=complete_analysis(records,seals,learners,budget)
        budget.check();stage='completed'
    except BaseException as error:
        failure=dict(stage=stage,error=repr(error),traceback=traceback.format_exc(),new_starts=budget.count,
            completed=len(records),elapsed_seconds=budget.elapsed(),strict_stop=True,automatic_retry=False)
        write(OUT/'failure.json',failure);print(failure,flush=True)
    # Final bookkeeping is not a new run, optimizer step or additional performance test.
    write(OUT/'records.json',records)
    if failure:
        for learner in learners.values():learner.save('stopped')
    decision=dict(completed=stage=='completed' and failure is None,stopped_at=stage,
        new_started=budget.count,new_completed=len(records),new_incomplete=budget.count-len(records),
        historical_started_before=578,historical_started_after=578+budget.count,
        run_seconds=budget.elapsed(),execution_cap=2700,runtime_cap_seconds=7200,
        optimizer_counts=budget.optimizer_counts,budget_respected=budget.count<=2700 and budget.elapsed()<7200,
        scientific_result=result,technical_ingress_passed=(OUT/'public_ingress_gate.json').exists(),
        old_branch_stopped=True,real_v2_stopped=True,H_unchanged=True,G8_original=False,
        no_automatic_retry_or_extension=True,BOUNDARY_executed=False)
    write(OUT/'decision.json',decision)
    make_report(budget,records,stage,failure,result,model_results)
    timer.cancel();experiment_seconds=budget.elapsed()
    for name,digest in sources.items():assert sha(ROOT/name)==digest,name
    old_bindings=verify_parent();old_bindings.update(sources)
    old_bindings[(PARENT/'delivery_manifest.json').relative_to(ROOT).as_posix()]=sha(PARENT/'delivery_manifest.json')
    old_bindings[(PARENT/'final_receipt.json').relative_to(ROOT).as_posix()]=sha(PARENT/'final_receipt.json')
    old_bindings[REPORT.relative_to(ROOT).as_posix()]=sha(REPORT)
    for p in OUT.rglob('*'):
        if p.is_file():old_bindings[p.relative_to(ROOT).as_posix()]=sha(p)
    write(OUT/'delivery_manifest.json',dict(bindings=old_bindings,parent_manifest_sha256=PARENT_SHA,
        historical_inputs_unchanged=True,execution_protocol_sha256=sha(PROTO)))
    for name,digest in old_bindings.items():assert sha(ROOT/name)==digest,name
    write(OUT/'final_receipt.json',dict(passed=True,verified_bindings=len(old_bindings),
        manifest_sha256=sha(OUT/'delivery_manifest.json'),experiment_seconds=experiment_seconds,
        new_started=budget.count,new_completed=len(records),comparison_completed=decision['completed'],
        historical_starts=578+budget.count,old_inputs_unchanged=True))
    print(dict(FINAL=decision,report=REPORT.as_posix()),flush=True)

if __name__=='__main__':main()
