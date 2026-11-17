from pathlib import Path
from time import monotonic
import threading
import os
import traceback
import torch
from .common import *
from .learn import Learner
from .evaluate import assess,coverage
from .finish import finish
from ..g8_relation_table_v1_2.run import restore
from ..g8_planning_value_v1.model import Window
from ...model.config import load_model_config


def main():
    assert not OUT.exists();torch.set_num_threads(1);budget=Budget()
    parent=BASE/'artifacts/g8_rl_parameter_mechanism_review_v1/delivery_manifest.json'
    bindings=dict(read(parent)['bindings'])
    for n,h in bindings.items():assert sha(ROOT/n)==h
    for p in (parent,PROTO,*Path(__file__).parent.glob('*.py')):bindings[p.relative_to(ROOT).as_posix()]=sha(p)
    write(OUT/'entry.json',dict(bindings=bindings,plans=[1,2],seeds=SEEDS,modes=MODES,
        max_updates_per_model=16,max_sampled_paths=768,max_graph_passes=540,wall_seconds=600,
        exploration_requirement='graph H legality and causal random draws; business infeasibility permitted',
        primary_deployment='final greedy; exact four-side feasibility',
        randomized_policy='reported separately; not a learning admission prerequisite',
        learning_rate=.03,prior=.1,backtracking=[1.,.5],critic=False,
        real_task_executions=0,old_branch_remains_stopped=True,old_v2_stop_unchanged=True))
    write(OUT/'clock.json',dict(started_monotonic=budget.started))
    def timeout():
        (OUT/'watchdog_stop.json').write_text(__import__('json').dumps(dict(hard_stop=True,seconds=budget.elapsed(),paths=budget.paths,passes=budget.passes)),encoding='utf-8')
        os._exit(124)
    watchdog=threading.Timer(max(.001,600-budget.elapsed()),timeout);watchdog.daemon=True;watchdog.start()
    graphs={};gates={};learners={};evaluations=[];failure=None;stage='admission_and_gradient_checks'
    try:
        model=load_model_config(require_verified_gates=False)
        source=read(BASE/'artifacts/g8_causal_planning_v1/runs/causal_joint12/tape0.json')
        checks=[];cover=[]
        for k in (1,2):
            gate=read(BASE/'artifacts/g8_rl_certified_diagnostic_v1'/f'graph{k}_gate.json');gates[k]=gate
            plan=source['planning_records'][k];obs,ctx=restore(plan['observation'],plan['context'])
            window=Window(model,obs,ctx,plan['forecasts'],12,plan['public_session_end'])
            assert all(window.ready[j]<=window.ops[j+1].start_tick for j in range(11))
            settled=sum(v.N+window.q[j] for j,v in enumerate(obs.flows)) or 1
            path=ROOT/gate['graph_path'];assert sha(path)==gate['graph_sha256']
            g=ModelGraph(k,path,gate['reference'],gate['reference_policy'],settled);graphs[k]=g
            zero=torch.zeros(g.mask.shape,dtype=torch.float64)
            _,d=g.canonical_value(g.greedy(zero),budget,f'admission/{k}/initial_greedy')
            assert all(v==0 for v in d)
            cert={int(n):[(a,F(w)) for a,w in aa] for n,aa in gate['deterministic_certificate'].items()}
            raw,d=g.canonical_value(cert,budget,f'admission/{k}/feasible_certificate')
            assert all(v<=0 for v in d[1:]) and raw==tuple(map(F,gate['certified_selected']))
            checks.append(preflight(g,budget));cover.append(coverage(g,gate,budget))
        write(OUT/'admission.json',dict(passed=True,graphs=[dict(plan=k,greedy_reference_representable=True,
            greedy_certificate_representable=True,randomized_business_feasibility_not_required=True) for k in graphs],
            gradient_checks=checks,new_real_task_executions=0))
        for k,g in graphs.items():
            for seed in SEEDS:
                for mode in MODES:learners[k,mode,seed]=Learner(g,mode,seed)
        for k in graphs:
            assert len({l.initial_hash for key,l in learners.items() if key[0]==k})==1
        for key,l in learners.items():
            l.save('initial');evaluations.append(assess(l,gates[key[0]],'initial',budget))
        stage='mechanism2'
        for key,l in learners.items():
            for update in range(2):l.update(budget)
            l.save('step2')
            print(dict(phase='mechanism2',plan=key[0],mode=key[1],seed=key[2],
                accepted=sum(r['accepted'] for r in l.logs),paths=budget.paths,passes=budget.passes,seconds=budget.elapsed()),flush=True)
        mechanism=[]
        for key,l in learners.items():
            assert len(l.logs)==2 and torch.isfinite(l.theta).all()
            assert all(r['changed']==r['accepted'] or r['parameter_delta_l2']==0 for r in l.logs)
            for a,b in zip(l.logs,l.logs[1:]):assert a['after_hash']==b['before_hash']
            mechanism.append(dict(plan=key[0],mode=key[1],seed=key[2],passed=True,
                accepted=sum(r['accepted'] for r in l.logs),parameter_changed=thash(l.theta)!=l.initial_hash))
            evaluations.append(assess(l,gates[key[0]],'step2',budget))
        write(OUT/'mechanism_gate.json',dict(passed=True,models=mechanism,paths=budget.paths,passes=budget.passes,
            performance_not_a_mechanism_criterion=True,seconds=budget.elapsed()))
        print(dict(MECHANISM_GATE=True,seconds=budget.elapsed(),paths=budget.paths,passes=budget.passes),flush=True)
        stage='training16'
        for key,l in learners.items():
            while len(l.logs)<16:
                l.update(budget)
                if len(l.logs)%4==0:print(dict(phase='training',plan=key[0],mode=key[1],seed=key[2],update=len(l.logs),
                    accepted=sum(r['accepted'] for r in l.logs),paths=budget.paths,passes=budget.passes,seconds=budget.elapsed()),flush=True)
        seals=[]
        for key,l in learners.items():
            p=l.save('final16');seals.append(dict(plan=key[0],mode=key[1],seed=key[2],path=p.relative_to(ROOT).as_posix(),sha256=sha(p)))
        write(OUT/'weights_seal.json',dict(models=seals,all_final_weights_sealed=True,paths=budget.paths,updates=budget.updates))
        assert budget.paths==768 and budget.updates==192
        stage='final_evaluation'
        for key,l in learners.items():evaluations.append(assess(l,gates[key[0]],'final16',budget))
        stage='completed'
    except BaseException as exc:
        failure=dict(stage=stage,error=repr(exc),traceback=traceback.format_exc(),passes=budget.passes,
            paths=budget.paths,updates=budget.updates,seconds=budget.elapsed(),automatic_retry=False)
        write(OUT/'failure.json',failure);print(failure,flush=True)
        for l in learners.values():l.save('stopped')
    try:finish(budget,bindings,graphs,gates,learners,evaluations,stage,failure)
    finally:watchdog.cancel()


if __name__=='__main__':main()
