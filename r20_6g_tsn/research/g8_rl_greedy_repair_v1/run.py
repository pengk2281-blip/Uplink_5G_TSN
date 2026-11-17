from pathlib import Path
import threading
import traceback
import os
from .core import *
from .sampled import Learner,execute_path
from .review import review
from .report import deliver
from ..g8_relation_table_v1_2.run import restore
from ..g8_planning_value_v1.model import Window
from ...model.config import load_model_config


def main():
    assert not OUT.exists() and not REPORT.exists();budget=Budget()
    parent=BASE/'artifacts/g8_rl_layered_improvement_review_v1/delivery_manifest.json'
    bindings=dict(read(parent)['bindings'])
    for n,h in bindings.items():assert sha(ROOT/n)==h,n
    for p in (parent,PROTO,*Path(__file__).parent.glob('*.py')):bindings[p.relative_to(ROOT).as_posix()]=sha(p)
    write(OUT/'entry.json',dict(bindings=bindings,plans=[1,2],sampling_seeds=SEEDS,
        full_feedback_repeats=1,full_methods=['time_only','lexicographic'],epsilon='1/2',max_paths_per_sampled_model=128,
        max_model_paths=768,max_learning_backups=9216,max_graph_passes=120,wall_seconds=600,
        old_branch_stopped=True,new_real_task_executions=0,old_real_task_count=578,
        controls_receive_certificate_actions=False,exact_model_deployment_screen=True))
    write(OUT/'clock.json',dict(started_monotonic=budget.started))
    def timeout():
        write(OUT/'watchdog_stop.json',dict(seconds=budget.elapsed(),paths=budget.paths,passes=budget.passes,hard_stop=True))
        os._exit(124)
    timer=threading.Timer(max(.001,600-budget.elapsed()),timeout);timer.daemon=True;timer.start()
    graphs={};bounds={};controls={};full=[];gate=None;learners={};evaluations=[];failure=None;review_result={};stage='input_and_reference'
    try:
        source=read(BASE/'artifacts/g8_causal_planning_v1/runs/causal_joint12/tape0.json');model=load_model_config(require_verified_gates=False)
        for k in (1,2):
            original=read(BASE/'artifacts/g8_rl_certified_diagnostic_v1'/f'graph{k}_gate.json')
            bounds[k]=dict(certified_lower_time=original['certified_lower_time'])
            plan=source['planning_records'][k];obs,ctx=restore(plan['observation'],plan['context'])
            window=Window(model,obs,ctx,plan['forecasts'],12,plan['public_session_end'])
            assert all(window.ready[j]<=window.ops[j+1].start_tick for j in range(11))
            settled=sum(v.N+window.q[j] for j,v in enumerate(obs.flows)) or 1
            path=ROOT/original['graph_path'];assert sha(path)==original['graph_sha256']
            g=Graph(k,path,original['reference'],original['reference_policy'],settled);graphs[k]=g
            ref=g.evaluate(g.exact_policy(g.reference),budget,f'preflight/{k}/reference')
            assert ref['raw_costs']==g.ref and ref['strictly_feasible'] and all(x==0 for x in ref['delta_pp'])
            write(OUT/f'graph{k}_scope.json',dict(graph_path=path.relative_to(ROOT).as_posix(),graph_sha256=sha(path),
                states=len(g.nodes),nonterminal=len(g.actions),state_actions=g.layout_checks,settled=settled,
                original_H_transitions_and_terminal_costs=True,optimizer_certificate_actions=False))
        # An isolated known unsafe policy tests the deployment validator, not the optimizer.
        old=read(BASE/'artifacts/g8_rl_greedy_deployment_v1/evaluations/graph2_full_seed42_final16.json')['results']['greedy']['policy']
        unsafe={int(n):aa[0][0] for n,aa in old.items()}
        negative=assess(graphs[2],unsafe,bounds[2],budget,'negative_old_unsafe_greedy')
        assert not negative['deployment_accepted'] and max(negative['greedy']['delta_pp'][1:])==F('1.77795')
        write(OUT/'preflight.json',dict(passed=True,reference_accepted=True,known_unsafe_policy_rejected=True,
            unsafe_not_given_to_optimizers=True,all_H_layouts_checked=True))
        stage='full_feedback_control'
        seals=[]
        for k,g in graphs.items():
            for method in ('time_only','lexicographic'):
                result=bellman(g,budget,method);controls[k,method]=result
                p=OUT/'full'/f'graph{k}_{method}.json'
                rows=[dict(node=n,actions=[[a,q] for a,q in row.items()]) for n,row in sorted(result['Q'].items())]
                write(p,rational(dict(plan=k,method=method,policy=result['policy'],Q_rows=rows,root_vector=result['root_vector'],
                    policy_hash=digest(result['policy']),certificate_actions_used=False)))
                seals.append(dict(path=p.relative_to(ROOT).as_posix(),sha256=sha(p)))
            assert controls[k,'time_only']['root_vector'][0]==controls[k,'lexicographic']['root_vector'][0]
        write(OUT/'full_policy_seal.json',dict(policies=seals,all_before_assessment=True))
        for (k,method),result in controls.items():
            g=graphs[k];r=assess(g,result['policy'],bounds[k],budget,f'graph{k}_{method}',method=method)
            assert g.vector(r['greedy']['raw_costs'])==result['root_vector'];full.append(r)
            # Check each saved Bellman equation directly from saved child decisions.
            budget.graph(f'independent_full/{k}/{method}/all_Bellman_equations')
            count=0
            for n,row in result['Q'].items():
                for a,edges in g.nodes[n]['actions']:
                    expected=[]
                    for j in range(5):
                        value=F(0)
                        for probability,z in edges:
                            child=g.vector(g.nodes[z]['cost']) if g.nodes[z]['k']==g.depth else result['Q'][z][result['policy'][z]]
                            value+=probability*child[j]
                        expected.append(value)
                    assert row[a]==tuple(expected);count+=1
                key=lambda a:((row[a] if method=='lexicographic' else (row[a][0],)),g.tie(n,a))
                assert result['policy'][n]==min(row,key=key)
            write(OUT/'full'/f'graph{k}_{method}_equation_check.json',dict(passed=True,state_actions=count))
            print(dict(phase='full',plan=k,method=method,feasible=r['deployment_accepted'],near=r['near_bound'],
                gain_pp=float(r['greedy']['time_gain_pp']),passes=budget.passes,seconds=budget.elapsed()),flush=True)
        write(OUT/'full_results.json',rational(full))
        primary=[r for r in full if r['method']=='lexicographic']
        gate=dict(passed=len(primary)==2 and all(r['deployment_accepted'] and r['near_bound'] for r in primary),
            models=[dict(plan=r['plan'],raw_candidate_feasible=r['deployment_accepted'],near=r['near_bound'],
                time_gain_pp=r['greedy']['time_gain_pp']) for r in primary],
            required_original_candidate_not_reference_fallback=True,paths_before_gate=budget.paths,seconds=budget.elapsed())
        write(OUT/'full_control_gate.json',rational(gate));assert budget.paths==0
        print(dict(FULL_CONTROL_GATE=gate['passed'],passes=budget.passes,seconds=budget.elapsed()),flush=True)
        if gate['passed']:
            stage='sampled_mechanism16'
            for k,g in graphs.items():
                for seed in SEEDS:
                    l=Learner(k,seed,g.actions,g.reference);learners[k,seed]=l
                    assert l.policy()==g.reference;l.save('initial')
            for (k,seed),l in learners.items():
                for i in range(16):execute_path(graphs[k],l,budget)
                assert l.episodes==16 and l.backups==192 and sum(sum(row.values()) for row in l.N.values())==192
                l.save('step16')
            for (k,seed),l in learners.items():
                evaluations.append(assess(graphs[k],l.policy(),bounds[k],budget,f'graph{k}_seed{seed}_step16',seed=seed,method='sampled_Q'))
            write(OUT/'sampled_mechanism_gate.json',dict(passed=True,all_models=6,paths=budget.paths,
                performance_not_a_gate=True,evaluation_not_returned_to_learners=True,seconds=budget.elapsed()))
            print(dict(SAMPLED_MECHANISM_GATE=True,paths=budget.paths,passes=budget.passes,seconds=budget.elapsed()),flush=True)
            stage='sampled_paths128'
            for (k,seed),l in learners.items():
                while l.episodes<128:
                    execute_path(graphs[k],l,budget)
                    if l.episodes%32==0:print(dict(phase='sampled',plan=k,seed=seed,episode=l.episodes,
                        total_paths=budget.paths,seconds=budget.elapsed()),flush=True)
            seals=[]
            for (k,seed),l in learners.items():
                p=l.save('step128');seals.append(dict(plan=k,seed=seed,path=p.relative_to(ROOT).as_posix(),sha256=sha(p)))
            write(OUT/'sampled_final_seal.json',dict(models=seals,all_before_final_assessment=True))
            assert budget.paths==768 and budget.backups==9216
            stage='sampled_final_assessment'
            for (k,seed),l in learners.items():
                evaluations.append(assess(graphs[k],l.policy(),bounds[k],budget,f'graph{k}_seed{seed}_step128',seed=seed,method='sampled_Q'))
            write(OUT/'sampled_results.json',rational(evaluations));stage='completed'
        else:stage='full_control_stopped'
        review_result=review(graphs,learners,budget)
    except BaseException as exc:
        failure=dict(stage=stage,error=repr(exc),traceback=traceback.format_exc(),automatic_retry=False,
            passes=budget.passes,paths=budget.paths,backups=budget.backups,seconds=budget.elapsed())
        write(OUT/'failure.json',failure);print(failure,flush=True)
        for l in learners.values():l.save('stopped')
    try:deliver(budget,bindings,full,gate,learners,evaluations,review_result,stage,failure)
    finally:timer.cancel()


if __name__=='__main__':main()
