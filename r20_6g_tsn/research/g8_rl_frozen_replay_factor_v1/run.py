import os
import threading
import traceback
from pathlib import Path
from .common import *
from .learn import Case
from .audit import audit_case
from .report import summarize,deliver


def baseline(d):
    saved=read(SOURCE/'tables'/f'graph{d.plan}_seed{d.seed}_step128.json')
    old=read(SOURCE/'evaluations'/f'graph{d.plan}_seed{d.seed}_step128.json')
    attr=read(PARENT/f'graph{d.plan}_seed{d.seed}_attribution.json')
    assert saved['episodes']==128 and digest(saved['rows'])==saved['Q_hash']
    assert digest({int(n):a for n,a in old['policy'].items()})==old['policy_hash']
    roots=next(x for x in saved['rows'] if x['node']==d.root)['actions']
    provenance={x['action']:x for x in attr['root_actions']}
    assert attr['final_hash_matched'] and attr['all_lineage_identities_exact']
    e=old['greedy'];evaluation=dict(raw_costs=tuple(map(F,e['raw_costs'])),delta_pp=tuple(map(F,e['delta_pp'])),
        strictly_feasible=e['strictly_feasible'],time_gain_pp=F(e['time_gain_pp']),
        certified_gap_pp=None if old['certified_feasible_gap_pp'] is None else F(old['certified_feasible_gap_pp']),
        raw_time_minus_lower_pp=F(old['raw_time_minus_lower_pp']),headroom_pp=F(old['headroom_pp']),success=old['near_bound'],
        model_accepts_four_side_constraints=old['deployment_accepted'],
        model_fallback_cost_delta_pp=tuple(map(F,old['deployed_cost_delta_pp'])),exact_costs_reused=True)
    return dict(label=f'g{d.plan}_s{d.seed}_I0_M_all',plan=d.plan,seed=d.seed,init=0,method='M_all',censor=False,
        reused=True,primary=False,source_table_sha256=sha(SOURCE/'tables'/f'graph{d.plan}_seed{d.seed}_step128.json'),
        root_action=old['policy'][str(d.root)],root_decisive_component=attr['root_decisive_estimated_component'],
        policy_hash=old['policy_hash'],stats=attr['bootstrap_counts'],evaluation=evaluation,
        roots=[dict(action=a,Q=tuple(map(F,q)),visits=n,initial_mass=F(provenance[a]['initial_mass']),
            event_weight=F(provenance[a]['rare_terminal_weight']),gap_below_common=d.common-F(q[0])) for a,q,n in roots])


def main():
    assert not OUT.exists() and not REPORT.exists();budget=Budget()
    parent=PARENT/'delivery_manifest.json';bindings=dict(read(parent)['bindings'])
    for n,h in bindings.items():assert sha(ROOT/n)==h,n
    for p in (parent,PROTO,*Path(__file__).parent.glob('*.py')):bindings[p.relative_to(ROOT).as_posix()]=sha(p)
    registration=read(PARENT/'next_protocol_registration.json')
    assert registration['new_replays_max']==38 and registration['graph_passes_max']==96 and registration['wall_seconds_max']==600
    assert read(PARENT/'audit_receipt.json')['passed']
    write(OUT/'entry.json',dict(bindings=bindings,authorized_execution_date='2026-10-16',limits=registration,
        baseline_reuse=6,new_replays=38,new_paths=0,new_real_task_executions=0,primary='I1_M_seen',
        no_new_graph_solve=True,no_best_variant_substitution=True))
    write(OUT/'clock.json',dict(started_monotonic=budget.started))
    def stop():
        write(OUT/'watchdog_stop.json',dict(hard_stop=True,seconds=budget.elapsed(),replays=budget.replays,
            backups=budget.backups,audit_backups=budget.audit_backups,passes=budget.passes));os._exit(124)
    timer=threading.Timer(max(.001,600-budget.elapsed()),stop);timer.daemon=True;timer.start()
    records=[];cases=[];audits=[];failure=None;stage='input_and_preflight';graphs={};bounds={};data={};full={}
    try:
        for k in (1,2):
            scope=read(SOURCE/f'graph{k}_scope.json')
            gate=read(BASE/'artifacts/g8_rl_certified_diagnostic_v1'/f'graph{k}_gate.json')
            assert sha(ROOT/scope['graph_path'])==scope['graph_sha256']==gate['graph_sha256']
            g=Graph(k,ROOT/scope['graph_path'],gate['reference'],gate['reference_policy'],scope['settled'])
            graphs[k]=g;bounds[k]=gate['certified_lower_time']
            full[k]=read(SOURCE/'full'/f'graph{k}_lexicographic.json')
            ref=evaluate(g,g.reference,bounds[k],budget,f'preflight/reference{k}')
            assert ref['strictly_feasible'] and all(v==0 for v in ref['delta_pp'])
            policy={int(n):a for n,a in full[k]['policy'].items()}
            correct=evaluate(g,policy,bounds[k],budget,f'preflight/full_control{k}');assert correct['success']
            for seed in SEEDS:
                d=Data(k,seed,g.reference);data[k,seed]=d
                assert d.layout==g.actions
                for p in d.paths:assert tuple(map(F,p['terminal_vector']))==g.vector(g.nodes[p['terminal_node']]['cost'])
                records.append(baseline(d))
        negative=read(SOURCE/'evaluations'/'negative_old_unsafe_greedy.json')
        policy={int(n):a for n,a in negative['policy'].items()}
        unsafe=evaluate(graphs[2],policy,bounds[2],budget,'preflight/known_unsafe')
        assert not unsafe['strictly_feasible'] and max(unsafe['delta_pp'][1:])==F('1.77795')
        assert budget.passes==10 and budget.replays==0
        write(OUT/'preflight.json',dict(passed=True,paths_hash_verified_and_reused=768,baseline_cells=6,
            reference_and_full_and_unsafe_checks=True,graph_passes=budget.passes,seconds=budget.elapsed()))
        order=[]
        for init,method in ((0,'MC'),(0,'A_log'),(1,'A_log')):
            for key in data:order.append((*key,init,method,False))
        for init,method in ((0,'M_seen'),(1,'M_all'),(1,'M_seen')):
            for key in data:order.append((*key,init,method,False))
        order.extend([(2,43,0,'M_all',True),(2,43,0,'A_log',True)])
        assert len(order)==38 and len(set(order))==38
        write(OUT/'case_order.json',dict(order=order,first_controls=18,primary=(1,'M_seen')))
        stage='replay_controls'
        seals=[]
        for index,(k,seed,init,method,censor) in enumerate(order,1):
            case=Case(data[k,seed],init,method,censor).run(budget);cases.append(case)
            p=case.save();t=OUT/'traces'/f'{case.label}.json'
            seals.append(dict(label=case.label,table=p.relative_to(ROOT).as_posix(),table_sha256=sha(p),
                trace=t.relative_to(ROOT).as_posix(),trace_sha256=sha(t)))
            if index==18:
                assert all(c.stats['unvisited_targets']==0 for c in cases if c.method=='A_log')
                write(OUT/'mechanism_gate.json',dict(passed=True,control_cases=18,backups=budget.backups,
                    cost_identities_exact=True,prefix_support_checked=True,performance_not_a_gate=True,seconds=budget.elapsed()))
                stage='replay_matrix_and_label_controls'
            if index%6==0 or index==38:print(dict(phase='replay',completed=index,backups=budget.backups,seconds=budget.elapsed()),flush=True)
        assert budget.backups==58368 and budget.replays==38
        write(OUT/'all_tables_sealed.json',dict(cases=seals,all_before_evaluation=True))
        stage='unified_exact_evaluation'
        for case in cases:
            table=read(OUT/'tables'/f'{case.label}.json');policy={int(n):a for n,a in table['policy'].items()}
            assert digest(policy)==table['policy_hash']==digest(case.policy())
            r=summarize(case,full[case.data.plan])
            r['evaluation']=evaluate(graphs[case.data.plan],policy,bounds[case.data.plan],budget,f'eval/{case.label}')
            write(OUT/'evaluations'/f'{case.label}.json',rational(r['evaluation']));records.append(r)
            if r['primary']:print(dict(phase='primary',plan=r['plan'],seed=r['seed'],success=r['evaluation']['success'],
                feasible=r['evaluation']['strictly_feasible'],gain_pp=float(r['evaluation']['time_gain_pp']),seconds=budget.elapsed()),flush=True)
        assert budget.passes==86 and len(records)==44
        stage='independent_reconstruction'
        for index,case in enumerate(cases,1):
            audits.append(audit_case(case,budget))
            if index%6==0 or index==38:print(dict(phase='audit',completed=index,backups=budget.audit_backups,seconds=budget.elapsed()),flush=True)
        assert budget.audit_backups==58368
        for s in seals:
            assert sha(ROOT/s['table'])==s['table_sha256'] and sha(ROOT/s['trace'])==s['trace_sha256']
        stage='completed'
    except BaseException as exc:
        failure=dict(stage=stage,error=repr(exc),traceback=traceback.format_exc(),automatic_retry=False,
            replays=budget.replays,backups=budget.backups,audit_backups=budget.audit_backups,passes=budget.passes,seconds=budget.elapsed())
        write(OUT/'failure.json',failure);print(failure,flush=True)
    try:deliver(budget,bindings,records,audits,stage,failure)
    finally:timer.cancel()


if __name__=='__main__':main()
