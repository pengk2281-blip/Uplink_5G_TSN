"""S0 only: exact local-model certificates; no RL training or new simulation."""
from fractions import Fraction as F
from pathlib import Path
from time import monotonic

from . import exact
from ..g8_three_arm_mvp_v1.core import BASE,ROOT,read,write,sha
from ..g8_public_contract_rule_v1.run import rational
from ..g8_relation_table_v1_2.run import restore
from ..g8_planning_value_v1.model import Window
from ..g8_planning_value_v1.review import SavedGraph,audit_graph
from ...model.config import load_model_config

OUT=BASE/'artifacts/g8_rl_frontier_v1'
PROTO=BASE/'docs/G8_RL_FRONTIER_V1_PROTOCOL.md'
REPORT=BASE/'docs/G8_RL_FRONTIER_S0_FINDINGS_20261015.md'
SOURCE=BASE/'artifacts/g8_causal_planning_v1'
PARENT=BASE/'artifacts/g8_causal_planning_delivery_v1/delivery_manifest.json'
EPS_PP=F(1,1000)


def main():
    assert not OUT.exists() and not REPORT.exists()
    assert read(BASE/'artifacts/g8_readonly_closure_v1/decision.json')['stop_condition_triggered']
    started=monotonic();old=dict(read(PARENT)['bindings']);bindings={}
    source_manifest=SOURCE/'delivery_manifest.json'
    assert sha(source_manifest)==old[source_manifest.relative_to(ROOT).as_posix()]
    old.update(read(source_manifest)['bindings'])
    traces={i:SOURCE/'runs/causal_joint12'/f'tape{i}.json' for i in (0,39)}
    plans=[]
    for i,path in traces.items():
        assert sha(path)==old[path.relative_to(ROOT).as_posix()]
        tr=read(path)
        assert len(tr['planning_records'])==3 and not tr['planner_has_future_arrival_capability']
        for plan in tr['planning_records']:
            assert 'graph_path' in plan
            plans.append((i,plan))
    paths=[PARENT,source_manifest,PROTO,*traces.values(),*[ROOT/p['graph_path'] for _,p in plans],
           BASE/'research/g8_planning_value_v1/model.py',BASE/'research/g8_planning_value_v1/review.py',
           BASE/'research/g8_continuation_attribution_v1/public_dp.py',
           BASE/'research/g8_public_arrival_lookahead_v1/model.py',
           BASE/'artifacts/g8_readonly_closure_v1/decision.json',*Path(__file__).parent.glob('*.py')]
    for path in paths:
        name=path.relative_to(ROOT).as_posix();bindings[name]=sha(path)
        if name in old:assert bindings[name]==old[name]
    write(OUT/'entry.json',dict(bindings=bindings,indices=[0,39],plans=[0,1,2],
        scope='public forecast local graphs; not real full-session optimum',gap_tolerance_pp=EPS_PP,
        old_branch_stopped=True,new_training_updates=0,new_complete_trajectories=0))
    answers=[];model=load_model_config(require_verified_gates=False)
    for i,plan in plans:
        assert monotonic()-started<120,'S0 total resource guard'
        obs,ctx=restore(plan['observation'],plan['context'])
        assert all(q['generation']<=ctx.tick for q in plan['history'])
        p=Window(model,obs,ctx,plan['forecasts'],12,plan['public_session_end'])
        assert all(p.ready[k]<=p.ops[k+1].start_tick for k in range(11)), 'unreleased feedback in local state'
        path=ROOT/plan['graph_path'];assert sha(path)==plan['graph_sha256']
        checked=SavedGraph(path,p);edges=audit_graph(checked)
        graph=exact.load(path)
        first=None if plan['baseline_action']=='idle' else p.ids.index(plan['baseline_action'])
        reference_policy={n:[(first if node['k']==0 else p.edf_action(node['k'],node['state']),F(1))]
                          for n,node in enumerate(checked.nodes) if node['k']<12}
        reference=exact.evaluate(graph,reference_policy)
        assert reference==tuple(map(F,plan['reference']))==exact.forward(graph,reference_policy)
        settled=sum(v.N+p.q[j] for j,v in enumerate(obs.flows)) or 1
        units=(F(1),F(1),F(1),F(1,settled),F(1))
        result=exact.solve(graph,reference,units)
        candidate=result['candidate']
        feasible=candidate is not None and all(candidate[k]<=reference[k] for k in exact.SIDE)
        use_candidate=feasible and candidate[1]<=reference[1]
        selected=candidate if use_candidate else reference
        selected_policy=result['candidate_policy'] if use_candidate else reference_policy
        assert exact.forward(graph,selected_policy)==selected==exact.evaluate(graph,selected_policy)
        assert all(selected[k]<=reference[k] for k in exact.SIDE)
        lower=result['certified_time_lower_bound']
        # Check the lower bound by evaluating its own minimizing deterministic policy.
        dv=exact.evaluate(graph,result['dual_policy'])
        assert sum(w*dv[k] for k,w in enumerate(result['weights']))-sum(result['weights'][k]*reference[k] for k in exact.SIDE)==lower
        assert selected[1]>=lower
        _,time_policy=exact.bellman(graph,(F(0),F(1),F(0),F(0),F(0)))
        time_value=exact.evaluate(graph,time_policy)
        _,j_policy=exact.bellman(graph,(F(1),F(1),F(0),F(0),F(0)))
        j_value=exact.evaluate(graph,j_policy)
        assert j_value==checked.D
        # Causal proxy for an algebra check only: released root VQ debt,
        # modulated by success feedback already revealed in this local graph.
        root_debt=sum(F(v.Z)+(F(v.Y)/model.ticks_per_ms if v.Y is not None else 0) for v in obs.flows)
        potential={n:(F(0) if node['k']==12 else
                      -root_debt/(1+sum(bool(s[2]) for s in node['state']))/100)
                   for n,node in enumerate(checked.nodes)}
        shaping=exact.shape_identity(graph,potential)
        answer=dict(index=i,plan_id=plan['plan_id'],tick=ctx.tick,depth=12,terminal_tick=p.end,
            states=len(graph['nodes']),transition_edges_checked=edges,reference=reference,
            selected=selected,selected_policy=selected_policy,candidate_exact_feasible=feasible,
            candidate_used=use_candidate,candidate_constraint_delta=(None if candidate is None else
                {str(k):(candidate[k]-reference[k])*units[k] for k in exact.SIDE}),
            certified_lower_time=lower,feasible_upper_time=selected[1],
            global_gap_pp=100*(selected[1]-lower),near_local_optimum=100*(selected[1]-lower)<=EPS_PP,
            feasible_time_gain_pp=100*(reference[1]-selected[1]),
            maximum_time_gain_pp=100*(reference[1]-lower),
            unconstrained_time_policy=time_value,
            unconstrained_time_policy_feasible=all(time_value[k]<=reference[k] for k in exact.SIDE),
            unconstrained_J_policy=j_value,
            unconstrained_J_policy_feasible=all(j_value[k]<=reference[k] for k in exact.SIDE),
            certificate=result,shaping_identity=shaping,
            shaping_scope='causal VQ-derived proxy algebra only; no trained VQ shaping effect',
            information_scope='same public forecast graph; predicted arrivals treated as fixed, not real future metadata')
        answers.append(answer)
        print(dict(index=i,plan=plan['plan_id'],states=len(graph['nodes']),
                   gap_pp=float(answer['global_gap_pp']),near=answer['near_local_optimum'],
                   gain_pp=float(answer['feasible_time_gain_pp'])),flush=True)
    write(OUT/'cases.json',rational(answers))
    for name,digest in bindings.items():assert sha(ROOT/name)==digest
    decision=dict(S0_completed=True,local_graphs_checked=6,indices=[0,39],
        graph_edges_checked=sum(a['transition_edges_checked'] for a in answers),
        close_optimum_certificates=sum(a['near_local_optimum'] for a in answers),
        exact_feasible_numeric_candidates=sum(a['candidate_exact_feasible'] for a in answers),
        exact_positive_local_witnesses=sum(a['feasible_time_gain_pp']>0 for a in answers),
        shaping_identities_passed=6,selected_inputs_unchanged=True,
        new_training_updates=0,new_complete_trajectories=0,old_branch_remains_stopped=True,
        real_task_RL_near_optimum=False,RL_independent_advantage_established=False,
        full_training_admitted=False,full_training_budget_pending=True,G8_original=False,
        seconds=monotonic()-started)
    write(OUT/'decision.json',decision)
    print(decision,flush=True)


if __name__=='__main__':
    main()
