from pathlib import Path
from fractions import Fraction as F
from time import monotonic
from collections import Counter
import math
from ..g8_rl_real_interface_v1.common import BASE,ROOT,read,write,sha
from ..g8_rl_frontier_v1 import exact
from ..g8_public_contract_rule_v1.run import rational
from ..g8_relation_table_v1_2.run import restore
from ..g8_planning_value_v1.model import Window
from ..g8_planning_value_v1.review import SavedGraph,audit_graph
from ...model.config import load_model_config

OUT=BASE/'artifacts/g8_rl_certified_diagnostic_v1'
PROTO=BASE/'docs/G8_RL_CERTIFIED_DIAGNOSTIC_V1_PROTOCOL.md'
S0=BASE/'artifacts/g8_rl_frontier_v1'


class Budget:
    def __init__(self):self.started=monotonic();self.labels=['preparatory_Bellman_inspection']*18
    def begin(self,label):
        assert monotonic()-self.started+10<590,'time budget reserve'
        assert len(self.labels)<540,'full-graph propagation limit'
        self.labels.append(label)


def tables(g,column):
    values={};gaps=[]
    for n in g['order']:
        node=g['nodes'][n]
        if node['k']==g['depth']:values[n]=node['cost'][column];continue
        qq=[(a,sum(p*values[z] for p,z in edges)) for a,edges in node['actions']]
        values[n]=min(q for _,q in qq)
        for a,q in qq:
            gap=q-values[n];assert gap>=0
            gaps.append(dict(node=n,depth=node['k'],action=a,expected_minimum=q,gap=gap))
    return values,gaps


def quantize(policy):
    denominator=1<<40;result={}
    for n,aa in policy.items():
        counts=[int(w*denominator) for a,w in aa]
        best=max(range(len(aa)),key=lambda i:aa[i][1]);counts[best]+=denominator-sum(counts)
        assert min(counts)>0
        result[n]=[(a,F(v,denominator)) for (a,w),v in zip(aa,counts)]
    return result


def main():
    assert not OUT.exists()
    budget=Budget();parent=BASE/'artifacts/g8_rl_greedy_attribution_v1_checked/delivery_manifest.json'
    bindings=dict(read(parent)['bindings'])
    for p in (parent,PROTO,*Path(__file__).parent.glob('*.py')):bindings[p.relative_to(ROOT).as_posix()]=sha(p)
    for n,h in bindings.items():assert sha(ROOT/n)==h
    write(OUT/'entry.json',dict(bindings=bindings,indices=[0],plans=[1,2],seeds=[42,43,44],
        model_class='finite tabular logits plus 0.1 reference prior; full-support softmax',
        limits=dict(full_graph_passes=540,sampled_paths=768,seconds=600),
        preparatory_graph_passes=18,preparatory_seconds_reserved=10,
        old_branch_remains_stopped=True,new_real_task_executions=0))
    cases=read(S0/'cases.json');source=read(BASE/'artifacts/g8_causal_planning_v1/runs/causal_joint12/tape0.json')
    model=load_model_config(require_verified_gates=False);answers=[]
    for k in (1,2):
        c=next(c for c in cases if c['index']==0 and c['plan_id']==k)
        plan=source['planning_records'][k];path=ROOT/plan['graph_path'];assert sha(path)==plan['graph_sha256']
        g=exact.load(path);obs,ctx=restore(plan['observation'],plan['context'])
        p=Window(model,obs,ctx,plan['forecasts'],12,plan['public_session_end'])
        assert all(p.ready[j]<=p.ops[j+1].start_tick for j in range(11))
        audited_edges=audit_graph(SavedGraph(path,p))
        first=None if plan['baseline_action']=='idle' else p.ids.index(plan['baseline_action'])
        ref_policy={n:[(first if node['k']==0 else p.edf_action(node['k'],node['state']),F(1))]
            for n,node in enumerate(g['nodes']) if node['k']<g['depth']}
        ref=tuple(map(F,c['reference']))
        budget.begin(f'{k}/reference_backward');assert exact.evaluate(g,ref_policy)==ref
        budget.begin(f'{k}/reference_forward');assert exact.forward(g,ref_policy)==ref
        opt={int(n):[(a,F(w)) for a,w in aa] for n,aa in c['selected_policy'].items()}
        budget.begin(f'{k}/certificate_backward');upper=exact.evaluate(g,opt);assert upper==tuple(map(F,c['selected']))
        budget.begin(f'{k}/certificate_forward');assert exact.forward(g,opt)==upper
        assert all(upper[j]<=ref[j] for j in exact.SIDE)
        weights=tuple(map(F,c['certificate']['weights']))
        budget.begin(f'{k}/weighted_lower_Bellman');weighted,_=exact.bellman(g,weights)
        lower=weighted-sum(weights[j]*ref[j] for j in exact.SIDE)
        assert lower==F(c['certified_lower_time'])
        side=[];witnesses=[]
        for column in exact.SIDE:
            budget.begin(f'{k}/constraint_{column}_Bellman');vv,gaps=tables(g,column)
            assert vv[g['root']]<=ref[column]
            root_bad=[r for r in gaps if r['node']==g['root'] and r['gap']>0]
            proves=vv[g['root']]==ref[column] and bool(root_bad)
            side.append(dict(column=column,reference=ref[column],global_minimum=vv[g['root']],
                all_action_advantages_zero=all(r['gap']==0 for r in gaps),root_positive_gaps=root_bad,
                full_support_impossibility=proves))
            if proves:witnesses.append(dict(column=column,root_minimum=vv[g['root']],reference=ref[column],bad_action=root_bad[0]['action'],gap=root_bad[0]['gap']))
            write(OUT/f'graph{k}_constraint{column}_bellman.json',rational(dict(values=vv,action_gaps=gaps)))
        # A finite-logit representation exists for every deterministic greedy policy.
        # Assign chosen action 1 and others 0: even the 0.1 prior cannot reverse it.
        chosen={n:aa[0][0] for n,aa in opt.items()};assert all(len(aa)==1 for aa in opt.values())
        greedy={}
        for n,node in enumerate(g['nodes']):
            if node['k']==g['depth']:continue
            target=chosen.get(n,g['default_policy'][n][0][0]);ra=ref_policy[n][0][0]
            aa=[(a,F(int(a==target))+F(1,10)*int(a==ra)) for a,ee in node['actions']]
            selected=max(aa,key=lambda z:z[1])[0];assert selected==target
            greedy[n]=[(selected,F(1))]
        budget.begin(f'{k}/greedy_certificate_backward');greedy_value=exact.evaluate(g,greedy);assert greedy_value==upper
        epsilon=F(1,65536);mixed={}
        for n,node in enumerate(g['nodes']):
            if node['k']==g['depth']:continue
            a0=chosen.get(n,g['default_policy'][n][0][0]);count=len(node['actions'])
            mixed[n]=[(a,(1-epsilon)*int(a==a0)+epsilon/count) for a,ee in node['actions']]
            assert sum(w for a,w in mixed[n])==1 and all(w>0 for a,w in mixed[n])
        budget.begin(f'{k}/positive_support_backward');mixed_value=exact.evaluate(g,mixed)
        budget.begin(f'{k}/positive_support_forward');assert exact.forward(g,mixed)==mixed_value
        qmixed=quantize(mixed)
        budget.begin(f'{k}/quantized_support_backward');qvalue=exact.evaluate(g,qmixed)
        budget.begin(f'{k}/quantized_support_forward');assert exact.forward(g,qmixed)==qvalue
        mix_feasible=all(mixed_value[j]<=ref[j] for j in exact.SIDE)
        q_feasible=all(qvalue[j]<=ref[j] for j in exact.SIDE)
        logit_values=[math.log(float(w))-.1*int(a==ref_policy[n][0][0]) for n,aa in qmixed.items() for a,w in aa]
        if witnesses:
            assert not mix_feasible and not q_feasible
            status='certified_no_finite_full_support_feasible_policy'
        elif mix_feasible and q_feasible:status='finite_full_support_feasible_witness'
        else:status='unknown_no_witness'
        near=None
        if witnesses:
            e=F(1,1<<40)
            small={n:[(a,(1-e)*int(a==ref_policy[n][0][0])+e/len(node['actions'])) for a,ee in node['actions']]
                for n,node in enumerate(g['nodes']) if node['k']<g['depth']}
            budget.begin(f'{k}/near_boundary_backward');v=exact.evaluate(g,small)
            budget.begin(f'{k}/near_boundary_forward');assert exact.forward(g,small)==v
            residual=[100*(v[j]-ref[j]) for j in exact.SIDE]
            near=dict(epsilon=e,side_residual_pp=residual,strictly_feasible=all(x<=0 for x in residual),
                within_1e8_pp_tolerance=all(x<=F(1,100000000) for x in residual))
        answer=dict(plan_id=k,scope='zero space' if k==1 else 'positive space',states=len(g['nodes']),
            graph_path=path.relative_to(ROOT).as_posix(),graph_sha256=sha(path),audited_edges=audited_edges,
            reference=ref,certified_selected=upper,certified_lower_time=lower,
            certified_gain_pp=100*(ref[1]-upper[1]),headroom_upper_pp=100*(ref[1]-lower),
            certified_gap_pp=100*(upper[1]-lower),reference_policy=ref_policy,deterministic_certificate=greedy,
            greedy_finite_logit_feasible=True,randomized_finite_logit_status=status,
            impossibility_witnesses=witnesses,side_minima=side,
            full_support_epsilon=epsilon,full_support_policy=mixed,full_support_value=mixed_value,
            full_support_strictly_feasible=mix_feasible,quantized40_policy=qmixed,quantized40_value=qvalue,
            quantized40_strictly_feasible=q_feasible,quantized40_side_residual_pp=[100*(qvalue[j]-ref[j]) for j in exact.SIDE],
            finite_logit_range=[min(logit_values),max(logit_values)],near_boundary=near)
        write(OUT/f'graph{k}_gate.json',rational(answer));answers.append(answer)
        print(dict(graph=k,status=status,gain_pp=float(answer['certified_gain_pp']),witnesses=rational(witnesses)),flush=True)
    admitted=all(a['randomized_finite_logit_status']=='finite_full_support_feasible_witness' for a in answers)
    decision=dict(admitted=admitted,stopped_at='strict_policy_class_admission' if not admitted else 'admitted_for_conditional_learning',
        graph_results=[dict(plan_id=a['plan_id'],status=a['randomized_finite_logit_status']) for a in answers],
        full_graph_propagations=len(budget.labels),propagation_counts=dict(Counter(budget.labels)),
        sampled_paths=0,optimizer_updates=0,new_real_task_executions=0,new_real_task_training=0,
        measured_formal_seconds=monotonic()-budget.started,charged_seconds=monotonic()-budget.started+10,
        budget_respected=len(budget.labels)<=540 and monotonic()-budget.started+10<600,
        full_feedback_vs_sampling_evaluated=False,optimizer_sufficiency='not evaluated',sampling_sufficiency='not evaluated',
        old_branch_remains_stopped=True,old_v2_stop_unchanged=True,physical_scene_unchanged=True,G8_original=False)
    write(OUT/'decision.json',decision)
    for n,h in bindings.items():assert sha(ROOT/n)==h
    for p in OUT.rglob('*'):
        if p.is_file():bindings[p.relative_to(ROOT).as_posix()]=sha(p)
    write(OUT/'gate_manifest.json',dict(bindings=bindings,admitted=admitted,new_real_task_executions=0,optimizer_updates=0))
    print(decision,flush=True)


if __name__=='__main__':main()
