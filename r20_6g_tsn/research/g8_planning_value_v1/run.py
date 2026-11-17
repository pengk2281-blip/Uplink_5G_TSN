from fractions import Fraction as F
from pathlib import Path
from time import monotonic
import sys
from .model import Window
from .solver import Graph,Limit,joint
from ..g8_load_drift_v1.run import OUT as LOAD,PRE as LOAD_PRE,trace
from ..g8_load_drift_v1.runtime import metadata
from ..g8_gap_attribution_audit_v1.run import OUT as PARENT
from ..g8_three_arm_mvp_v1.core import BASE,ROOT,read,write,sha
from ..g8_three_arm_mvp_v1.run import verify,seal
from ..g8_relation_table_v1_2.run import restore
from ..g8_public_contract_rule_v1.run import rational
from ...model.config import load_model_config

PRE=BASE/'artifacts/g8_planning_value_preflight_v1'
OUT=BASE/'artifacts/g8_planning_value_v1'
PROTO=BASE/'docs/G8_PLANNING_VALUE_V1_PROTOCOL.md'


def bindings(parent):
    frozen=dict(read(parent/'delivery_manifest.json')['bindings']);verify(frozen)
    for p in (parent/'delivery_manifest.json',PROTO,*sorted(Path(__file__).parent.glob('*.py'))):
        frozen[p.relative_to(ROOT).as_posix()]=sha(p)
    return frozen


def make(r,depth):
    obs,ctx=restore(r['observation'],r['context'])
    return Window(load_model_config(require_verified_gates=False),obs,ctx,r['future_generation_metadata'],depth,r['public_session_end'])


def common(short,long):
    a8=long.p.ids.index(short.p.ids[short.first]) if short.first is not None else None
    F8=long.evaluate(lambda n,node:a8 if node['k']==0 else long.p.edf_action(node['k'],node['state']))
    project=tuple(long.p.ids.index(pid) for pid in short.p.ids)
    def choose(n,node):
        k=node['k']
        if k>=short.p.depth:return long.p.edf_action(k,node['state'])
        projected=short.p.canonical(k,tuple(node['state'][j] for j in project))
        small=short.index[k,projected];a=short.policy[small]
        return long.p.ids.index(short.p.ids[a]) if a is not None else None
    D8=long.evaluate(choose)
    return dict(F8=F8,F12=long.F,D8=D8,D12=long.D)


def solve(r,folder):
    answer=dict(index=r['index'],root_decision=r['decision'],depths={});graphs={}
    for depth in (8,12):
        start=monotonic()
        try:
            p=make(r,depth);g=Graph(p);graphs[depth]=g
            path=folder/'graphs'/f"tape{r['index']}_d{depth}.json.gz";g.dump(path)
            lp=joint(g,g.F)
            answer['depths'][str(depth)]=dict(status='complete',states=len(g.nodes),state_actions=g.actions_count,
                terminal_cost_vectors=sum(n['k']==depth for n in g.nodes),graph_path=path.relative_to(ROOT).as_posix(),graph_sha256=sha(path),
                end=p.end,packets=len(p.pp),F=g.F,D=g.D,DP_J_gain=g.F[0]+g.F[1]-g.D[0]-g.D[1],
                DP_J_exact_joint=all(g.D[k]<=g.F[k] for k in (0,2,3,4)) and g.D[1]<g.F[1],
                joint=lp,seconds=monotonic()-start)
        except Limit as exc:answer['depths'][str(depth)]=dict(status='unknown_limit',reason=str(exc),seconds=monotonic()-start)
        except Exception as exc:answer['depths'][str(depth)]=dict(status='failed',reason=repr(exc),seconds=monotonic()-start)
    if all(d in graphs for d in (8,12)):
        try:
            vectors=common(graphs[8],graphs[12]);lp=joint(graphs[12],vectors['F8'])
            answer['common12']=dict(status='complete',vectors=vectors,joint_vs_F8=lp,
                D8_joint_vs_F8=all(vectors['D8'][k]<=vectors['F8'][k] for k in (0,2,3,4)) and vectors['D8'][1]<vectors['F8'][1],
                D12_joint_vs_F8=all(vectors['D12'][k]<=vectors['F8'][k] for k in (0,2,3,4)) and vectors['D12'][1]<vectors['F8'][1])
        except Exception as exc:answer['common12']=dict(status='failed',reason=repr(exc))
    else:answer['common12']=dict(status='unknown_incomplete_graph')
    write(folder/'cases'/f"tape{r['index']}.json",rational(answer));return answer


def preflight():
    assert not PRE.exists();frozen=bindings(PARENT)
    for p in (LOAD_PRE/'tapes.json',BASE/'research/g8_public_arrival_lookahead_v1/model.py',
              BASE/'research/g8_continuation_attribution_v1/public_dp.py'):
        frozen[p.relative_to(ROOT).as_posix()]=sha(p)
    write(PRE/'entry.json',dict(bindings=frozen,training=False,G8_original=False))
    start=monotonic()
    try:
        tapes=read(LOAD_PRE/'tapes.json');inputs=[]
        for i,tape in enumerate(tapes):
            tr=trace('history',i)
            j,row=next((j,q) for j,q in enumerate(tr['actions']) if q['tick']>=32*30720 and sum(q['legal'])>=2)
            inputs.append(dict(index=i,decision=j,observation=row['observation'],context=row['context'],
                history=row['history'],future_generation_metadata=metadata(tape['packets']),
                public_session_end=tape['horizon_ticks'],actual_accounting_end=tr['metrics']['accounting_tick']))
        assert len(inputs)==40
        write(PRE/'pure_inputs.json',inputs);write(PRE/'input_freeze.json',dict(sha256=sha(PRE/'pure_inputs.json'),objectives_started=False,selection='first public multi-H at/after32ms, all40'))
        for i in (0,39):
            case=solve(inputs[i],PRE)
            print('preflight',i,{d:v['status'] for d,v in case['depths'].items()},case['common12']['status'],flush=True)
        write(PRE/'decision.json',dict(preflight_completed=True,pure_roots=40,resource_probes=[0,39],seconds=monotonic()-start,
            frozen_limits_unchanged=True,new_rollouts=0,training=False,G8_original=False))
    except BaseException as exc:write(PRE/'failure.json',dict(error=repr(exc)));raise
    finally:seal(PRE,frozen)


def run():
    assert not OUT.exists() and read(PRE/'decision.json')['preflight_completed'];frozen=bindings(PRE)
    write(OUT/'entry.json',dict(bindings=frozen,all40_attempted=True,depths=[8,12],limits_unchanged=True,training=False,G8_original=False))
    start=monotonic();answers=[]
    try:
        inputs=read(PRE/'pure_inputs.json');assert sha(PRE/'pure_inputs.json')==read(PRE/'input_freeze.json')['sha256']
        for r in inputs:
            i=r['index']
            if i in (0,39):
                path=PRE/'cases'/f'tape{i}.json';answer=read(path)
                write(OUT/'cases'/f'tape{i}.json',dict(answer,reused_from=path.relative_to(ROOT).as_posix(),sha256=sha(path)))
            else:answer=solve(r,OUT)
            answers.append(answer)
            print('completed',i+1,'/40', {d:v['status'] for d,v in answer['depths'].items()},flush=True)
        write(OUT/'all_results.json',rational(answers))
        summary={}
        for depth in ('8','12'):
            dd=[r['depths'][depth] for r in answers];complete=[x for x in dd if x['status']=='complete']
            statuses={s:sum(x['status']==s for x in dd) for s in sorted({x['status'] for x in dd})}
            summary[depth]=dict(statuses=statuses,DP_J_strict_improvements=sum(F(x['DP_J_gain'])>0 for x in complete),
                DP_J_exact_joint=sum(x['DP_J_exact_joint'] for x in complete),
                joint_statuses={s:sum(x['joint']['status']==s for x in complete) for s in sorted({x['joint']['status'] for x in complete})})
        write(OUT/'summary.json',summary)
        write(OUT/'decision.json',dict(batch_completed=True,roots_attempted=40,graph_problems_attempted=80,
            all_cases_resolved=all(v['status']=='complete' for r in answers for v in r['depths'].values()),
            seconds=monotonic()-start,new_rollouts=0,training=False,G8_original=False))
        print(read(OUT/'decision.json'),summary,flush=True)
    except BaseException as exc:write(OUT/'failure.json',dict(error=repr(exc)));raise
    finally:seal(OUT,frozen)


if __name__=='__main__':{'preflight':preflight,'run':run}[sys.argv[1]]()
