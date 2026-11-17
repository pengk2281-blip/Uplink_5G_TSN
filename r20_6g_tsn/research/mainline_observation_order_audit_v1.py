"""Necessary shared-input score inequalities before any radius counterfactual."""
from collections import defaultdict,deque
from pathlib import Path
from time import monotonic
from fractions import Fraction as F
import hashlib
import numpy as np
import torch
from .mainline_safe_witness_trial_v1.common import ROOT,BASE,RUN,read,sha,verify,write_at,seal,deadline
from .mainline_behavior_repair_trial_v1.common import BOUND
from .mainline_behavior_repair_trial_v1.math_core import action_inputs
from .mainline_behavior_contract_review_20261008.common import load_metadata

OUT=BASE/'artifacts/mainline_observation_order_audit_v1'
PARENT=BASE/'artifacts/mainline_pair_curvature_review_v1'
SCAN=BASE/'artifacts/mainline_joint_conflict_diagnostic_v1'
PROTO=BASE/'docs/MAINLINE_OBSERVATION_ORDER_AUDIT_V1_PROTOCOL.md'
CELLS=['B4_seed7_cp3','B5_seed42_cp3','B5_seed7_cp3']


def tie(m,j):return m['deadlines'].get(m['actions'][j],10**30),m['actions'][j]


class Graph:
    def __init__(self,edges):
        self.edges=edges;self.out=defaultdict(list);self.cache={}
        for (a,b),proof in edges.items():self.out[a].append((b,proof['strict']))

    def reach(self,start):
        if start in self.cache:return self.cache[start]
        parents={(start,False):None};queue=deque([(start,False)])
        while queue:
            node,strict=queue.popleft()
            for nxt,s in self.out[node]:
                key=(nxt,strict or s)
                if key not in parents:parents[key]=(node,strict);queue.append(key)
        self.cache[start]=parents;return parents

    def path(self,start,end):
        parents=self.reach(start)
        key=(end,True) if (end,True) in parents else (end,False) if (end,False) in parents else None
        if key is None:return None
        strict=key[1];path=[]
        while parents[key] is not None:
            previous=parents[key];path.append((previous[0],key[0]));key=previous
        return dict(strict=strict,edges=list(reversed(path)))


def controls():
    # Legal observation sets {a,b}, {b,c}, {c,a} differ, but their shared
    # single-action inputs induce a global score cycle after correcting c>a.
    graph=Graph({('a','b'):dict(strict=False),('b','c'):dict(strict=True)})
    p=graph.path('a','c');assert p and p['strict'] and len(p['edges'])==2
    weak=Graph({('a','b'):dict(strict=False)}).path('a','b');assert weak and not weak['strict']
    assert Graph({}).path('a','b') is None
    assert Graph({}).path('a','a')==dict(strict=False,edges=[])
    return dict(passed=True,checks=4,whole_observation_alias_scan_can_miss_pairwise_order_cycles=True,
        weak_path_does_not_always_exclude_tie_correction=True,identity_strict_goal_impossible=True)


def main():
    if OUT.exists():raise FileExistsError('one observation order audit')
    begin=monotonic();end=begin+300;m=read(PARENT/'delivery_manifest.json');verify(m['bindings'],m['external'])
    files=[Path(__file__),PROTO,PARENT/'delivery_manifest.json']
    entry=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=m['external'],
        new_solver_calls=0,new_model_forward_calls=0,new_derivative_evaluations=0,new_parameter_positions=0,
        scope='necessary shared ideal score order only',actual_binary64_global_infeasibility_certified=False)
    write_at(OUT,'entry.json',entry);summaries=[]
    try:
        write_at(OUT,'controls.json',controls());torch.set_num_threads(1);meta,_=load_metadata();candidates=read(SCAN/'all_optimal_candidates.json')
        for cell in CELLS:
            deadline(end)
            with np.load(BOUND/'bundles'/f'{cell}.npz',allow_pickle=False) as z:
                inputs=action_inputs(torch.from_numpy(z['dx']),torch.from_numpy(z['dp'])).numpy();old=z['logits_before']
            ids={};score_bits=defaultdict(set);before_actions=[];edges={};source_states=0
            for i,mm in enumerate(meta):
                legal=[j for j,ok in enumerate(mm['mask']) if ok]
                for j in legal:
                    ids[i,j]=hashlib.sha256(inputs[i,j].tobytes()).hexdigest();score_bits[ids[i,j]].add(float(old[i,j]).hex())
                before=min(legal,key=lambda j:(-float(old[i,j]),*tie(mm,j)));before_actions.append(before)
                g=[F(v) for v in mm['guidance']];safe=[j for j in legal if g[j]>=g[before]];classes={ids[i,j] for j in safe}
                if len(classes)!=1:continue
                s=next(iter(classes));first=min(tie(mm,j) for j in safe)
                for j in legal:
                    if g[j]>=g[before]:continue
                    strict=tie(mm,j)<first;key=(s,ids[i,j]);proof=dict(state=i,safe_actions=safe,bad_action=j,strict=strict)
                    if key not in edges or strict and not edges[key]['strict']:edges[key]=proof
                    source_states+=1
            graph=Graph(edges);blocked_states=defaultdict(list);records=[];target=read(RUN/'representation'/f'{cell}.json')['joint_correction']['target'];fixed=None
            for candidate in candidates[cell]:
                deadline(end);i=candidate['global_index'];q=candidate['q'];mm=meta[i];qnode=ids[i,q]
                earliest=min(tie(mm,j) for j in candidate['good'] if ids[i,j]==qnode)
                witnessed=[];blocked=False
                for j in candidate['bad']:
                    p=graph.path(ids[i,j],qnode)
                    if p is None:continue
                    # Every archived edge is independently justified by an original state.
                    for a,b in p['edges']:
                        proof=edges[a,b];state=proof['state'];data=meta[state];before=before_actions[state]
                        legal=[jj for jj,ok in enumerate(data['mask']) if ok];g=[F(v) for v in data['guidance']]
                        safe=[jj for jj in legal if g[jj]>=g[before]]
                        assert {ids[state,jj] for jj in safe}=={a} and ids[state,proof['bad_action']]==b
                        assert g[proof['bad_action']]<g[before]
                        assert proof['strict']==(tie(data,proof['bad_action'])<min(tie(data,jj) for jj in safe))
                    greedy_block=p['strict'] or tie(mm,j)<earliest;blocked|=greedy_block
                    witnessed.append(dict(bad_action=j,strict_target_blocked=True,greedy_class_blocked=bool(greedy_block),path=p))
                row=dict(global_index=i,q=q,strict_goal_blocked=bool(witnessed),greedy_class_blocked=bool(blocked),witnesses=witnessed)
                blocked_states[i].append(blocked);records.append(row)
                if (i,q)==(target['global_index'],target['q']):fixed=row
            assert fixed is not None
            write_at(OUT,'edges/'+cell+'.json',[dict(from_input=a,to_input=b,**proof) for (a,b),proof in edges.items()])
            write_at(OUT,'candidates/'+cell+'.json',records)
            summary=dict(cell=cell,original_states=7680,distinct_input_classes=len(score_bits),necessary_edges=len(edges),
                ideal_strict_goals_order_blocked=sum(r['strict_goal_blocked'] for r in records),
                ideal_greedy_q_classes_blocked=sum(r['greedy_class_blocked'] for r in records),
                ideal_error_states_all_greedy_classes_blocked=sum(all(v) for v in blocked_states.values()),
                fixed_original_goal_order_blocked=fixed['strict_goal_blocked'],fixed_original_goal=fixed,
                cached_same_input_logit_bitwise_discrepancy_classes=sum(len(v)>1 for v in score_bits.values()),
                no_conflict_is_not_joint_feasibility=True,actual_binary64_global_infeasibility_certified=False)
            summaries.append(summary);write_at(OUT,'cells/'+cell+'.json',summary);print({k:v for k,v in summary.items() if k!='fixed_original_goal'},flush=True)
        write_at(OUT,'analysis.json',dict(cells=summaries,new_model_forward_or_derivative_or_solver_calls=0))
        lines=['# 扩大半径前：共享策略输入的必要排序反例检验','',
            '**检查跨不同合法动作集合的共享单动作输入，避免仅按完整观测分组遗漏排序循环。** 本报告只排除共享理想得分模型中的冲突，未发现路径不构成联合风险或网络参数可行性证明。','',
            '|边界|必要排序边|严格目标被阻断q|任意贪心纠错被阻断状态|原固定目标冲突|','|---|---:|---:|---:|---|']
        for r in summaries:lines.append(f"|{r['cell']}|{r['necessary_edges']}|{r['ideal_strict_goals_order_blocked']}|{r['ideal_error_states_all_greedy_classes_blocked']}|{r['fixed_original_goal_order_blocked']}|")
        lines+=['','纯弱边路径可能允许并列纠错，未被冒充严格不可能；路径中严格边或bad先于全部同输入good动作时，才排除一般贪心纠错。每条边与路径已核对原动作分数、合法性和并列顺序。','',
            '实际浮点同输入的一致性仅检查原缓存，不升级为整个参数空间的认证。原半径内的全域理想排除结论独立成立；该检查仅判断是否还有单纯扩大半径无法克服的排序障碍。','']
        (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8');verify(entry['bindings'],entry['external']);deadline(end)
        write_at(OUT,'decision.json',dict(status='OBSERVATION_ORDER_AUDIT_CLOSED',cells=3,
            fixed_original_goals_order_blocked=sum(r['fixed_original_goal_order_blocked'] for r in summaries),
            new_model_forward_or_derivative_or_solver_calls=0,original_acceptance_changed=False,seconds=monotonic()-begin))
    except BaseException as exc:
        write_at(OUT,'failure.json',dict(error=repr(exc),automatic_retries=0));raise
    finally:seal(OUT,entry)
    sealed=read(OUT/'delivery_manifest.json');verify(sealed['bindings'],sealed['external']);print(read(OUT/'decision.json'),flush=True)


if __name__=='__main__':main()
