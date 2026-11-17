import os
import threading
import traceback
from collections import defaultdict
from time import monotonic
from ..g8_rl_frozen_replay_factor_v1.common import Data
from ..g8_rl_greedy_repair_v1.core import BASE,ROOT,read,write,sha,rational,digest,Graph,F

OLD=BASE/'artifacts/g8_rl_frozen_replay_factor_v1'
SOURCE=BASE/'artifacts/g8_rl_greedy_repair_v1'
OUT=BASE/'artifacts/g8_rl_primary_event_audit_v1'
PROTO=BASE/'docs/G8_RL_PRIMARY_EVENT_AUDIT_V1_PROTOCOL.md'
REPORT=BASE/'docs/G8_RL_PRIMARY_EVENT_AUDIT_FINDINGS_20261016.md'
ZERO=(F(0),)*5


class Budget:
    def __init__(self):
        self.started=monotonic();self.replays=0;self.backups=0;self.audit_backups=0;self.passes=0
    def elapsed(self):return monotonic()-self.started
    def check(self):
        if self.elapsed()>=590:raise TimeoutError('590-second closure reserve')
    def begin(self):
        self.check();assert self.replays==0;self.replays=1
        write(OUT/'replay_counter/01.json',dict(label='g2_s43_I1_M_seen_C97T0',seconds=self.elapsed()))
    def backup(self,audit):
        self.check();key='audit_backups' if audit else 'backups'
        assert getattr(self,key)<1536;setattr(self,key,getattr(self,key)+1)
    def graph(self,label):
        self.check();assert self.passes<12;self.passes+=1
        write(OUT/'graph_counter'/f'{self.passes:02d}.json',dict(label=label,seconds=self.elapsed()))
    def receipt(self):
        return dict(replays=self.replays,backups=self.backups,audit_backups=self.audit_backups,
                    graph_passes=self.passes,seconds=self.elapsed(),new_paths=0,new_real_tasks=0,
                    new_real_training=0,old_real_task_starts=578,new_model_solves=0)


def save(path,obj):write(path,rational(obj))


def table_load(k,seed):
    table=read(OLD/'tables'/f'g{k}_s{seed}_I1_M_seen.json')
    policy={int(n):a for n,a in table['policy'].items()}
    assert digest(policy)==table['policy_hash']
    rows={r['node']:{a:(tuple(map(F,q)),c,F(b),F(w)) for a,q,c,b,w in r['actions']} for r in table['rows']}
    assert digest(table['rows'])==table['source_trace_hash']
    base=[dict(node=r['node'],actions=[[a,q,c] for a,q,c,b,w in r['actions']]) for r in table['rows']]
    assert digest(base)==table['Q_count_hash']
    return table,rows,policy


def replay(data,budget):
    """One estimator: only event97 terminal time changes; no graph is an input."""
    budget.begin()
    q={n:{a:(F(1),F(0),F(0),F(0),F(0)) for a in aa} for n,aa in data.layout.items()}
    counts={n:{a:0 for a in aa} for n,aa in data.layout.items()}
    initial={n:{a:F(1) for a in aa} for n,aa in data.layout.items()}
    event={n:{a:F(0) for a in aa} for n,aa in data.layout.items()}
    trace=[];changed_labels=0
    for p in data.paths:
        terminal=tuple(map(F,p['terminal_vector']));is_event=p['episode']==97
        if is_event:
            assert terminal[0]==data.rare_time and terminal[0]>0
            terminal=(F(0),)+terminal[1:];changed_labels+=1
        for j in reversed(range(12)):
            s=p['steps'][j];n=s['node'];a=s['action'];chosen=None
            if j==11:target=terminal;bi=F(0);we=F(is_event)
            else:
                child=s['child'];eligible=[b for b in data.layout[child] if counts[child][b]>0]
                assert p['steps'][j+1]['action'] in eligible
                chosen=min(eligible,key=lambda b:(q[child][b],data.tie(child,b)))
                target=q[child][chosen];bi=initial[child][chosen];we=event[child][chosen]
            m=counts[n][a]+1;counts[n][a]=m
            q[n][a]=tuple((x*(m-1)+y)/m for x,y in zip(q[n][a],target))
            initial[n][a]=(initial[n][a]*(m-1)+bi)/m
            event[n][a]=(event[n][a]*(m-1)+we)/m
            assert q[n][a][0]==initial[n][a]  # all post-intervention terminal times are0
            assert 0<=event[n][a]<=1
            budget.backup(False)
            trace.append(dict(episode=p['episode'],depth=j,node=n,action=a,selected_next=chosen,
                              target=target,Q=q[n][a],count=m,initial_mass=initial[n][a],event_weight=event[n][a]))
    assert changed_labels==1 and counts==data.counts
    rows=[dict(node=n,actions=[[a,q[n][a],counts[n][a],initial[n][a],event[n][a]] for a in aa]) for n,aa in sorted(data.layout.items())]
    policy={n:min(aa,key=lambda a:(q[n][a],data.tie(n,a))) for n,aa in data.layout.items()}
    result=dict(label='g2_s43_I1_M_seen_C97T0',rows=rows,policy=policy,policy_hash=digest(policy),
                source_trace_hash=digest(rows),changed_terminal_time_labels=changed_labels,
                paths_reused=128,source_path_digest=digest(data.paths))
    save(OUT/'censored_table.json',result);save(OUT/'censored_trace.json',trace)
    save(OUT/'sealed_before_evaluation.json',dict(table_sha256=sha(OUT/'censored_table.json'),trace_sha256=sha(OUT/'censored_trace.json')))
    return result,trace


def audit(data,result,trace,budget):
    """Independent reconstruction: explicit min/tie selection and incremental means."""
    values={(n,a):[F(1),F(0),F(0),F(0),F(0)] for n,aa in data.layout.items() for a in aa}
    visits={key:0 for key in values};bmass={key:F(1) for key in values};wmass={key:F(0) for key in values}
    ti=0
    for p in data.paths:
        for j in range(11,-1,-1):
            s=p['steps'][j];key=(s['node'],s['action']);selected=None
            if j==11:
                target=list(map(F,p['terminal_vector']))
                if p['episode']==97:target[0]=F(0)
                bi=F(0);we=F(p['episode']==97)
            else:
                child=s['child'];available=[a for a in data.layout[child] if visits[child,a]>0]
                smallest=min(tuple(values[child,a]) for a in available)
                tied=[a for a in available if tuple(values[child,a])==smallest]
                selected=sorted(tied,key=lambda a:data.tie(child,a))[0]
                target=values[child,selected][:];bi=bmass[child,selected];we=wmass[child,selected]
            visits[key]+=1;alpha=F(1,visits[key])
            values[key]=[x+alpha*(y-x) for x,y in zip(values[key],target)]
            bmass[key]+=alpha*(bi-bmass[key]);wmass[key]+=alpha*(we-wmass[key])
            row=trace[ti];ti+=1
            assert row['selected_next']==selected and row['target']==tuple(target)
            assert row['Q']==tuple(values[key]) and row['count']==visits[key]
            assert row['initial_mass']==bmass[key] and row['event_weight']==wmass[key]
            budget.backup(True)
    for r in result['rows']:
        n=r['node']
        for a,q,c,b,w in r['actions']:
            assert tuple(values[n,a])==q and visits[n,a]==c and bmass[n,a]==b and wmass[n,a]==w
        best=min(tuple(values[n,a]) for a in data.layout[n])
        tied=[a for a in data.layout[n] if tuple(values[n,a])==best]
        assert result['policy'][n]==min(tied,key=lambda a:data.tie(n,a))
    return dict(passed=True,all_five_costs_counts_and_source_masses_exact=True,backup_count=ti,
                policy_selection_independent=True,table_sha256=sha(OUT/'censored_table.json'))


def backward(g,policy,budget,label):
    g.validate(policy);budget.graph(label+'/backward');v={}
    for n in g.raw['order']:
        node=g.nodes[n]
        if node['k']==g.depth:v[n]=g.vector(node['cost'])
        else:
            edges=dict(node['actions'])[policy[n]]
            v[n]=tuple(sum(p*v[z][j] for p,z in edges) for j in range(5))
    return v


def forward(g,policy,budget,label):
    g.validate(policy);budget.graph(label+'/forward');flow=defaultdict(F);flow[g.root]=F(1);cost=[F(0)]*5;total=F(0)
    for n in reversed(g.raw['order']):
        node=g.nodes[n];mass=flow[n]
        if node['k']==g.depth:
            total+=mass
            for j,x in enumerate(g.vector(node['cost'])):cost[j]+=mass*x
        else:
            for p,z in dict(node['actions'])[policy[n]]:flow[z]+=mass*p
    assert total==1
    return tuple(cost),flow


def evaluate(g,policy,bound,budget,label):
    cost,flow=forward(g,policy,budget,label);v=backward(g,policy,budget,label)
    assert cost==v[g.root]
    delta=tuple(x-y for x,y in zip(cost,g.reference_vector));h=100*(g.ref[1]-F(bound))
    gap=cost[0]-100*F(bound);feasible=all(x<=0 for x in delta[1:])
    success=feasible and (gap<=min(F(1,1000),h/10) if h else delta[0]<=0)
    if feasible:assert gap>=0
    return dict(cost_pp=cost,delta_pp=delta,strictly_feasible=feasible,time_gain_pp=-delta[0],
                raw_time_minus_lower_pp=gap,certified_gap_pp=gap if feasible else None,
                headroom_pp=h,success=success),flow,v


def sample_support(data,n,a):
    paths=[p for p in data.paths if any(s['node']==n and s['action']==a for s in p['steps'])]
    labels=[tuple(map(F,p['terminal_vector'])) for p in paths]
    return dict(episodes=[p['episode'] for p in paths],count=len(paths),
                terminal_time_values=sorted(set(v[0] for v in labels)),
                terminal_mean=None if not labels else tuple(sum(v[j] for v in labels)/len(labels) for j in range(5)),
                unique_terminal_vectors=len(set(labels)))


def zero_attribution(g,bound,budget):
    reference,_,refvalue=evaluate(g,g.reference,bound,budget,'zero/reference')
    assert reference['strictly_feasible'] and reference['delta_pp']==ZERO
    results=[]
    for seed in (42,43,44):
        _,rows,policy=table_load(1,seed);d=Data(1,seed,g.reference)
        result,flow,_=evaluate(g,policy,bound,budget,f'zero/seed{seed}')
        old=read(OLD/'evaluations'/f'g1_s{seed}_I1_M_seen.json')
        assert result['delta_pp']==tuple(map(F,old['delta_pp']))
        assert all(rows[n][a][2]==0 for n,aa in d.layout.items() for a in aa if rows[n][a][1]>0)
        assert all(rows[n][a][0][0]==d.common for n,aa in d.layout.items() for a in aa if rows[n][a][1]>0)
        states=[];summed=[F(0)]*5
        for n,aa in g.actions.items():
            if len(aa)<2:continue
            qref={a:tuple(sum(p*refvalue[z][j] for p,z in dict(g.nodes[n]['actions'])[a]) for j in range(5)) for a in aa}
            chosen=policy[n];ref=g.reference[n]
            adv=tuple(x-y for x,y in zip(qref[chosen],refvalue[n]))
            contribution=tuple(flow[n]*x for x in adv)
            for j,x in enumerate(contribution):summed[j]+=x
            differing=next((j for j in range(5) if len({rows[n][a][0][j] for a in aa})>1),None)
            states.append(dict(node=n,depth=g.nodes[n]['k'],occupancy=flow[n],chosen=chosen,reference_action=ref,
                chosen_differs=chosen!=ref,decisive_component=differing,estimated_rows=rows[n],
                exact_reference_continuation_Q=qref,local_advantage=adv,weighted_contribution_pp=contribution,
                label_support={a:sample_support(d,n,a) for a in aa}))
        assert tuple(summed)==result['delta_pp']
        results.append(dict(seed=seed,evaluation=result,competitive_states=states,
                            exact_performance_difference_identity=True,contribution_sum_pp=tuple(summed),
                            all_visited_time_estimates_equal_common=True,common_terminal_time=d.common,
                            no_new_estimator_updates=True))
        print(dict(stage='zero_readonly',seed=seed,feasible=result['strictly_feasible'],seconds=budget.elapsed()),flush=True)
    return results


def fmt(x):return f'{float(F(x)):.12g}'
def vector(v):return ', '.join(fmt(x) for x in v)


def make_report(event,zeros,budget):
    a=event['original'];b=event['censored'];lost=a['success'] and not b['success']
    lines=['# 主候选单事件依赖与零图违约归因：执行报告', '', '日期：2026-10-16。固定原正、零图及H，严格按新登记协议执行。', '',
           '## 主候选第97事件干预', '',
           '唯一新增估计器是I1/M_seen、正图seed43。只将第97条固定路径的终端时间标签置零，不删除路径，保留四旁标签及全部行为和访问次数。置零是估计器敏感性检查，模型真实成本不变。原始成功表直接复用，未换成其他变体。', '',
           '| 指标 | 原始主候选 | 单事件时间置零 |','|---|---:|---:|',
           f'| 根动作 | {event["original_root_action"]} | {event["censored_root_action"]} |',
           f'| 四旁精确可行 | {a["strictly_feasible"]} | {b["strictly_feasible"]} |',
           f'| 时间收益pp | {fmt(a["time_gain_pp"])} | {fmt(b["time_gain_pp"])} |',
           f'| 认证差距pp | {fmt(a["certified_gap_pp"]) if a["certified_gap_pp"] is not None else "不适用"} | {fmt(b["certified_gap_pp"]) if b["certified_gap_pp"] is not None else "不适用"} |',
           f'| 原近界标准达标 | {a["success"]} | {b["success"]} |','',
           f'全策略改变{len(event["changed_states"])}个状态；其中原策略可达{event["changed_reachable_original"]}个，置零策略可达{event["changed_reachable_censored"]}个。根五成本Q及初值/事件来源精确分数见event_dependency.json；访问计数逐项相同。', '',
           ('原始成功在单事件时间置零后消失，证明本固定日志、预定主候选的这次成功依赖该标签。该结论不能推广成所有RL都依赖单事件，也不能区分增加覆盖后的表现。' if lost else
            '单事件置零后仍保留成功；本干预未证实业务终点依赖该时间标签。根数值来源与最终策略稳健性须分开，不能从这一个结果推出跨日志、跨种子稳健。'), '',
           '标签变化可通过字典序min改变后续选取的旁成本目标，因此不是只对最终根Q作线性扣减；记录完整有限干预结果，不把来源权重当作策略总效应。', '',
           '## 零图：估值修复后的实际违约来源', '',
           '三种子复用已封存I1/M_seen策略，未更新Q或修复动作。五成本顺序为时间、平均合同成本、最差流、逾期数/结算数、不满足率，均越小越好。', '',
           '| 种子 | 可行 | 五成本相对参考残差pp | 实际偏离且有非零贡献的状态 |','|---|---|---|---|']
    for z in zeros:
        active=[s['node'] for s in z['competitive_states'] if s['chosen_differs'] and s['occupancy'] and any(s['weighted_contribution_pp'])]
        lines.append(f'| {z["seed"]} | {z["evaluation"]["strictly_feasible"]} | {vector(z["evaluation"]["delta_pp"])} | {active} |')
    lines.extend(['', '采用固定参考续策的精确性能差分恒等式：每状态贡献 = 候选占用概率 × [该动作后接参考续策的成本 − 该状态参考成本]。所有状态五分量之和与前后向策略成本差精确相等。该分解不要求候选后续遵循参考，也不把未到达节点算入实际损害。', ''])
    names=('时间','平均合同成本','最差流成本','逾期比例','不满足率')
    for z in zeros:
        lines.append(f'### 零图seed{z["seed"]}')
        lines.append('')
        for s in z['competitive_states']:
            n=s['node'];chosen=s['chosen'];ref=s['reference_action'];dec=s['decisive_component']
            lines.append(f'- 节点{n}（深度{s["depth"]}），候选占用{fmt(s["occupancy"])}，选择{chosen}，参考{ref}；估计排序首次区分分量为{names[dec] if dec is not None else "全部相等，参考优先"}。')
            for action,row in s['estimated_rows'].items():
                support=s['label_support'][action]
                lines.append(f'  动作{action}：访问{row[1]}次，Q=({vector(row[0])})；固定参考续策条件期望=({vector(s["exact_reference_continuation_Q"][action])})；日志终端时间取值{[fmt(x) for x in support["terminal_time_values"]]}。')
            lines.append(f'  实际加权贡献pp=({vector(s["weighted_contribution_pp"])})。')
        lines.append('')
    lines.extend(['全部已访问时间Q恢复为共同观测终端时间，仅说明初始化/未知目标造成的低估被去除。竞争动作的真实条件时间可能不同，有限日志却给出同一时间标签；贪心遂进入旁成本比较，经验旁成本排序仍可能与模型期望冲突。完整日志终端均值及访问分布记录在zero_attribution.json，Q为自举估计，不能将其直接称为该动作样本均值。', '',
                  '三种子实际损害的精确节点、决定分量及贡献以上表和JSON为准。H合法并不等于四旁非劣；字典序比较估计Q也不是硬约束投影。全反馈模型在本轮仅用于只读归因，没有回流采样器，不把规划能力写成RL独立增量。', '',
                  '## 停止与研究结论', '',
                  '本轮正确性检查全部通过，按最小范围完成后停止；未触发预算或实现故障停止。旧六单元联合验收失败仍保持，不授权真实训练或追加路径，不选最好变体。单一日志机制证据不提供泛化结论，零图认证收益空间仍为0；正图的既有空间是真实的模型内空间，但其稳定采样获取尚未证明。RL独立优势、VQ增量及真实任务优化上限均未建立。', '',
                  f'预算：新增估计重放{budget.replays}/1，估计更新{budget.backups}/1536，独立审计{budget.audit_backups}/1536，图传播{budget.passes}/12；正文生成时{budget.elapsed():.3f}秒，完整收尾时钟见final_receipt.json。新路径0、真实执行0、真实训练0，旧累计启动578不变。', '',
                  '输入来自上轮delivery_closure_manifest.json；运行前后均核验绑定。旧导航原始字节单独归档，旧科学源文件和结果不修改。当前版本的entry、封存表、独立审计、事件对照、零图分解、决定及最终清单构成复现链。'])
    with REPORT.open('x',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')


def main():
    assert not OUT.exists() and not REPORT.exists();budget=Budget()
    def hard_stop():
        save(OUT/'watchdog_stop.json',dict(hard_stop=True,**budget.receipt()));os._exit(124)
    timer=threading.Timer(600,hard_stop);timer.daemon=True;timer.start()
    stage='entry_hashes'
    try:
        parent=OLD/'delivery_closure_manifest.json';bindings=dict(read(parent)['bindings'])
        for name,h in bindings.items():budget.check();assert sha(ROOT/name)==h,name
        bindings[parent.relative_to(ROOT).as_posix()]=sha(parent)
        for p in (PROTO,*__import__('pathlib').Path(__file__).parent.glob('*.py')):
            bindings[p.relative_to(ROOT).as_posix()]=sha(p)
        save(OUT/'entry.json',dict(bindings=bindings,protocol_sha256=sha(PROTO),limits=dict(replays=1,backups=1536,audit_backups=1536,graph_passes=12,wall_seconds=600),primary='I1/M_seen',counterfactual='only_episode97_terminal_time_to_zero'))
        stage='preflight'
        graphs={};bounds={}
        for k in (1,2):
            scope=read(SOURCE/f'graph{k}_scope.json');gate=read(BASE/'artifacts/g8_rl_certified_diagnostic_v1'/f'graph{k}_gate.json')
            assert sha(ROOT/scope['graph_path'])==scope['graph_sha256']==gate['graph_sha256']
            graphs[k]=Graph(k,ROOT/scope['graph_path'],gate['reference'],gate['reference_policy'],scope['settled'])
            bounds[k]=gate['certified_lower_time']
        d=Data(2,43,graphs[2].reference);original,original_rows,original_policy=table_load(2,43)
        assert d.layout==graphs[2].actions and d.common==0
        for p in d.paths:assert tuple(map(F,p['terminal_vector']))==graphs[2].vector(graphs[2].nodes[p['terminal_node']]['cost'])
        save(OUT/'preflight.json',dict(passed=True,paths=128,changed_label_episode=97,graph_solves=0,seconds=budget.elapsed()))
        stage='single_replay';new,trace=replay(d,budget)
        stage='independent_audit';save(OUT/'independent_audit.json',audit(d,new,trace,budget))
        for r in new['rows']:
            for a,q,c,b,w in r['actions']:assert original_rows[r['node']][a][1]==c
        print(dict(stage='single_replay_and_audit_passed',**budget.receipt()),flush=True)
        stage='event_exact_evaluation'
        old_eval,oldflow,_=evaluate(graphs[2],original_policy,bounds[2],budget,'positive/original')
        known=read(OLD/'evaluations/g2_s43_I1_M_seen.json')
        assert old_eval['delta_pp']==tuple(map(F,known['delta_pp'])) and old_eval['success']==known['success']
        censored_policy=new['policy'];new_eval,newflow,_=evaluate(graphs[2],censored_policy,bounds[2],budget,'positive/censored')
        newrows={r['node']:{a:dict(Q=q,visits=c,initial_mass=b,event_weight=w) for a,q,c,b,w in r['actions']} for r in new['rows']}
        changed=[n for n in original_policy if original_policy[n]!=censored_policy[n]]
        event=dict(original=old_eval,censored=new_eval,original_root_action=original_policy[d.root],censored_root_action=censored_policy[d.root],
            original_root_rows=original_rows[d.root],censored_root_rows=newrows[d.root],changed_states=changed,
            changed_reachable_original=sum(oldflow[n]>0 for n in changed),changed_reachable_censored=sum(newflow[n]>0 for n in changed),
            changes=[dict(node=n,original_action=original_policy[n],censored_action=censored_policy[n],original_occupancy=oldflow[n],censored_occupancy=newflow[n]) for n in changed],
            all_counts_unchanged=True,only_one_time_label_changed=True,success_lost=old_eval['success'] and not new_eval['success'])
        save(OUT/'event_dependency.json',event)
        print(dict(stage='event_result',original_success=old_eval['success'],censored_success=new_eval['success'],censored_gain_pp=float(new_eval['time_gain_pp']),changed_states=len(changed),seconds=budget.elapsed()),flush=True)
        stage='zero_readonly';zeros=zero_attribution(graphs[1],bounds[1],budget);save(OUT/'zero_attribution.json',zeros)
        assert (budget.replays,budget.backups,budget.audit_backups,budget.passes)==(1,1536,1536,12)
        sealed=read(OUT/'sealed_before_evaluation.json')
        assert sha(OUT/'censored_table.json')==sealed['table_sha256'] and sha(OUT/'censored_trace.json')==sealed['trace_sha256']
        stage='delivery'
        for name,h in bindings.items():budget.check();assert sha(ROOT/name)==h,name
        save(OUT/'input_unchanged_before_navigation.json',dict(passed=True,binding_count=len(bindings),seconds=budget.elapsed()))
        make_report(event,zeros,budget)
        save(OUT/'decision.json',dict(completed=True,correctness_passed=True,event_success_lost=event['success_lost'],
            original_six_cell_gate_still_failed=True,old_branch_stopped=True,real_v2_stopped=True,
            stop=True,stop_reason='minimal_protocol_completed_and_prior_joint_gate_failed',real_training_admitted=False,
            no_best_variant_selection=True,G8_original=False,RL_independent_gain_proven=False,VQ_gain_proven=False,**budget.receipt()))
        current=ROOT/'CURRENT_DELIVERY.md';snapshot=OUT/'prior_CURRENT_DELIVERY.md'
        snapshot.write_bytes(current.read_bytes());assert sha(snapshot)==bindings['CURRENT_DELIVERY.md']
        save(OUT/'navigation_snapshot.json',dict(original='CURRENT_DELIVERY.md',sha256=sha(snapshot),snapshot=snapshot.relative_to(ROOT).as_posix()))
        text=current.read_text(encoding='utf-8')
        lead=('\n- **主候选第97事件依赖检验与零图只读归因完成，旧联合失败与停止保持。** '
              f'唯一新增I1/M_seen、正图seed43单标签置零重放：原成功={old_eval["success"]}，置零成功={new_eval["success"]}，时间收益由{fmt(old_eval["time_gain_pp"])}变为{fmt(new_eval["time_gain_pp"])}pp；全策略改变{len(changed)}状态。'
              '零图三种子根时间估计虽修复，固定策略仍违约；实际可达状态的占用加权成本分解与整策略残差精确一致。'
              '本轮1次估计重放、1536次备份及1536次独立重建、12次图传播，新路径/真实训练/执行均0。'
              '不选最好变体，不扩大真实训练，旧累计578、题目/场景/H及G8未通过保持。'
              '[冻结协议](C:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/docs/G8_RL_PRIMARY_EVENT_AUDIT_V1_PROTOCOL.md)、'
              '[完整结果与归因](C:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/docs/G8_RL_PRIMARY_EVENT_AUDIT_FINDINGS_20261016.md)。\n')
        assert '## 当前状态\n' in text
        current.write_text(text.replace('## 当前状态\n','## 当前状态\n'+lead,1),encoding='utf-8')
        for name,h in bindings.items():
            budget.check();p=snapshot if name=='CURRENT_DELIVERY.md' else ROOT/name
            assert sha(p)==h,name
        save(OUT/'historical_bindings_verified.json',dict(passed=True,count=len(bindings),navigation_checked_through_snapshot=True))
        final_bindings=dict(bindings);final_bindings['CURRENT_DELIVERY.md']=sha(current)
        for p in (*OUT.rglob('*'),REPORT):
            if p.is_file():final_bindings[p.relative_to(ROOT).as_posix()]=sha(p)
        save(OUT/'delivery_manifest.json',dict(bindings=final_bindings,parent_manifest_sha256=sha(parent),parent_scientific_inputs_unchanged=True))
        for name,h in final_bindings.items():budget.check();assert sha(ROOT/name)==h,name
        save(OUT/'final_receipt.json',dict(passed=True,manifest_sha256=sha(OUT/'delivery_manifest.json'),verified_binding_count=len(final_bindings),**budget.receipt()))
        print(dict(stage='completed',event_success_lost=event['success_lost'],**budget.receipt()),flush=True)
    except BaseException as exc:
        save(OUT/'failure.json',dict(stage=stage,error=repr(exc),traceback=traceback.format_exc(),automatic_retry=False,**budget.receipt()))
        print(dict(stage=stage,error=repr(exc),**budget.receipt()),flush=True)
        raise
    finally:timer.cancel()


if __name__=='__main__':main()
