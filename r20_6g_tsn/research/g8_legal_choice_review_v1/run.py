import gzip
import pickle
from fractions import Fraction as F
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import numpy as np
import torch
from ..g8_three_arm_mvp_v1.core import BASE,ROOT,read,write,sha
from ..g8_three_arm_mvp_v1.run import verify,seal
from ..g8_three_arm_mvp_review_v1.run import independent
from ..g8_legal_choice_counterfactual_v1.run import start_branch,full_trace,fresh_outcomes,BC
from ..stage8c4h.replay import unavailable_segments,between
from ...structured_rl.contracts import make_contract
from ...structured_rl.opportunity import JointOpportunity
from ...structured_rl.optimized_opportunity import OptimizedJointOpportunity
from ..stage8c4g.exact import ExactOpportunity

SOURCE=BASE/'artifacts/g8_legal_choice_counterfactual_v1'
OUT=BASE/'artifacts/g8_legal_choice_review_v1'


def rfrac(row):return F(row['numerator'],row['denominator'])


def from_packets(packets,metrics):
    trace=dict(packet_outcomes=packets,metrics=metrics,decisions=128,full_FLUSH=True)
    independent(trace)
    contracts={f:make_contract(f,f[0]) for f in ('A0','A1','B0','B1')}
    fake=NS(observer=NS(contracts=contracts),packets={p['packet_id']:NS(flow_id=p['flow'],on_time=p['on_time'],
        delivery_tick=p['delivery'],deadline_tick=p['deadline']) for p in packets})
    h=metrics['accounting_tick'];a=F(0);t=F(0);rates=[];satisfied=0
    for row in metrics['flows']:
        c=contracts[row['flow']]
        pp=[p for p in packets if p['flow']==row['flow']]
        missed=sum(p['delivery'] is None or p['delivery']>p['deadline'] for p in pp)
        rate=F(missed,len(pp));rates.append(rate)
        a+=max(F(0),rate-c.epsilon)/4
        ok=rate<=c.epsilon
        if c.has_time:
            seg=unavailable_segments(fake,c.flow_id,h)
            u=between(seg,0,h)
            assert u==row['U_ticks']
            t+=max(F(0),F(u,h)-c.eta)/2
            ok=ok and F(u,h)<=c.eta
        satisfied+=ok
    on_time=sum(p['delivery'] is not None and p['delivery']<=p['deadline'] for p in packets)
    a0=next(r for r in metrics['flows'] if r['flow']=='A0')['U_ticks']
    return dict(on_time=F(on_time),on_time_ratio=F(on_time,len(packets)),average_excess=a,
        worst_flow_miss=max(rates),time_excess=t,satisfied_ratio=F(satisfied,4),business_J=a+t,
        A0_U_ticks=F(a0),A0_unavailable=F(int(a0>0)))


def main():
    assert not OUT.exists()
    parent=read(SOURCE/'delivery_manifest.json');verify(parent['bindings'])
    frozen=dict(parent['bindings'])
    for p in (SOURCE/'delivery_manifest.json',*sorted(Path(__file__).parent.glob('*.py'))):
        frozen[p.relative_to(ROOT).as_posix()]=sha(p)
    write(OUT/'entry.json',dict(bindings=frozen,new_training=False,new_teacher_queries=0,
        deterministic_leaf_replay_rule=['all_success','max_A0_U','max_depth','first'],
        paired_replay_indices=[0,255],scope='finite conditional model, not method confirmation'))
    try:
        analysis=read(SOURCE/'analysis.json')
        config=read(SOURCE/'entry.json')['config'];metadata=read(SOURCE/'root.json')
        prefix=metadata['prefix_packets']
        prefix_misses={fid:sum(p['flow']==fid and not p['on_time'] for p in prefix) for fid in ('A0','B1')}
        assert prefix_misses=={'A0':4,'B1':4}
        terminal_n={f['flow']:f['N'] for f in metadata['original_source_metrics']['flows']}
        average_marginal={fid:F(1,4*terminal_n[fid]) for fid in ('A0','B1')}
        assert all(F(4,terminal_n[fid])>make_contract(fid,fid[0]).epsilon for fid in ('A0','B1'))
        with gzip.open(SOURCE/'private_root.pkl.gz','rb') as stream:root,event=pickle.load(stream)
        policy=torch.load(BC,map_location='cpu',weights_only=True)['policy']
        expected={};all_leaves={};terminal_count=0;checks=[]
        for arm in ('0','1'):
            leaves=read(SOURCE/f'exact_action{arm}_leaves.json');all_leaves[arm]=leaves
            codes=[''.join('1' if p['success'] else '0' for p in leaf['path']) for leaf in leaves]
            assert len(codes)==len(set(codes))
            code_set=set(codes);children={};decode_at={};mass=F(0);weighted={}
            for leaf,code in zip(leaves,codes):
                assert len(code)<=12 and not any(code[:i] in code_set for i in range(len(code)))
                probability=F(9**code.count('1'),10**len(code))
                assert probability==rfrac(leaf['weight'])
                mass+=probability
                seen=set()
                for i,p in enumerate(leaf['path']):
                    key=(p['packet_id'],p['attempt_index'])
                    assert key not in seen and p['attempt_index']>=metadata['begun_attempts'].get(p['packet_id'],0)
                    seen.add(key)
                    at=code[:i]
                    assert at not in decode_at or decode_at[at]==key
                    decode_at[at]=key
                    children.setdefault(at,set()).add(code[i])
                values=from_packets(prefix+leaf['tail_packets'],leaf['metrics'])
                for key,value in values.items():
                    assert abs(float(value)-leaf['values'][key])<1e-14
                    weighted[key]=weighted.get(key,F(0))+probability*value
                terminal_count+=1
            assert mass==1 and all(v=={'0','1'} for v in children.values())
            assert len(children)==analysis['exact'][arm]['branching_nodes']
            assert len(leaves)==analysis['exact'][arm]['leaves']
            for key,value in weighted.items():
                assert value==rfrac(analysis['exact'][arm]['expected'][key])
            expected[arm]=weighted
            spot=sorted({codes.index('1'*max(len(c) for c in codes if set(c)<={'1'})),
                max(range(len(leaves)),key=lambda i:leaves[i]['values']['A0_U_ticks']),
                max(range(len(leaves)),key=lambda i:len(leaves[i]['path'])),0})
            for index in spot:checks.append((arm,index))
        mc_rows=read(SOURCE/'paired_values.json');assert len(mc_rows)==256
        for i,row in enumerate(mc_rows):
            branches=[]
            for arm in (0,1):
                trace=read(SOURCE/'paired'/f'replica{i}_action{arm}.json')
                values=from_packets(trace['packet_outcomes'],trace['metrics'])
                assert trace['exact_O_calls']==0
                assert all(abs(float(v)-row['branches'][arm][k])<1e-14 for k,v in values.items())
                branches.append(values)
            for key in branches[0]:
                assert abs(float(branches[0][key]-branches[1][key])-row['A0_minus_B1'][key])<1e-14
        replays=0
        with (patch.object(OptimizedJointOpportunity,'calculate',side_effect=AssertionError('review O access')),
              patch.object(JointOpportunity,'calculate',side_effect=AssertionError('review O access')),
              patch.object(ExactOpportunity,'calculate',side_effect=AssertionError('review O access'))):
            for arm,index in checks:
                leaf=all_leaves[arm][index]
                outcomes={pid:list(v) for pid,v in root.outcomes._outcomes.items()}
                for p in leaf['path']:outcomes[p['packet_id']][p['attempt_index']]=p['success']
                sim=start_branch(root,event,config['actions'][int(arm)],outcomes,policy)
                sim.run();trace=full_trace(sim)
                assert trace['metrics']==leaf['metrics']
                assert [p for p in trace['packet_outcomes'] if p['deadline']>=config['root_tick']]==leaf['tail_packets']
                checks_row=dict(action=int(arm),leaf=index,exact_leaf_reproduced=True)
                write(OUT/'spot_replays'/f'exact_action{arm}_leaf{index}.json',dict(check=checks_row,trajectory=trace))
                replays+=1
            for replica in (0,255):
                outcomes=fresh_outcomes(root,config,replica)
                for arm in (0,1):
                    sim=start_branch(root,event,config['actions'][arm],outcomes,policy)
                    sim.run();trace=full_trace(sim)
                    archived=read(SOURCE/'paired'/f'replica{replica}_action{arm}.json')
                    assert all(trace[k]==archived[k] for k in ('metrics','packet_outcomes','actions'))
                    write(OUT/'spot_replays'/f'paired_replica{replica}_action{arm}.json',trace)
                    replays+=1
        delta={k:expected['0'][k]-expected['1'][k] for k in expected['0']}
        for key,value in delta.items():assert value==rfrac(analysis['exact_A0_minus_B1'][key])
        write(OUT/'analysis.json',dict(passed=True,exact_leaves_checked=terminal_count,
            paired_terminals_checked=512,deterministic_suffix_spot_replays=replays,
            exact_expectations={arm:{k:float(v) for k,v in rr.items()} for arm,rr in expected.items()},
            exact_A0_minus_B1={k:float(v) for k,v in delta.items()},
            paired_random=analysis['paired_random'],new_training=False,new_teacher_queries=0,
            full_branch_probability_mass=True,only_selected_full_state=True,G8_original=False))
        write(OUT/'decision.json',dict(review_passed=True,exact_tree_and_packet_integral_passed=True,
            A0_lower_conditional_J=delta['business_J']<0,conditional_diagnostic_only=True,G8_original=False))
        write(OUT/'local_metric_scale.json',dict(prefix_misses=prefix_misses,terminal_N=terminal_n,
            mean_excess_cost_per_extra_miss={k:float(v) for k,v in average_marginal.items()},
            interpretation='fixed root already above thresholds; local average component only, not action expectation'))
        table='\n'.join(f"|{'先发A0' if arm=='0' else '先发B1'}|{float(rr['business_J'])*100:.6f}%|"
            f"{float(rr['on_time']):.6f}|{float(rr['average_excess'])*100:.6f}%|"
            f"{float(rr['time_excess'])*100:.6f}%|{float(rr['worst_flow_miss'])*100:.6f}%|"
            f"{float(rr['A0_U_ticks'])/30720:.6f}ms|{float(rr['A0_unavailable'])*100:.6f}%|" for arm,rr in expected.items())
        selected_J=delta['business_J']
        meaning=('固定条件下先发A0的期望J更低。负面时间路径并非这两个动作的唯一比较依据；当前支持A0优先的局部期望代价方向。' if selected_J<0 else
                 '固定条件下先发B1的期望J更低。此前A0连续失期的坏路径没有代表这两个动作的平均J排序；不应只修复一个坏样本后宣称整体改善。' if selected_J>0 else
                 '两个动作在固定条件下期望J相同；单次坏路径不能作为稳定平均收益依据。')
        report=f'''# 两个H合法动作的固定根配对反事实与精确期望

**精确期望J差（A0优先−B1优先）为{float(selected_J)*100:.6f}个百分点。原G8仍未通过。**

{meaning}

固定同一个common0模拟器根，当前UL动作前tick1789448；两动作H均(2,1)，均合法。只改变首动作，随后两分支全部使用同一冻结BC政策，包含完整后续反馈、重传、CQF、deadline和接收器结算。没有训练、教师/O查询或指标权重修改。

|根动作|期望业务J↓|期望按时份数↑|期望平均正超额↓|期望时间超额↓|期望最差流↓|A0期望不可用时长↓|A0发生不可用概率↓|
|---|---:|---:|---:|---:|---:|---:|---:|
{table}

根之前A0与B1各已失期4份，最终报文总数分别32和16，均已超过各自平均失期阈值。此处多失期1份给平均正超额项增加的代价分别为{float(average_marginal['A0'])*100:.6f}/{float(average_marginal['B1'])*100:.6f}个百分点，B1恰为A0的两倍。这是冻结指标的局部边际系数，不能单独决定完整动作期望，也不能据此改权重。

每个动作对实际发生的未来解码按成功9/10、失败1/10完整分支。A0/B1精确终点数为{analysis['exact']['0']['leaves']}/{analysis['exact']['1']['leaves']}，各概率质量精确为1，最多未来解码{analysis['exact']['0']['max_future_decodes']}/{analysis['exact']['1']['max_future_decodes']}。未消费的潜在结果不影响政策，自然积分为1。两个边际期望的差是同一条件的期望动作代价差，不是精确配对胜率。

另有256组共同潜在无线结果、512次配对后续执行；随机配对J差均值{analysis['paired_random']['business_J']['mean']*100:.6f}个百分点，A0较低{analysis['paired_random']['business_J']['A0_less']}组、较高{analysis['paired_random']['business_J']['A0_more']}组、相同{analysis['paired_random']['business_J']['equal']}组。随机副本不按结果追加。稀有事件下有限样本可偏离精确期望，主判断使用完整精确积分。

## 验证与意义边界

原始根的BC重放及原无线结果续跑逐条核对全部动作、报文和指标。复核全部{terminal_count}个精确终点、512个随机终点、概率路径唯一性/前缀互斥、完整二叉节点、质量1及独立报文可用性积分，另做{replays}次预定规则选出的后续重放，全部一致。复核不训练或调用教师。

条件固定了完整模拟器状态、已发生的前缀、未来到达日历及后续BC政策。未来无线分布是冻结独立Bernoulli抽象，不是真实信道测量。本结果**不是仅给定公开DTO的全部隐藏状态期望，不证明充分Markov信息、典型负载总体优势、RL必要性或原G8通过**。根由已知负面案例事后选择，不能视为独立确认。

本轮总执行{analysis['seconds']:.3f}秒；各阶段成本见原analysis.json。此前0追加轮次决定和旧100轮开发主终点保持。若把本结果用于修改方法，所用校准案例已经参与开发，新方法需要新的隔离校准/确认。

下一步应依据本局部期望排序决定是否还值得追踪该动作机制，并在未按结果挑选的开发状态上检验其适用边界；不因一个反例增大训练预算或改指标权重。只有可重复的策略增量才值得新的跨学习种子训练。
'''
        (OUT/'RESULTS.md').write_text(report,encoding='utf-8')
        print(dict(review_passed=True,exact_leaves=terminal_count,spot_replays=replays,
            exact_A0_minus_B1={k:float(v) for k,v in delta.items()},expected={a:{k:float(v) for k,v in rr.items()} for a,rr in expected.items()}),flush=True)
    except BaseException as exc:
        write(OUT/'failure.json',dict(error=repr(exc)));raise
    finally:seal(OUT,frozen)


if __name__=='__main__':
    torch.set_num_threads(1);main()
