"""Independent receiver-history and analytic closure; no opportunity calls."""
from dataclasses import replace,asdict
from fractions import Fraction as F
from itertools import product
from pathlib import Path
from time import monotonic
from ..g8_public_state_intervention_v1.run import public_state,serialize
from ..stage8c4n.structure import safety
from ..stage8c4g.exact import calendar_after
from ...structured_rl.receiver import ReceiverMonitor
from ...model.config import load_model_config
from ..mainline_warm_transfer_v1.common import ROOT,BASE,read,sha,verify,write_at,seal
from .encoder import counts,encode

SOURCE=BASE/'artifacts/g8_public_state_intervention_v1'
OUT=BASE/'artifacts/g8_public_state_intervention_v1_review'
PROTO=BASE/'docs/G8_PUBLIC_RELATION_REVIEW_V1_PROTOCOL.md'


def enumerated_gain(p,t0,t1,end,same_flow):
    """Independent finite Bernoulli events and integrated unavailable times."""
    q=1-p;before=after=F()
    for first,second in product((False,True),repeat=2):
        probability=(p if first else q)*(p if second else q)
        baseline= t1 if second else end
        # The flow already is unavailable throughout this interval.
        before+=probability*baseline
        recovered=min(t0 if first else end,t1 if second and same_flow else end)
        if not same_flow:baseline=end
        after+=probability*recovered
    # Different flow has no baseline later recovery; current action gain p(E-t0).
    if not same_flow:before=F(end)
    return before-after


def main():
    if OUT.exists():raise FileExistsError('one additive analytic review')
    parent=read(SOURCE/'delivery_manifest.json');verify(parent['bindings'],parent['external'])
    entry=dict(bindings=dict(parent['bindings']),external=parent['external'],new_opportunity_calls=0,new_network_forwards=0)
    for p in (SOURCE/'delivery_manifest.json',PROTO,*sorted(Path(__file__).parent.glob('*.py'))):
        entry['bindings'][p.relative_to(ROOT).as_posix()]=sha(p)
    write_at(OUT,'entry.json',entry);start=monotonic()
    try:
        model=load_model_config(require_verified_gates=False);rows=read(SOURCE/'rows.json');checks=[]
        assert read(SOURCE/'decision.json')['complete'] and len(rows)==288
        for row in rows:
            obs,ctx,observer=public_state(model,*row['cell']);view=safety(model,obs,ctx)
            assert serialize(asdict(obs))==row['observation'] and serialize(asdict(ctx))==row['context']
            # Reconstruct old reports via the receiver, not the hand integration.
            receiver=ReceiverMonitor([v.contract for v in obs.flows])
            old=[p for p in observer.packets.values() if p.packet_id.startswith('old')]
            for packet in old:receiver.register(packet)
            cursor=0;reports=[]
            cycle=observer.settings['receiver_cycle_ticks']
            for end in range(cycle,obs.flows[0].watermark+1,cycle):
                if end==30720:
                    for packet in old:receiver.deadline(packet.packet_id,30720)
                reports.extend(receiver.measure(end));cursor=end
            assert serialize([asdict(r) for r in reports])==row['reports']
            augmented,mask=encode(model,obs,ctx,view,relation=True)
            control,control_mask=encode(model,obs,ctx,view,relation=False)
            assert list(counts(obs,ctx,view))==row['extra_known_same_flow_counts']
            assert all(len(a)==len(b)==28 and a[:-1]==b[:-1]==original and b[-1]==0.
                       for a,b,original in zip(augmented,control,row['features']))
            assert list(mask)==list(control_mask)==row['mask']
            checks.append(dict(index=row['index'],receiver_reports_reproduced=True,public_state_reproduced=True,
                               original_27_features_unchanged=True,width_matched_control=True))
        pair=rows[64:66]
        assert pair[0]['signature_sha256']==pair[1]['signature_sha256']
        assert pair[0]['features'][0]==pair[0]['features'][1]
        obs,ctx,_=public_state(model,*pair[0]['cell'])
        ops=list(calendar_after(model,ctx.tick,ctx.tick+2*model.calendar_period_ticks))[:4]
        d0,d1=[model.optimistic_delivery(q.end_tick) for q in ops[:2]]
        end=max(model.optimistic_delivery(q.end_tick) for q in ops)
        p=1-model.tb_failure_probability;y=obs.flows[0].Y;t=obs.flows[0].contract.period
        same=p*((d1-d0)+(1-p)*(end-d1));other=p*(end-d0)
        assert same==enumerated_gain(p,F(d0),F(d1),F(end),True)
        assert other==enumerated_gain(p,F(d0),F(d1),F(end),False)
        gap=y/t**2*p**2*(end-d1)
        g0=list(map(F,pair[0]['guidance']));g1=list(map(F,pair[1]['guidance']))
        assert g0[1]-g0[0]==g1[0]-g1[1]==gap>0
        assert F(pair[0]['delta_U'][0][0])==-same and F(pair[0]['delta_U'][1][1])==-other
        # Parametric identity checks include degeneracy boundaries, not simulations.
        for probability in (F(0),F(1,10),F(1,2),F(9,10),F(1)):
            for last in (F(d1),F(end),F(end+100)):
                a=enumerated_gain(probability,F(d0),F(d1),last,True)
                b=enumerated_gain(probability,F(d0),F(d1),last,False)
                assert b-a==probability**2*(last-d1)
        view=safety(model,obs,ctx)
        for field in ('acknowledged','feedback_pending'):
            changed=replace(obs,packets=tuple(replace(v,**{field:True}) if v.packet_id=='c' else v for v in obs.packets))
            assert counts(changed,ctx,view)==[0,0,0]
        try:counts(replace(obs,tick=obs.tick-1),ctx,view)
        except ValueError:pass
        else:raise AssertionError('stale input accepted')
        renamed=replace(obs,flows=tuple(replace(v,contract=replace(v.contract,flow_id={'A':'R','B':'S'}[v.contract.flow_id])) for v in obs.flows),
                        packets=tuple(replace(v,flow_id={'A':'R','B':'S'}[v.flow_id]) for v in obs.packets))
        renamed_ctx=replace(ctx,candidates=tuple(replace(v,flow_id={'A':'R','B':'S'}[v.flow_id]) for v in ctx.candidates))
        renamed_view=safety(model,renamed,renamed_ctx)
        assert encode(model,renamed,renamed_ctx,renamed_view)==encode(model,obs,ctx,view)
        swapped_ctx=replace(ctx,candidates=tuple(reversed(ctx.candidates)))
        swapped_view=safety(model,obs,swapped_ctx)
        original,original_mask=encode(model,obs,ctx,view)
        permuted,permuted_mask=encode(model,obs,swapped_ctx,swapped_view)
        assert permuted==[original[1],original[0],original[2]]
        assert list(permuted_mask)==[original_mask[1],original_mask[0],original_mask[2]]
        analysis=dict(reviewed_states=288,independent_receiver_history_checks=288,width_matched_encoder_checks=288,
            analytic_pair=[64,65],p=str(p),Y=str(y),period=t,delivery_now=d0,delivery_next=d1,end=end,
            same_flow_time_gain=str(same),other_flow_time_gain=str(other),exact_guidance_gap=str(gap),
            mean_pair_unavoidable_regret=str(gap/2),independent_Bernoulli_identity_checks=15,
            controls=['stale_input_rejected','acknowledged_non_candidate_excluded','pending_non_candidate_excluded',
                      'flow_renaming_invariant','candidate_permutation_equivariant'],
            old_information_control_dim=28,relation_input_dim=28,base_policy_parameters=2305,
            proposed_width_matched_policy_parameters=2369,proposed_width_matched_value_parameters=1473,
            encoder_integrated_into_training=False,novelty_certified=False,performance_improvement_verified=False,
            new_network_forwards=0,new_parameter_positions=0,new_opportunity_calls=0,new_environment_rollouts=0,
            G8_original=False,G8_claims_closure=True,seconds=monotonic()-start)
        write_at(OUT,'checks.json',checks);write_at(OUT,'analysis.json',analysis)
        write_at(OUT,'decision.json',dict(passed=True,all_reports_and_encoder_checks_passed=True,
            model_specific_observation_counterexample_verified=True,analysis_novelty_verified=False,
            G8_original=False,new_training_permission=False))
        (OUT/'RESULTS.md').write_text('\n'.join([
            '# 原G8重新推进：公开同流关联的可识别性证据','',
            '**当前压缩输入存在可复核的信息缺口；原G8尚未通过。** 首轮7680开发状态得到2532个精确输入类、56个重复类，未发现最优集合冲突。这不证明充分；追加固定288个有限突发公开状态后，36个原输入类中16类存在冲突，涉及128个状态。两种精确机会实现的288次逐状态对照全部一致。','',
            '干预保持当前候选、公开合同、债务历史与资源不变，仅交换已知但尚未就绪报文c的所属流。c若能够在下一机会恢复A流，则当前服务B流能避免重复恢复同一流；交换c所属流后，最优动作相反。策略原27维候选特征、present、mask与deadline/ID决胜顺序相同，故优化当前网络参数无法补出该信息。','',
            '**下界：** 在预定网格的均匀状态分布下，只依赖该冻结观察的无记忆确定性策略至少64/288次选择非G最优动作，即22.22%；允许同观察随机分布时，期望错误比例下界相同。最小平均结构regret为1439841/10240000≈0.1406094727。它是网格及参考G的下界，不是实际业务错误率或全局最优调度损失。','',
            '追加一个公开的同流非候选计数后，输入类为72，本网格冲突降为0。新增编码器已实现并复核288状态，保留27维原信息和mask；原信息对照同为28维，末列0。5个正反例控制覆盖陈旧输入、已确认和反馈待决排除、流命名不变性及候选排列等变性。编码器尚未接入训练，0冲突不是全域充分性或性能改善。','',
            f'独立ReceiverMonitor重新生成全部288份连续报告，与原手工区间积分逐条相同；公开状态及上下文全部重建一致。例64/65：p={p}、Y={y}、T={t}、d0={d0}、d1={d1}、E={end}。同流当前服务时间收益{same}，另一流收益{other}，G差{gap}≈{float(gap):.10f}。','',
            '在对称候选、已进入不可用状态、候选仅有当前服务机会、同流后继仅有下一服务机会等前提下，严格差为(Y/T²)p²(E−d1)。该式由独立Bernoulli枚举复核，包括p=0、E=d1的退化边界。性质独立于Adam、SLSQP或暖启动，但并未完成文献原创性审定。','',
            '**原G8映射：** 建模部分已有相对当前压缩观察的公开关联增量和必要性反例；相对完整公开状态并无新增信息。方法部分尚无等状态/等预算/独立校准收益比较；分析部分已有模型特定性质，原创性尚未知。因此保持G8_original=false、G8_claims_closure=true。旧失败不改判。','',
            '信息状态与损失界的一般思想已有研究，不能把观察别名的一般下界当新理论：[Subramanian等](https://arxiv.org/abs/2010.08843)。逐步约束政策更新也已有方法：[Achiam等](https://proceedings.mlr.press/v70/achiam17a.html)。教师监督与回报的角色须独立控制：[Czarnecki等](https://proceedings.mlr.press/v89/czarnecki19a.html)。这里只作必要的既有工作核对，不声称完成全面新颖性检索。','',
            '**下一轮：** 先检验新增计数在不同已知机会结构下是否仍有冲突，避免将一个有限计数误当充分状态；再冻结新的开发/独立校准/确认数据。所有方法使用同一28维输入接口、网络、初始化与预算，原信息、真实关联、常数/随机关联分离比较；指导固定权重与可靠性权重分别独立校准。在线动作、oldlogp、优势和价值目标须同轨迹，再开展持续安全纠错与SLA评价。','',
            '288状态已用于开发反例，不作为新独立确认样本；旧认证数据没有重新读取。此次新优化/参考机会标签分别288，网络前向、参数点、求解、训练、实际环境轨迹均0。复核新增机会标签0。历史函数通过仍保持有限证据，不变为原G8通过。',''
        ]),encoding='utf-8')
        verify(entry['bindings'],entry['external']);print(analysis,flush=True)
    except BaseException as exc:write_at(OUT,'failure.json',dict(error=repr(exc)));raise
    finally:seal(OUT,entry)


if __name__=='__main__':main()
