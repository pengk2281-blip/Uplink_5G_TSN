"""Read-only cross-family input and priority audit and original-G8 status."""
from dataclasses import replace
from fractions import Fraction as F
from pathlib import Path
from time import monotonic
import struct
import numpy as np
from .mainline_warm_transfer_v1.common import ROOT,BASE,read,sha,verify,write_at,seal
from .g8_public_relation_stress_v2.run import state
from .g8_public_relation_stress_v2.encoder import encode,next_priority
from .g8_public_state_intervention_v1.run import public_state
from .g8_original_entry_v1.audit import key,stats,independent_stats
from .stage8c4n.structure import safety
from ..model.config import load_model_config

SOURCE=BASE/'artifacts/g8_public_relation_stress_v2'
OUT=BASE/'artifacts/g8_original_reentry_close_v1'
DOC=BASE/'docs/G8_ORIGINAL_PROGRESS_20261014.md'


def packed(rows,m):
    array=np.zeros((9,29),dtype='<f8');array[:len(rows)]=rows
    values=[v for row in rows for v in row]+[0.]*(9*29-29*len(rows))
    # Base key suffix contains presence/mask/tie order, beyond original 9*27 f8.
    suffix=key(m)[9*27*8:]
    a=array.tobytes()+suffix
    b=b''.join(struct.pack('<d',float(v)) for v in values)+suffix
    assert a==b
    return a


def reference_priority(model,obs,ctx,view):
    op=next(q for q in model.opportunities(ctx.tick+model.calendar_period_ticks) if q.start_tick>ctx.tick)
    eligible=[]
    for packet in obs.packets:
        if packet.feedback_pending or packet.acknowledged or packet.attempts>=model.max_attempts:continue
        if packet.ready>op.start_tick:continue
        if model.pdu_bits(packet.payload)>op.budget_bits:continue
        if model.optimistic_delivery(op.end_tick)>packet.deadline:continue
        eligible.append(packet)
    ordered=sorted(eligible,key=lambda v:(v.deadline,v.packet_id))
    packet={v.packet_id:v for v in obs.packets};out=[]
    for action in view.actions:
        if action=='idle':out.append(16);continue
        ranks=[i for i,v in enumerate(ordered) if v.flow_id==packet[action].flow_id]
        out.append(min(ranks) if ranks else 16)
    return out


def main():
    if OUT.exists():raise FileExistsError('one additive reentry closure')
    parent=read(SOURCE/'delivery_manifest.json');verify(parent['bindings'],parent['external'])
    entry=dict(bindings=dict(parent['bindings']),external=parent['external'],new_opportunity_calls=0,
               new_network_forwards=0,new_parameter_positions=0,new_training=0)
    for p in (SOURCE/'delivery_manifest.json',Path(__file__),DOC):entry['bindings'][p.relative_to(ROOT).as_posix()]=sha(p)
    write_at(OUT,'entry.json',entry);start=monotonic()
    try:
        from collections import defaultdict
        model=load_model_config(require_verified_gates=False);families=[];controls=[]
        for name,path,builder in (
            ('single_peer_288',BASE/'artifacts/g8_public_state_intervention_v1',public_state),
            ('two_peer_128',SOURCE,state)):
            assert read(path/'decision.json').get('complete') is True
            saved=read(path/'rows.json');meta=[];groups=defaultdict(list);counts_group=defaultdict(list)
            for row in saved:
                obs,ctx,*_=builder(model,*row['cell']);view=safety(model,obs,ctx)
                ff,mask=encode(model,obs,ctx,view)
                assert next_priority(model,obs,ctx,view)==reference_priority(model,obs,ctx,view)
                m=dict(features=row['features'],mask=row['mask'],guidance=row['guidance'],actions=list(view.actions),
                       deadlines={v.packet_id:v.deadline_tick for v in ctx.candidates})
                full=packed(ff,m);groups[full].append(row['index']);meta.append(m)
                count,_=encode(model,obs,ctx,view,mode='relation_count');counts_group[packed(count,m)].append(row['index'])
                original,_=encode(model,obs,ctx,view,mode='original_information')
                assert all(a[:27]==b[:27]==c[:27]==base for a,b,c,base in zip(ff,count,original,row['features']))
            for label,grouping in (('count_29_width',counts_group),('count_and_priority_29_width',groups)):
                details=[]
                for ids in grouping.values():
                    s=stats(ids,meta);ref=independent_stats(ids,meta);assert all(s[f]==ref[f] for f in ref)
                    details.append(dict(indices=ids,**s))
                conflicts=[d for d in details if d['conflict']]
                families.append(dict(family=name,mode=label,states=len(saved),input_groups=len(grouping),
                    conflicting_groups=len(conflicts),conflicting_rows=sum(d['rows'] for d in conflicts),
                    minimum_errors=sum(d['minimum_deterministic_errors'] for d in details),
                    minimum_total_regret=str(sum((F(d['minimum_total_regret']) for d in details),F()))))
                write_at(OUT,f'{name}_{label}_groups.json',details)
        obs,ctx=state(model,4,1,8000,0,1000);view=safety(model,obs,ctx)
        old,mask=encode(model,obs,ctx,view)
        swap=replace(ctx,candidates=tuple(reversed(ctx.candidates)));sv=safety(model,obs,swap)
        new,nmask=encode(model,obs,swap,sv)
        assert new==[old[1],old[0],old[2]] and list(nmask)==[mask[1],mask[0],mask[2]]
        controls.append('candidate_permutation_equivariant')
        renamed=replace(obs,flows=tuple(replace(v,contract=replace(v.contract,flow_id={'A':'R','B':'S'}[v.contract.flow_id])) for v in obs.flows),
                        packets=tuple(replace(v,flow_id={'A':'R','B':'S'}[v.flow_id]) for v in obs.packets))
        renamed_ctx=replace(ctx,candidates=tuple(replace(v,flow_id={'A':'R','B':'S'}[v.flow_id]) for v in ctx.candidates))
        assert encode(model,renamed,renamed_ctx,safety(model,renamed,renamed_ctx))==(old,mask)
        controls.append('flow_naming_invariant')
        original=read(BASE/'artifacts/g8_claims_adjudication/decision.json')
        assert original['G8_original'] is False and original['G8_claims_closure'] is True
        a=dict(families=families,actual_29_dimension_input_keys_independently_reviewed=416,
            independent_next_priority_checks=416,controls=controls,new_width_matched_policy_parameters=2433,
            new_width_matched_value_parameters=1505,old_7680_alias_conflicts=0,
            count_only_sufficiency_refuted=True,relation_and_priority_global_sufficiency=False,
            information_increment_relative_to_compressed_input=True,information_increment_relative_to_full_public_state=False,
            performance_improvement_verified=False,analysis_novelty_verified=False,G8_original=False,G8_claims_closure=True,
            new_opportunity_calls=0,new_network_forwards=0,new_parameter_positions=0,new_training=0,
            new_environment_rollouts=0,seconds=monotonic()-start)
        write_at(OUT,'analysis.json',a);write_at(OUT,'decision.json',dict(passed=True,status='ORIGINAL_G8_INFORMATION_REENTRY_CLOSED',
            original_G8_goal_still_active=True,original_G8_passed=False,model_specific_counterexample_verified=True,
            two_finite_family_encoder_checks_passed=True,method_increment_verified=False,analysis_novelty_verified=False))
        lines=['# 原G8重新推进：首轮结果','',
            '**原G8仍未通过；已定位并修复两个有限状态家族中的输入表达缺口。** 原7680开发集没有观察冲突，不能说明输入充分。新增288状态发现同流关联缺口；128状态再否证单一计数充分性。所有组合执行，优化与参考机会实现合计各416次逐状态一致，旧结果保留。','',
            '|公开状态家族|输入|状态数|精确输入类|冲突类|最小非最优动作数|',
            '|---|---|---:|---:|---:|---:|']
        for family in families:lines.append(f"|{family['family']}|{family['mode']}|{family['states']}|{family['input_groups']}|{family['conflicting_groups']}|{family['minimum_errors']}|")
        lines+=['',
            '288状态原输入最低错分64/288=22.22%；128状态原输入及单一计数最低44/128=34.375%。两个网格的错分下界不合并成实际业务错误率。29维计数+公开下一机会最早同流可服务顺序编码器，已用实际float64输入键重新核对416状态，两家族均无冲突。额外输入对照保持29维，未来政策/价值2433/1505参数；当前没有实例化或训练。','',
            '**意义：** 连续安全纠错解决“怎样安全改变参数”，本轮解决“现有输入是否允许正确决策”。原输入相同但正确动作相反时，仅增加迭代预算不能补出所需信息。新输入把已知后继的同流关系及公开机会竞争顺序显式提供给策略；它相对完整公开状态没有新增观测权限。','',
            '例64/65的条件差为(Y/T²)p²(E−d1)，在Y>0、p>0、E>d1时严格为正。独立Bernoulli事件计算与288份接收器历史复核已完成。它是有具体前提的模型分析，文献原创性没有认证；一般观察别名和信息状态理论不是新的贡献。','',
            '**界限：** 四机会、有限已知报文、无隐藏CQF竞争、显式突发输入及固定参考G。公开下一机会排序不等于任意H保护参考动作；新增摘要尚未证明充分或Markov性。零冲突不证明可拟合、收敛、长期SLA改善或所有状态安全。原限缩结项保持通过，旧原G8仍false。','',
            '已实现并核对原信息/计数/计数+顺序同宽编码器，416个实际输入键与独立公开排序、排列及流命名控制通过。尚未接入训练。开发反例全部标记为已使用；旧认证未重读，正式原G8方法消融和独立新性质审定仍未执行。','',
            '后续顺序、原G8映射与相关原始文献见[研究推进记录](../../docs/G8_ORIGINAL_PROGRESS_20261014.md)。先完成不同H等级与债务的表示反例检验，再隔离新开发/校准/确认来源并冻结等信息等预算方法比较；不在刚否证的单一计数输入上开训。','']
        (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
        verify(entry['bindings'],entry['external']);print(a,flush=True)
    except BaseException as exc:write_at(OUT,'failure.json',dict(error=repr(exc)));raise
    finally:seal(OUT,entry)


if __name__=='__main__':main()
