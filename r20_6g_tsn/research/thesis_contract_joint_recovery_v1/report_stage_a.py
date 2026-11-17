"""One-shot JSON-only delivery after Stage A stops. No learner imports or execution."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import statistics as S
import tempfile
import time

ROOT=Path(__file__).resolve().parents[3]
ART=ROOT/'r20_6g_tsn/artifacts/thesis_contract_joint_recovery_v1_stage_a'
DOC=ROOT/'r20_6g_tsn/docs/THESIS_CONTRACT_JOINT_RECOVERY_V1_STAGE_A_FINDINGS_20261018.md'
WORK=ROOT/'r20_6g_tsn/docs/THESIS_TITLE_AND_CONTRIBUTION_WORKPLAN_20261007.md'


def read(p):return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None
def rows(p):return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines()] if p.exists() else []


def write(path,text):
    fd,name=tempfile.mkstemp(prefix=path.name+'.',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'w',encoding='utf-8',newline='\n') as out:out.write(text);out.flush();os.fsync(out.fileno())
        os.replace(name,path)
        if path.read_text(encoding='utf-8')!=text:raise RuntimeError('report readback differs')
    finally:
        if os.path.exists(name):os.unlink(name)


def aggregate(rr,ref,ref_p):
    ps=S.mean(r['P_s'] for r in rr)
    flow={f:S.mean(r['per_flow'][f] for r in rr if r['per_flow'][f] is not None)
          if any(r['per_flow'][f] is not None for r in rr) else None for f in ref}
    n=sum(v is not None and v>=ref[f]-.01 for f,v in flow.items())
    return {'P_s':ps,'per_flow':flow,'flow_pass_count':n,'qualified':ps>=ref_p-.005 and n==10}


def main(wait=False):
    if wait:
        print(json.dumps({'report_waiter_pid':os.getpid(),'mode':'JSON-only; no Stage B or learner imports'},ensure_ascii=False),flush=True)
        end=time.monotonic()+3900
        while not (ART/'stop_record.json').exists() and time.monotonic()<end:time.sleep(30)
    stop=read(ART/'stop_record.json')
    if stop is None:raise RuntimeError('no authoritative stop record; cannot claim completion or close accounting')
    freeze=read(ART/'freeze.json');analysis=read(ART/'analysis.json');tech=read(ART/'technical_gate.json');fair=read(ART/'fairness_gate.json')
    rr=rows(ART/'results.jsonl');updates=rows(ART/'updates.jsonl');ref=freeze['reference']['per_flow'];ref_p=freeze['reference']['P_s']
    old=freeze['old_budget'];new=stop['new_stage'];total=stop['budget']
    complete=stop['status']=='completed_stage_A_stopped_no_B'
    actual=Counter((r['purpose'],r['method']) for r in rr)
    expected={('technical','D'):2,('technical','P'):1,('technical','H'):1,
              **{('calibration',m):16 for m in ('D','P','H')},
              **{('control_dev',m):8 for m in ('D','P','H')},('initial_dev','B0'):48}
    if complete and (dict(actual)!=expected or len(rr)!=124 or len(updates)!=1536):
        raise RuntimeError('completed task grid or real update count differs')
    grid={'status':stop['status'],'completed_grid_verified':complete,'completed_rows':len(rr),
          'expected_rows':124,'actual_update_rows':len(updates),'old_source_changes':stop['source_changes'],
          'stage_B_started':stop['stage_B_started'],'confirmation_unsealed':stop['confirmation_unsealed']}
    write(ART/'delivery_check.json',json.dumps(grid,ensure_ascii=False,indent=2))
    result={}
    cached=read(ROOT/'r20_6g_tsn/artifacts/thesis_message_service_v1_eval_complete_v1/state.json')
    for name,control in (('C0','completion_marginal'),('P0','short_planner')):
        cr=[r for r in cached['records'] if r['purpose']=='reference_development' and r['control']==control]
        result[name]=aggregate(cr,ref,ref_p)
    for m in ('D','P','H'):
        cr=[r for r in rr if r['purpose']=='control_dev' and r['method']==m]
        if len(cr)==8:result[m]=aggregate(cr,ref,ref_p)
    for seed in (19,43,67):
        cr=[r for r in rr if r['purpose']=='initial_dev' and r['seed']==seed]
        if len(cr)==16:result[f'B0/{seed}']=aggregate(cr,ref,ref_p)
    admission=stop.get('stage_B_admission')
    status='完成后按协议停止' if complete else '未完整完成，保持停止'
    L=['# 合同感知联合恢复v1：阶段A结果与停止','',
       f"2026-10-18。**{status}**。程序状态`{stop['status']}`，本轮仅技术、三个强控制、共同预训练与初始化；S/R/RV继续学习0，确认未解封。题目和旧停止保持。",'',
       '## 1. 冻结协议及完成范围','',
       '依据[阶段A执行协议](THESIS_CONTRACT_JOINT_RECOVERY_V1_STAGE_A_PROTOCOL_20261018.md)及[定稿设计](THESIS_CONTRACT_JOINT_RECOVERY_V1_DESIGN_20261018.md)。预算在技术执行前冻结，未改物理业务、合法动作、原总体/十流边界、采样温度或公开权限。报告由只读JSON汇总程序在权威停止记录出现后生成，不运行环境、网络、教师或优化器。','',
       '|任务|已完成|计划|','|---|---:|---:|']
    for label,keys,planned in (('技术',[('technical',m) for m in ('D','P','H')],4),
            ('H/D/P校准',[('calibration',m) for m in ('H','D','P')],48),
            ('H/D/P开发',[('control_dev',m) for m in ('H','D','P')],24),
            ('B0初始化开发',[('initial_dev','B0')],48)):
        L.append(f"|{label}|{sum(actual[k] for k in keys)}|{planned}|")
    L+=['',f"剩余计划任务{stop['remaining_stage_A_tasks']}；错误为`{stop['error']}`。未完成时，缺项标未知，不用已完成组替代完整比较。",'',
        '## 2. 预算与历史成本','',
        '|项目|本阶段新增|历史＋本阶段|','|---|---:|---:|',
        f"|启动|{new['starts']} / 140|{total['starts']}（旧{old['starts']}）|",
        f"|完整执行|{new['completed']}|{total['completed']}|",
        f"|失败|{new['failed']}|{total['failed']}|",
        f"|程序墙钟|{new['compute_seconds']:.6f}秒 / 3600|{total['compute_seconds']/60:.6f}分钟（旧{old['compute_seconds']/60:.6f}）|",
        f"|共同真实Adam更新|{new['common_updates']} / 1536|{total['training_updates']}|",
        f"|优化器构造|{new['optimizer_constructions']}|{total['optimizer_constructions']}|",'',
        f"预算边界通过：{stop['bounds_met']}；本研究740次/150分钟余量为{stop['new_phase_remaining_starts']}次、{stop['new_phase_remaining_seconds']/60:.6f}分钟，不是自动使用许可。程序计时含导入、模型、训练、持久化与分析，不含软件编写和停止后的只读文档整理。",'',
        '## 3. 技术、公平性与VQ通道','',
        f"技术完整核验：{'通过' if tech and tech.get('passed') else '未全部完成/未知'}；三臂完整状态分叉：{'通过' if fair and fair.get('passed') else '未完成/未知'}。",
        f"新冻结来源变动：{stop['source_changes']}；旧停止不变：{stop['old_stops_unchanged']}。",'']
    if fair:
        L+=['三个种子的S/R/RV各从其512步B0完整模型/Adam/RNG/游标独立分叉，参数与Adam矩存储不共享，Z均全1、继续步数0。所有组history＋十维Z输入及网络容量、tau1采样、完整合法动作一致；S/RV用q_Z，R用同模型展开的q_0，差异仅为动作评分的合同权重。当前只核验分叉与定义，没有验证三臂后续训练表现。','']
    first=[r['first_step_formula_error'] for r in updates if r.get('first_step_formula_error') is not None]
    if first:L += [f"已发生的共同预训练首次真实Adam公式最大误差{max(first):.4g}；真实更新数见上表，不以参数构造或仅前向冒充更新。",'']
    ch=analysis.get('channel') if analysis else None
    if ch:
        L += [f"共同H前8条训练数据共{ch['states']}决策，其中公开冲突根{ch['conflict_roots']}；q_Z/q_0归一化动作对权重不同的根{ch['different_rank_weights']}，最大L1差{ch['max_rank_weight_L1']:.8g}。这证明指导处理不是相同辅助的重命名，不能证明方向正确或业务收益。",'']
    else:L += ['完整共同数据通道分析未完成，不能以部分根的变化替代正式非平凡门。','']
    L += ['## 4. 强控制与初始化业务','',
          '以下仅列完整8环境的控制或完整16项的B0种子。C0/P0为原冻结开发结果复用，非本轮新执行；开发已被反复使用，不是独立确认。','',
          '|方法|总体按期率%|通过流数/10|联合资格|','|---|---:|---:|---|']
    for m,v in result.items():L.append(f"|{m}|{v['P_s']*100:.5f}|{v['flow_pass_count']}|{'通过' if v['qualified'] else '未通过'}|")
    L += ['', '|流|原最低边界%|'+'|'.join(result)+'|', '|---|---:|'+'---:|'*len(result)]
    for f,refvalue in ref.items():
        L.append('|'+f+f'|{(refvalue-.01)*100:.5f}|'+'|'.join('未知' if v['per_flow'][f] is None else f"{v['per_flow'][f]*100:.5f}" for v in result.values())+'|')
    L += ['', '强控制校准末态Z见control_states.json，开发冻结Z不更新。初始化是否达标单独报告，不作为学习准入的循环条件。此阶段未执行S/R/RV继续学习，所以RL独立增量、VQ业务增量、学习效率、最终权重训练子集—开发差距及最终单样本依赖仍未知；不得把B0成绩写成三臂结果。','',
          '## 5. 阶段B成本准入与停止','']
    if admission:
        L += [f"技术={admission['technical_passed']}，公平性={admission['fairness_passed']}，通道非平凡={admission['channel_nontrivial']}，成本准入={admission['cost_admission']}。",
              f"阶段B估计（已含20%余量）{admission['stage_B_seconds_estimate_with_20pct_margin']/60:.4f}分钟，对比90分钟硬限；H最大完整标签{admission['representative_max_q_seconds']:.6f}秒，B0最大完整评价{admission['representative_max_network_seconds']:.6f}秒，学生动作数放大因子{admission['student_action_count_factor']:.4f}，整批状态放大因子{admission['full_update_batch_state_factor']:.4f}。",
              f"研究准入结论：{'具备另行开展阶段B的条件' if admission['research_admission'] else '当前不具备阶段B准入'}。这不是执行授权；程序未启动阶段B。预测来自有限H/B0，学生未来状态可能更贵，硬限仍需独立遵守。",'']
    else:L += ['阶段A未完整完成，成本及整体准入未知；不得因未测而判为RL无空间，也不得自动续跑。','']
    L += ['本轮结束后停止，不因起点分数、VQ分数变化或剩余额度追加训练；若成本门失败，只能说明当前设计在既定计算范围未获准入，不冒称算法无效。若后续继续，须用户另行授权，保持本版及旧证据封存。','',
          '凭证：[冻结](../artifacts/thesis_contract_joint_recovery_v1_stage_a/freeze.json)、[逐执行结果](../artifacts/thesis_contract_joint_recovery_v1_stage_a/results.jsonl)、[技术门](../artifacts/thesis_contract_joint_recovery_v1_stage_a/technical_gate.json)、[三臂公平门](../artifacts/thesis_contract_joint_recovery_v1_stage_a/fairness_gate.json)、[成本准入](../artifacts/thesis_contract_joint_recovery_v1_stage_a/stage_B_admission.json)、[分析](../artifacts/thesis_contract_joint_recovery_v1_stage_a/analysis.json)、[权威停止/预算](../artifacts/thesis_contract_joint_recovery_v1_stage_a/stop_record.json)。未生成的门文件代表未完成，不用占位结果代替。','']
    write(DOC,'\n'.join(L))
    section='## 46. 合同联合恢复阶段A执行与停止'
    work=WORK.read_text(encoding='utf-8')
    if section not in work:
        note=f"\n\n{section}\n\n2026-10-18，按用户授权隔离执行阶段A，结果见[完整报告](THESIS_CONTRACT_JOINT_RECOVERY_V1_STAGE_A_FINDINGS_20261018.md)。状态{stop['status']}；新增{new['starts']}启动/{new['completed']}完整/{new['failed']}失败、{new['compute_seconds']/60:.6f}分钟，真实共同更新{new['common_updates']}。累计{total['starts']}启动、{total['compute_seconds']/60:.6f}分钟，旧成本保留；阶段A预算通过={stop['bounds_met']}。剩余计划{stop['remaining_stage_A_tasks']}项，技术/公平/通道/成本分别以原始门为准，不将缺项当成算法无效。\n\n"
        if admission:note+=f"阶段B含20%余量的成本估计{admission['stage_B_seconds_estimate_with_20pct_margin']/60:.4f}分钟，研究准入={admission['research_admission']}；即使通过也未获本轮执行授权。"
        else:note+='阶段B整体准入尚未闭合。'
        note+='三臂继续学习0、确认封存、题目和旧停止保持，不自动续跑、扩预算或局部修补。初始化/强控制不代替RL/VQ独立增量；本轮未写论文正文。\n'
        write(WORK,work+note)
    print(json.dumps({'report':str(DOC),'status':stop['status'],'research_admission':None if admission is None else admission['research_admission']},ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--wait',action='store_true');main(parser.parse_args().wait)
