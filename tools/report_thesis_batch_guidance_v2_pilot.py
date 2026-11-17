"""Build a readable report from sealed result/audit only; no new executions."""
from pathlib import Path
import json
import numpy as np

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE/'r20_6g_tsn'
OUT = ROOT/'artifacts/thesis_batch_guidance_v2_pilot'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def pct(value):
    return '未知' if value is None else f'{100*value:.4f}'


def table(headers,rows):
    return '\n'.join(['|'+'|'.join(headers)+'|','|'+'|'.join(['---']*len(headers))+'|']+
                      ['|'+'|'.join(map(str,row))+'|' for row in rows])


def run():
    r = read(OUT/'result.json')
    audit = read(OUT/'review/audit.json')
    ref = read(OUT/'reference.json')
    a,b = r['analysis'],r['budget']
    ep = r['final_episode']
    confirmed = r['confirmation_accessed']
    lines = ['# 动作VQ指导v2：公平小试结果与停止记录','',
             '日期：2026-10-17。按[冻结协议](THESIS_BATCH_GUIDANCE_V2_PILOT_PROTOCOL.md)及[执行登记](THESIS_BATCH_GUIDANCE_V2_PILOT_EXECUTION_20261017.md)执行，未更改题目、8UE/10流/48RB/CQF额度2或旧停止。本文只读汇总，不追加实验、训练、确认或局部修补。','',
             f'**运行状态：{r["status"]}；九模型最后完成{ep}回合；确认访问={confirmed}。**',
             ('开发16回合门未通过，按原协议停止。没有运行第17—32回合、没有解封确认；开发观察不冒充确认性结论。'
              if r['status'] == 'STOPPED_STAGE16_GATE' else
              ('最终开发门未通过，确认未解封。' if not confirmed else '已按门控完成固定确认，贡献依原判据分别判断。')),'',
             '## 1. 预算、更新与正确性','',
             f'累计**{b["started"]}次启动、{b["physical_completed"]}次物理完整完成**，包含此前54启动/53完整及1次预期非法拒绝。本轮新增{b["new_started"]}启动/{b["new_physical_completed"]}完整，新增作业错误{b["new_job_errors"]}。累计执行时间{b["elapsed_seconds_including_prior40"]:.2f}秒（{b["elapsed_seconds_including_prior40"]/60:.2f}分钟），已计入既有40秒，低于1500次/7200秒。',
             f'真实Adam更新{b["optimizer_updates"]}次，优化器{b["optimizer_constructions"]}个；固定协议无重试、续跑、回退或挑种子。[只读审计](../artifacts/thesis_batch_guidance_v2_pilot/review/audit.json)通过{audit["checks"]}项记录/权重/协议检查，{audit["checkpoint_count"]}份检查点通过保存载入及哈希核对。',
             '随机键/数据隔离/有限差分/采样/保存前置检查通过；真正第一步Adam在首个正常训练回合逐参数核对，无额外训练路径。旧科学文件、技术源码和冻结协议/配置哈希不变。正确执行不等于优化充分、约束收敛或方法有效。','',
             '[原始结果](../artifacts/thesis_batch_guidance_v2_pilot/result.json)、[停止记录](../artifacts/thesis_batch_guidance_v2_pilot/stop_record.json)、[预算](../artifacts/thesis_batch_guidance_v2_pilot/budget.json)、[执行日志](../artifacts/thesis_batch_guidance_v2_pilot/executions.jsonl)、[实际更新核验](../artifacts/thesis_batch_guidance_v2_pilot/actual_update_gate.json)。','',
             '## 2. 固定采样部署与强控制','',
             f'校准8环境按预登记顺序锁定R={r["locked_rule"]}，校准均值{pct(ref["calibration"][r["locked_rule"]]["P_s"])}%。下表为6开发环境，随机方法每环境两个固定动作流先平均，RL再对三个训练种子等权平均；不是报文合池，也不是贪心。','']
    rows = [[name,pct(v['P_s'])] for name,v in a['development_rule_means'].items()]
    rows += [[arm,pct(v)] for arm,v in a['development_means'].items()]
    rows += [['未训练指导，三种子均值',pct(float(np.mean([x['P_s'] for x in a['initial_guided_development']])) )]]
    lines += [table(['方法','开发P_s，%'],rows),'','## 3. 逐种子质量与学习效率','']
    lines += [table(['种子','臂','开发P_s，%','相对R，pp','十流质量门'],
                    [[x['seed'],x['arm'],pct(x['P_s']),pct(x['quality_vs_rule']['total_delta']),x['quality_vs_rule']['point_pass']]
                     for x in a['development_seed_rows']]),'']
    crossings = a['learning_efficiency']['development_crossings']
    rows = []
    for seed,v in crossings.items():
        row = [seed]
        for arm in ('history','VQ_plain','VQ_guided'):
            item = v[arm]
            row.append(f'>{item["censor_at"]}，右删失' if item['right_censored'] else item['first_episode'])
        rows.append(row)
    lines += [table(['种子','history首次开发合格','plain首次开发合格','guided首次开发合格'],rows),'',
              '学习效率须选定检查点独立确认质量，并在每个种子节省至少30%训练执行；没有合格点标右删失，不伪造无限代价。初始化已达门只属先验收益。',
              f'本次效率贡献认证={a["learning_efficiency"]["saving_claim_pass"]}。'+('确认未运行，不能认证节省比例或把16回合未达标外推到32回合。' if not confirmed else '完整确认判定见原始结果learning_efficiency。'),'',
              '## 4. RL增量、表征与指导分别判断','']
    rows = []
    for name,c in a['development_contrasts'].items():
        rows.append([name,pct(c['effect']),'/'.join(pct(v) for v in c['seed_effects']),
                     f'[{pct(c["leave_one_min"])}, {pct(c["leave_one_max"])}]',c['flow_protection_point']])
    lines += [table(['开发对比','平均差，pp','42/43/44，pp','删单环境差范围，pp','逐流保护'],rows),'',
              '上述删单是同步删除一个环境的全部种子与动作流，仅为开发描述。正差不自动等于学习效率、独立RL业务增量或通过确认。尤其guided−plain包含固定评分处理；guided−初始化和guided−anchor才约束把先验收益归给学习的解释。','',
              f'RL业务独立增量认证={a["business_increment_certified"]}；VQ表征认证={a["VQ_representation_certified"]}。'+('按协议需要的同32回合与确认结果没有执行，相关结论未知/未认证，不能用开发正差替代。' if not confirmed else '各比较及联合调整见原始确认统计。'),'',
              '## 5. 十路业务代价与资源','']
    fids = list(next(iter(a['development_flow_cost'].values()))['delta_vs_rule'])
    rule = a['development_rule_means'][r['locked_rule']]
    rows = []
    for f in fids:
        rows.append([f,pct(rule['flow'][f])]+[pct(a['development_flow_cost'][arm]['mean']['flow'][f]) for arm in ('history','VQ_plain','VQ_guided')]+
                    [pct(a['development_flow_cost']['VQ_guided']['delta_vs_rule'][f])])
    lines += [table(['逻辑流','R，%','history，%','plain，%','guided，%','guided−R，pp'],rows),'',
              '保护逐路判断，不以两组或A/B/E类型平均掩盖单一路径损害；沿用非劣1个百分点研究尺度，不追认旧合同或工业SLA。','']
    rows = [[r['locked_rule'],f'{rule["attempts"]:.3f}',f'{rule["RB_symbols"]:.3f}',f'{rule["report_bytes"]:.1f}']]
    for arm in ('history','VQ_plain','VQ_guided'):
        v = a['development_flow_cost'][arm]['mean']
        rows.append([arm,f'{v["attempts"]:.3f}',f'{v["RB_symbols"]:.3f}',f'{v["report_bytes"]:.1f}'])
    lines += [table(['方法','尝试/环境','RB-symbol/环境','报告B/环境'],rows),'',
              '资源较少但交付更差不能称效率提升。墙钟计算未推进物理时钟，当前仍是离线研究模型，未认证实时部署。','',
              '## 6. 泛化与样本依赖','',
              table(['种子','臂','检查点','固定训练回放，%','开发，%','训练−开发，pp'],
                    [[v['seed'],v['arm'],v['episode'],pct(v['training_replay_P_s']),pct(v['development_P_s']),pct(v['train_minus_development'])]
                     for v in a['generalization']]),'',
              '训练回放仅每种子事前固定两个训练环境、每环境两个动作流，不能估计完整训练分布。'+('训练—确认、开发—确认及确认删单依赖均未知。' if not confirmed else '训练—确认与开发—确认差另见原始generalization字段。'),'',
              '## 7. 研究结论与停止边界','',
              '唯一物理动作、公开动作VQ评分、固定采样及十流约束已进入一次真实学习比较；这比此前纯技术检查多了实际更新和开发证据，但不能据训练已运行就声称有效。',
              ('当前候选触发预登记16回合停止，不追加回合、确认、种子或局部修补。已获得的对照应分别用于判断先验、学习与业务保护；未达到优化上限，既不能证明所有RL无效，也不能推定增加训练会稳定获益。' if ep == 16 else
               '本轮按冻结终点结束；贡献逐项依确认条件判断，不扩预算、不挑替代检查点或启动局部修补。'),
              '题目、旧G8_original=false、G8_claims_closure=true及全部旧停止保持。8UE单剖面的结果不能与原4UE不同资源版本直接归因规模或算法，也不支持海量接入外推。']
    path = ROOT/'docs/THESIS_BATCH_GUIDANCE_V2_PILOT_RESULTS_20261017.md'
    with path.open('x',encoding='utf-8') as stream:
        stream.write('\n'.join(lines)+'\n')
    print(str(path))


if __name__ == '__main__':
    run()
