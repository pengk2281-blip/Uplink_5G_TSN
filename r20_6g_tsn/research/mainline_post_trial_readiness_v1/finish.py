from .common import *


def main():
    assert not (OUT/'completion.json').exists()
    assert read(OUT/'review.json')['passed'];check_bindings()
    chain=read(OUT/'evidence_chain.json');con=read(OUT/'contribution_review.json');d=read(OUT/'decision.json');stages=chain['links'][3]['by_checkpoint']
    lines=['# 原研究主线顺序审查结果','',
        '2026-10-08。已按用户“按建议顺序推进”完成整改科学收束、原三项贡献证据缺口核查及实验恢复条件审查。**审查完成，恢复方法开发条件不满足；闭环实验未启动。**','',
        '| 顺序 | 已完成的工作 | 决定 |','|---|---|---|',
        '| 1 | 将原模型→债务→指导→更新→动作→闭环证据接入统一来源链 | 已完成，旧凭证保留 |',
        '| 2 | 对原14条主张和三项既定方向逐项核查证据、对照及反例 | 已完成，原支持等级不升级 |',
        '| 3 | 检查具体候选、非重复因果依据、唯一变更、公平对照与行为准入 | 条件不满足 |',
        '| 4 | 前置通过后的闭环实验 | 未启动 |','',
        '本次新增结果怎样改变理解：',
        f'- 初始九边界的新完整目标全部不升，但有{stages["0"]["regret_increased"]}次原G-regret增加，纠正至零{stages["0"]["corrected_to_zero"]}次。失败不能仅归于margin门槛，也不能全部归于历史Adam状态。',
        f'- checkpoint 3九边界未新增regret恶化，纠正至零{stages["3"]["corrected_to_zero"]}次；新完整目标不升{stages["3"]["proposed_objective_nonincrease"]}/9，全部仍有关键margin下降。margin风险与实际动作错误分别记录。',
        '- 原首步自身方向失配及外部聚合已获得限定归因；本次仅证明直接G代价替换不足，未证明另一种具体改变可修复。BC/B6共有现象不能归为PPO独有。',
        '- 全程归因仍只有18/2160个原边界，其余2142未知；有限推导位移不是历史逐batch保存的更新后参数。计数均非独立traffic样本。','',
        '| 既定创新方向 | 现有支持 | 尚缺的独立验收依据 |','|---|---|---|']
    for row in con['layers']:
        supported='模型实现与来源链' if row['claims'][0]=='M1' else '显式债务、H/O指导机制及有限响应' if row['claims'][0]=='V1' else '原引导PPO、BC/B6框架及有界机制证据'
        lines.append(f'| {row["innovation"]} | {supported} | {row["missing"]} |')
    lines.extend(['','恢复条件审查：',
        '已确认的缺陷是指导目标优化与关键排序/实际动作保持不等价。当前没有第三个具体候选，也没有非重复的修复因果依据、唯一变更协议和已经通过的行为准入。因而不能顺势开始新loss、新更新规则或训练。',
        '本轮检查的是研究前置条件，没有认证方法不可行或所有RL无效。旧位移路线是数值核查未完整通过，严格不可行证书为0；本次静态G指导路线完成全部行为检查但0/18通过。两者科学含义不同。',
        '当前方法继续是原Stage8C4N teacher CE/PPO。新R_static只作为已停止临时试验；B5-R不替换原BC，早期成本surrogate也不与4N结果合并。监督尺度、lambda及entropy差别继续限制RL因果归因。','',
        '已交付：evidence_chain.json为传递链及版本边界；contribution_review.json为原14条主张、实际引用哈希和三层缺口；readiness.json为恢复条件；decision.json为顺序决定。review.json核对原字段和18个汇总，未重复模型数值实验。','',
        '完整性与状态：',
        '继承封存试验的全部旧源/凭证/运行依赖哈希。历史4N N2_tests.json例外保持原登记，不修补，不作为关键主张唯一来源。原贡献矩阵和正式审定均保持。',
        '**G1～G7=true，G8_original=false，G8_claims_closure=true。三项独立原创、Learning/Amortization/Closed-loop Benefit及RL independent necessity仍未认证。** 训练、V3、正式8C-5和held-out开发语义访问继续禁止。',
        '本轮新实验、前向、梯度、环境重放、teacher分数查询、solver、参数更新和checkpoint保存均为0；没有撰写论文正文。已有近邻定位只作来源引用，没有进行新文献原创性认证。','',
        '**此轮顺序审查已收束，不追加同类局部诊断，不选择第三候选，也不将审查完成改记为G8正向通过。** 后续如提出新的主线内方法任务，必须具备具体新依据及单独的有界协议；当前原科学缺口保留。',''])
    with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    check_bindings();write('completion.json',{'sealed':True,'source_review_passed':True,'ordered_review_completed':True,
        'method_development_ready':False,'closed_loop_experiment_started':False,'state':d['state']})
    manifest={p.relative_to(REPO).as_posix():sha(p) for p in sorted(OUT.rglob('*')) if p.is_file()}
    write('evidence_manifest.json',{'files':manifest,'sha256':True,'excludes_self':True})
    print('Ordered readiness review sealed; original G8 false; training false.')


if __name__=='__main__':main()
