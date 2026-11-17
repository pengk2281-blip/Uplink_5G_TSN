"""Seal either the data-free design or a separately authorized finite execution."""
import argparse
from collections import Counter
from .common import *


def seal(out,entry):
    files=sorted(p for p in out.rglob('*') if p.is_file())
    write_at(out,'delivery_manifest.json',dict(bindings={**entry['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},
              external=entry['external'],navigation_excluded='CURRENT_DELIVERY.md'))


def design():
    entry=read(DESIGN/'entry.json');verify(entry['bindings'],entry['external'])
    assert not RUN.exists()
    primary=read(DESIGN/'implementation_checks.json');review=read(DESIGN/'review.json')
    assert primary['passed'] and review['passed'] and primary['real_solver_calls']==review['real_solver_calls']==0
    assert not (DESIGN/'implementation_failure.json').exists() and not (DESIGN/'review_failure.json').exists()
    c=settings();d=dict(status='TIMED_FINITE_TRIAL_DESIGN_AND_PREFLIGHT_FROZEN',
        implementation_checks=primary['checks'],independent_checks=review['checks'],
        original_scientific_settings_inherited=True,full_original_certificate_inherited=True,
        registered_future_cells=cells(),real_solver_calls=0,research_checkpoint_reads=0,research_updates=0,
        future_trial_requires_direct_user_instruction=True,old_trial_resumed=False,
        reliable_correction_verified=False,shared_parameter_feasibility='UNKNOWN',
        training_permission=False,window_permission=False,G8_original=False,G8_claims_closure=True,
        Learning_Benefit=False,Amortization_Benefit=False,Closed_loop_Benefit=False,RL_independent_necessity=False,
        historical4N_binding_exception_preserved=True,V3=False,Stage8C5_allowed=False)
    write_at(DESIGN,'decision.json',d)
    lines=['# 原结构指导更新：分段计时有限试验方案','',
        '**可执行方案与无研究数据检查完成并冻结；本轮真实求解未执行。**','',
        '本轮完善原VQ结构指导进入RL有限更新的观察接口。研究问题仍是：相同完整安全合同下，共享参数更新能否带来可认证的安全进展；计时用于定位计算阻断，不是新增RL方法或正向性能成果。','',
        '## 已完成的核对','',
        f"主实现{primary['checks']}项、独立复核{review['checks']}项检查通过。B4/B5/B6与零/非零读出合成样例中，包装前后目标、梯度、约束值、完整导数、缓存计数及参数快照一致。SLSQP和编译后端全部替换为明确的合成假函数，真实求解调用0。主检查12次合成入口/后端，独立检查2次合成后端（含一次注入异常），不得合并为研究试验。",'',
        '后端接收原数组对象，原位模式/迭代输出和返回对象保持。正常返回与异常后临时接口均恢复。另以三次模拟子进程核对内存、solver计时及已过期阶段预算停止。独立事件计算覆盖包含关系、排他时间、未返回后端、部分末行、损坏日志和下降计数；原worker/证书的重定向仅在调用上下文生效。','',
        '## 下一次有界试验的冻结范围','',
        '原18边界顺序checkpoint0/3→B4/B5/B6→seed42/7/19。每边界7680原状态；完整2305policy参数，全部原约束和完整原证书保留。使用已核对的分块组装，没有新增场景、seed、训练数据、架构、loss、reward或critic。','',
        f"直接读取封存配置：SciPy{c['scipy_version']}、SLSQP一次/边界、maxiter{c['maxiter']}、ftol={c['ftol']}、最多{c['max_parameter_evaluations']}不同参数点及{c['max_jacobian_evaluations']}次约束导数。原Adam起点和5%～100%半径范围保持；无自动重试、多起点、solver切换或外部缩步。",'',
        'H/动作/最后机会/重传及解析合法性保护保持。全7680状态greedy结构regret不增，原critical逐状态理想期望风险和二进制权重风险不增，原同batch完整policy损失及B4 value损失分别不增。只有原SAFE_PROGRESS/SAFE_CORRECTION证书可以支持有限方案通过；浮点残差、未决结果或动作无变化均不替代证书。旧pair margin及旧No-Go继续照实记录。','',
        'solver120秒、每边界300秒、执行含准备5400秒、独立复核5400秒、工作集2GiB及输出256MiB保持。日志与数据打包耗时也占预算。完整性/资源/实现异常或超时停止全试验；正常不收敛记录并继续既定顺序，但整体不通过。','',
        '## 计时的意义和限制','',
        '分别记录目标值/梯度、约束值/导数、约束打包/导数打包、编译后端进入/返回和solver总段。父子包含时间不能相加为总耗时；扣除子段后的排他时间及未分类Python时间分别报告。原首起点导数组装0.266/0.172秒是单次观察，不能证明稳定提速或解释原超时。','',
        '若终止时后端未返回，仅报告最后处于后端调用区间（包含记录开销）、已观察时长下界和不完整计数。没有后端内部子程序观测，不能据此宣称数学不可行。0.1秒采样工作集不等于连续精确峰值。日志写入失败停止，无静默降级。','',
        '## 执行入口与正式状态','',
        '当前目录为design-only封存。未来真实试验必须使用独立结果目录，登记直接人类工作指令及本设计manifest哈希；不续跑、覆写或修补旧120秒停止结果。入口先拒绝缺失授权记录，设计检查通过本身不提供执行授权。','',
        '有限入口：`python -m r20_6g_tsn.research.mainline_behavior_repair_timed_trial_v1.run execute --user-authorization <直接工作指令原文>`。之后只读数值/事件复核用同模块`review`，试验封存用`finalize --trial`；不自动执行任何入口。','',
        f"父{entry['parent_count']}项绑定及外部依赖保持，所有新源文件在entry冻结，交付包含配置、协议、主检查、独立复核和decision。历史4N N2_tests绑定例外保留，不宣称所有历史记录一致。",'',
        '**可靠纠错、共享参数可行性和完整求解成本仍未知。** G8_original=false、G8_claims_closure=true；Learning/Amortization/Closed-loop Benefit及RL独立必要性仍false。训练、40位置窗口、V3、正式8C-5及认证开发访问关闭。','',
        '只读验证：`python -m r20_6g_tsn.research.mainline_behavior_repair_timed_trial_v1.finalize --verify`。','']
    with (DESIGN/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    seal(DESIGN,entry)
    assert sum(p.stat().st_size for p in DESIGN.rglob('*') if p.is_file())<=read(PLAN)['preflight_output_bytes']
    print(dict(status=d['status'],checks=primary['checks']+review['checks'],bindings=len(read(DESIGN/'delivery_manifest.json')['bindings']),real_solver_calls=0))


def trial():
    entry=read(RUN/'entry.json');verify(entry['bindings'],entry['external'])
    e=read(RUN/'execution.json');r=read(RUN/'review.json');t=read(RUN/'telemetry_review.json');s=read(RUN/'review_supervision.json')
    assert r['passed'] and t['passed'] and s['exit_code']==0 and not s['stop_reason']
    results=[read(RUN/'cells'/f'{cell}.json') for cell in e['completed']]
    statuses=Counter(v['status'] for v in results)
    passed=e['complete'] and not e['stop_reason'] and all(v['status'] in ['SAFE_PROGRESS','SAFE_CORRECTION'] for v in results)
    status='FINITE_CERTIFICATE_PASSED_TRAINING_CLOSED' if passed else 'FINITE_TRIAL_INCOMPLETE_STOPPED' if not e['complete'] else 'FINITE_CERTIFICATE_NOT_PASSED'
    d=dict(status=status,completed=len(results),expected=18,stop_reason=e['stop_reason'],statuses=dict(statuses),
        finite_only=True,scientific_attempts=1,automatic_retries=0,old_attempt_resumed=False,
        conditional_SLA_or_RL_necessity_proved=False,training_permission=False,window_permission=False,
        G8_original=False,G8_claims_closure=True,Learning_Benefit=False,Amortization_Benefit=False,
        Closed_loop_Benefit=False,RL_independent_necessity=False,V3=False,Stage8C5_allowed=False)
    write_at(RUN,'decision.json',d)
    lines=['# 分段计时有限求解结果','',f"**{status}：完整边界{len(results)}/18。**",'',
        '这是一次单独授权的原有限更新接口审查，不是训练。旧120秒停止、所有旧No-Go和历史4N绑定例外保留。', '',
        f"停止原因：{e['stop_reason']}。状态分布：{dict(statuses)}。局部不收敛/超时不是全局数学不可行证明。",'',
        '|边界|结果|solver观察（秒）|后端已返回调用|','|---|---|---:|---:|']
    for v in results:
        timing=read(RUN/'timing'/f"{v['cell']}.json")
        lines.append(f"|{v['cell']}|{v['status']}|{timing['completed'].get('solver',{}).get('inclusive_seconds',0):.6f}|{timing['completed'].get('slsqp_backend',{}).get('calls',0)}|")
    for cell in cells():
        p=RUN/'supervision'/f'{cell}.json'
        if not p.exists():continue
        supervision=read(p)
        lines+=['',f"{cell}：墙钟{supervision['seconds']:.3f}秒，采样最大工作集{supervision['sampled_peak_working_set_bytes']/2**20:.2f}MiB，停止原因{supervision['stop_reason']}。"]
        if cell not in e['completed']:
            phase=supervision.get('last_phase')
            lines+=['',f"未完成阶段原记录：{phase}。未返回后端区间包含记录开销，仅提供观察下界；不能指认后端内部子程序或把未完成计数当作零。"]
    lines+=['','完整嵌套阶段记录见telemetry与timing，独立重算见telemetry_review.json。包含时间不能相加；未分类Python编排、状态记录和监督开销须与墙钟分别理解。','',
        '原policy/value、优化器、RNG和源文件完整性及逐状态有限风险由原独立证书核对，数值未决拒绝。只有全18SAFE_PROGRESS/CORRECTION可判有限方案通过；局部进展不能变成闭环SLA或RL独有增益。','',
        '**G8_original=false；训练、40位置窗口、V3与正式8C-5关闭。** 后续只能依据本次证据判断同一修复是否可继续；不追加预算、重试或开放搜索。','']
    with (RUN/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    seal(RUN,entry)
    assert sum(p.stat().st_size for p in RUN.rglob('*') if p.is_file())<=settings()['output_bytes']
    print(d)


def verify_only(out):
    m=read(out/'delivery_manifest.json');verify(m['bindings'],m['external'])
    print(dict(read_only=True,bindings=len(m['bindings']),mismatches=0,status=read(out/'decision.json')['status'],G8_original=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');p.add_argument('--trial',action='store_true');a=p.parse_args()
    if a.verify:verify_only(RUN if a.trial else DESIGN)
    elif a.trial:trial()
    else:design()
