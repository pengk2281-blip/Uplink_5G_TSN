from unittest.mock import patch
from .common import *
from . import finalize_base as inherited

def supplement(out,e):
    s=read(out/'signed_review.json');g=read(out/'guard_review.json');assert s['passed'] and g['passed']
    d=read(out/'decision.json');ex=read(out/'execution.json')
    lines=['# 完整缓存原生序列化：原18边界有限验证','',
        f"**{d['status']}；完成{d['completed']}/18，SAFE_CORRECTION={d['finite_correction_cells']}，可靠纠错={d['reliable_correction_verified']}。**",'',
        '新增变化为已封存完整有符号缓存的原生序列化；父JSON稳定指数复用、ABI保护完整容量writer、一次准备期builtin摘要对照及受保护零尾部后端保持，原网络、VQ/H/O、CE/PPO/BC/B6、Adam、loss/reward/critic不变。原旧完整代理、有符号完整风险及实际存储的理想/二进制/greedy、范数/目标门槛不改。固定表及up(20*ftol)保持。按原顺序、原120/300/5400秒、2GiB/256MiB预算独立登记一次，重试0。','',
        '|边界|raw success|旧完整门槛|有符号门槛|实际证书结果|','|---|---|---|---|---|']
    for row in s['cells']:
        if row['completed']:
            c=read(out/'cells'/f"{row['cell']}.json");sg=c['signed_risk_screen']
            lines.append(f"|{row['cell']}|{c['solver']['raw_solver']['success']}|{row['full_proxy_status']}|{sg['status'] if sg else '未运行'}|{c['status']}|")
    lines.extend(['','## 实际纠错与保持',''])
    for cell in ex['completed']:
        c=read(out/'cells'/f'{cell}.json')
        if c['finite'] is None:continue
        f=c['finite'];n=f['counts']
        lines.extend([f"{cell}：7680条实际stored比较，纠错{n['corrected']}、greedy退化{n['greedy_regression']}、关键理想期望/高风险增加{n['expected_increase']}/{n['high_increase']}、二进制增加{n['binary_expected_increase']}/{n['binary_high_increase']}、未决{n['unresolved']}、margin下降{n['margin_declines']}；范数安全={f['norm_safe']}、policy/value目标安全={f['objectives_safe']}，H/mask/最后机会/重传违规{n['H_errors']}/{n['mask_errors']}/{n['last_errors']}/{n['retry_errors']}。",''])
    lines.extend(['','## 真实资格覆盖与停止边界','',
        '|边界|已返回后端调用|未返回调用|已返回QR次数|资格通过|矩阵回退|环境回退|快速列应用|','|---|---:|---:|---:|---:|---:|---:|---:|'])
    for row in g['cells']:
        v=row['returned_counter_delta'];lines.append(f"|{row['cell']}|{row['returned_native_calls']}|{row['pending_native_calls']}|{v['qr_calls']}|{v['eligible']}|{v['reject_matrix']}|{v['reject_environment']}|{v['fast_columns']}|")
    lines.extend(['','资格和增量仅覆盖已返回调用；未返回调用内部UNKNOWN，分母零为N/A。完整计数与逐次快照独立配对核对，生产浮点环境改变/计数复位均0。此观察不证明跨次稳定提速，也不能仅由调用次数指认原生内部成本。',''])
    stop=read(out/'stop_arithmetic.json')
    for row in stop['cells']:
        if row['completed']:continue
        n=row['last_counts']
        lines.extend([f"{row['cell']}停止：{row['stop_reason']}，solver观察{row['solver_observed_seconds']}秒、cell{row['execution_seconds']:.3f}秒；最后完整参数/J计数{n.get('parameter_evaluations')}/{n.get('jacobian_evaluations')}，仅为下界。没有最终候选，停止后live恢复UNKNOWN。未完成边界不补齐。",''])
    lines.extend([f"执行含准备{ex['seconds']:.3f}秒，停止原因{ex['stop_reason']}。已完成{len(ex['completed'])}/18，未完成{18-len(ex['completed'])}。缓存风险行{s['full_cache_risk_rows']}条由封存独立实现重算，固定表和Fraction内部差分复核。实际研究J未另做全列自动微分；合成2305列证据继承，原梯度/Adam moments按既有归因bundle核对，共享Decimal.exp和复用原证书实现如实披露。",'',
        '全部18点SAFE_CORRECTION才支持本固定状态范围的可靠纠错。局部通过不扩展为全范围；有限静态G风险不是长期最优值，也不是连续更新后的行为保持或闭环SLA。原4N四项收益与RL独立必要性仍false，历史4N绑定例外、E5-A1训练禁止和全部旧No-Go保持。', '',
        '**本独立登记关闭。无Learner.update、Adam.step、live提交或扰动checkpoint，无环境重放、新O查询或held-out语义开发读取。不恢复旧停止登记、不重试/续跑/增预算/改余量。G8_original=false、G8_claims_closure=true，训练/40位置窗口、8C-5/V3保持关闭。**',''])
    with (out/'CACHE_MARSHAL_RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    mr=read(out/'marshal_review.json');assert mr['passed']
    note=['\n## 完整绑定实际接入复核\n',
        '各已启动边界的17项ABI、原生方法来源、固定128MiB容量及原完整SHA摘要合同均核对。每个准备阶段只有一次独立builtin完整摘要对照，并在solver开始前成功返回；无额外前向/J或新参数点。完成边界的控制摘要与source_basis相同，完整序列化次数等于二进制检查次数，不复用旧摘要。停止边界只有成功事件证据，关闭后的控制记录未知。\n',
        '新完整缓存适配器及本次入口检查继承/执行边界明确披露。父固定合成降幅32.01%/41.77%不代表真实总求解比例。预分配临时峰值128MiB、可能提前OOM的限制保持；原2GiB预算不增加。真实研究J未另做全列独立微分，实际证书与原完整风险审查保持。\n',
        '本次新登记关闭；学习、摊销、闭环收益与RL独立必要性未由此建立。']
    with (out/'CACHE_MARSHAL_RESULTS.md').open('a',encoding='utf-8') as f:f.write('\n'.join(note))
    er=read(out/'exp_review.json');assert er['passed']
    note=['\n## 同参指数复用实际接入\n',
        '所有已启动边界完整指数计划与源码核对；memo只在当前状态当前评价局部存在。完成边界的评价数等于原signed_value_calls，状态数等于原coefficient_states，requests=calls+hits。停止后的计数未知。全状态前向、全部约束/梯度、80/160位端点、原工作计数和最终严格门槛不减少。\n']
    for row in er['cells']:
        if row['returned_counts'] is not None:note.append(row['cell']+'：'+str(row['returned_counts'])+'\n')
    note.append('父合成风险/系数中位数下降约21%，尚不代表真实总求解稳定提速；不同轨迹和工作量不可直接用总时长比估计因果收益。整体可靠纠错仅在本登记18/18 SAFE_CORRECTION成立。')
    with (out/'CACHE_MARSHAL_RESULTS.md').open('a',encoding='utf-8') as f:f.write('\n'.join(note))
    cr=read(out/'cache_review.json');assert cr['passed']
    note=['\n## 完整缓存序列化实际接入\n',
        '各边界完整JSON计划类型摘要和源码核对，原缓存创建摘要保持。新增计时观察每次完整缓存检查，不抽样、不复用指纹、不改变数值计算。完成边界全部计时事件数与已有构造器计数相同；停止后计数未知。\n']
    for row in cr['cells']:
        note.append(f"{row['cell']}：solver窗口完整缓存已返回{row['solver_cache_returned_calls']}次，累计{row['solver_cache_returned_seconds']:.6f}秒；pending={row['pending_serializations']}。\n")
    note.append('父两规模合成降耗13.34%/12.84%只支持该固定缓存工作量，不能直接推断真实总求解收益。真实J未新增独立全列微分，合成全2305列与原实际存储证书保留。')
    with (out/'CACHE_MARSHAL_RESULTS.md').open('a',encoding='utf-8') as f:f.write('\n'.join(note))
    seal(out,e)

def main():
    with patch.object(inherited,'RUN',RUN),patch.object(inherited,'seal',supplement):inherited.trial()

if __name__=='__main__':main()
