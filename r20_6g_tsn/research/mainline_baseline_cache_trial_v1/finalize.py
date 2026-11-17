import argparse
from unittest.mock import patch
from .common import *
from ..mainline_constraint_representation_trial_v1 import finalize as inherited

def supplement(out,e):
    s=read(out/'signed_review.json');assert s['passed'];d=read(out/'decision.json');ex=read(out/'execution.json')
    lines=['# 固定基线风险区间复用：原18边界有限验证','',f"**{d['status']}；完成{d['completed']}/18，SAFE_CORRECTION={d['finite_correction_cells']}。**",'',
        '唯一变化是固定baseline的80/160位外向区间准备后复用。准备计入cell与总预算；独立重算表内容及最终风险。up(20*ftol)、原旧代理、有符号完整门槛及实际stored理想/二进制/greedy证书保持。原网络、CE/PPO/BC/B6、Adam、loss/reward/critic、VQ/H/O、事件内核及求解预算保持。','',
        '|边界|raw success|旧完整门槛|有符号门槛|内部缓存绑定最终点|结果|','|---|---|---|---|---|---|']
    for row in s['cells']:
        if row['completed']:
            c=read(out/'cells'/f"{row['cell']}.json");sg=c['signed_risk_screen']
            lines.append(f"|{row['cell']}|{c['solver']['raw_solver']['success']}|{row['full_proxy_status']}|{sg['status'] if sg else '未运行'}|{row.get('interior_cache_final','N/A')}|{c['status']}|")
            if c['finite'] is not None:
                f=c['finite'];n=f['counts']
                lines.extend(['',f"{row['cell']}：7680条实际stored比较，纠错{n['corrected']}、greedy退化{n['greedy_regression']}、关键理想期望/高风险增加{n['expected_increase']}/{n['high_increase']}、二进制增加{n['binary_expected_increase']}/{n['binary_high_increase']}、未决{n['unresolved']}、margin下降{n['margin_declines']}。范数安全={f['norm_safe']}，policy/value目标安全={f['objectives_safe']}；H/mask/最后机会/重传违规{n['H_errors']}/{n['mask_errors']}/{n['last_errors']}/{n['retry_errors']}。这些是固定状态结构诊断，不是闭环SLA。",''])
    lines.extend(['','## 基线准备及停止范围',''])
    for row in s['cells']:
        if row['completed']:
            lines.append(f"{row['cell']}：固定表独立核对={row.get('baseline_table_independently_verified',False)}，准备{row.get('baseline_preparation_seconds',0):.3f}秒，计入cell/总预算。")
    if ex['stop_reason']:
        stopped=[read(p) for p in (out/'supervision').glob('*.json') if read(p)['exit_code'] or read(p)['stop_reason']]
        for stop in stopped:
            state=stop.get('last_phase') or {};counts=state.get('counts',{})
            observed=(stop['stop_observed_at']-state['solver_since']) if state.get('solver_since') is not None else None
            stages=[v['stage'] for v in state.get('stack',[])]
            lines.extend(['',f"停止原因{stop['stop_reason']}，solver起点至观察{observed}秒，cell{stop['seconds']:.3f}秒。停止栈{stages}；最后完整参数/J计数{counts.get('parameter_evaluations')}/{counts.get('jacobian_evaluations')}，均为下界。没有正常最终候选就不能声称该边界安全或不安全；未保存的点/J、停止后live内存恢复未知。",''])
        lines.append(f"本次完成{len(ex['completed'])}/18，未完成{18-len(ex['completed'])}个不补齐。旧登记始终关闭，不合并旧正点或追认失败。")
    lines.extend(['',f"执行含准备{ex['seconds']:.3f}秒，停止原因{ex['stop_reason']}；一登记、重试0。独立复核有符号缓存风险行{s['full_cache_risk_rows']}条，并另行核对内部差分端点、行映射及缓存点。缓存非最终点不能当成最终证据。",'',
        '原梯度和Adam moments由worker对照既有独立归因bundle；原完整certificate与live快照沿用独立复核。新接口实际研究J未再次全列微分，合成全2305列逐位保持的范围另列。共享Decimal.exp及原独立标量内核如实披露。', '',
        'raw正常不收敛/拒绝不是超时，不是全局不可行证明；最终保护不通过就不能接纳。预算、计数、完整事件和停止算术均封存。条件性callback正值推导不替代实际部署风险、范数与目标证书。', '',
        '可靠纠错准入仍要求18/18 SAFE_CORRECTION。部分点或静态改善不构成完整准入；此有限试验不建立闭环SLA、学习、摊销、跨配置或RL独立必要性。', '',
        '**本登记关闭，不恢复旧试验、不根据结果调余量、不自动重试。无研究live更新、训练/发布/checkpoint保存、环境重放、新O查询或held-out语义开发读取。G8_original=false、G8_claims_closure=true，训练窗口/8C-5/V3关闭。**',''])
    with (out/'BASELINE_CACHE_RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    seal(out,e)

def main():
    with patch.object(inherited,'RUN',RUN),patch.object(inherited,'seal',supplement):inherited.trial()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true');a=p.parse_args()
    if a.verify:
        m=read(RUN/'delivery_manifest.json');verify(m['bindings'],m['external']);print(dict(bindings=len(m['bindings']),mismatches=0))
    else:main()
