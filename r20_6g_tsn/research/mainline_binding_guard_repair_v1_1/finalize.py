import argparse
from unittest.mock import patch
from .common import *
from ..mainline_constraint_representation_trial_v1 import finalize as prior


def preflight():
    entry=read(PREP/'entry.json');primary=read(PREP/'repair_primary_manifest.json');verify(primary['bindings'],primary['external'])
    for name in ('repair_failure.json','repair_review_failure.json'):
        assert not (PREP/name).exists()
    a=read(PREP/'implementation_checks.json');b=read(PREP/'binding_controls.json')
    r=read(PREP/'independent_review.json');q=read(PREP/'independent_binding_review.json');diag=read(PREP/'diagnosis.json')
    assert a['passed'] and b['passed'] and r['passed'] and q['passed'] and not RUN.exists()
    assert a['research_solver_calls']==a['research_checkpoint_reads']==a['research_updates']==0
    n=a['checks']+b['checks']+r['checks']+q['checks']
    write_at(PREP,'decision.json',dict(status='BINDING_GUARD_PREFLIGHT_PASSED',checks=n,synthetic_equivalence_passed=True,
        full_basis_and_legacy_protection_preserved=True,actual_finite_correction='UNKNOWN',**prior.closed()))
    lines=['# 原VQ指导更新：全量绑定校验修复预检','',f'**{n}项检查通过；尚无本版本实际有限证书。**','',
        f"原7680条metadata固定各三次：旧摘要中位数{diag['old_median_seconds']:.6f}秒，二进制摘要{diag['binary_median_seconds']:.6f}秒。该测量只覆盖metadata序列化，不是完整求解或RL收益。",'',
        f"复用原主预检{a['checks']}项、补充变更检测{b['checks']}项；不同fixture与独立图复核{r['checks']}项、独立字段/生命周期复核{q['checks']}项。完整values/J、行切片及算法数值计数保持，独立导数最大差{r['maximum_independent_J_error']:.6g}。",'',
        '每次回调仍重新校验全部basis和派生静态缓冲。旧完整摘要在构造、求解前后、实际certificate前、最终记录前保留。只改变编码和观察，未缓存摘要、采样或减少安全约束。二进制编码可能因字典顺序额外拒绝；不宣称旧接受域或完整运行时间严格等价。','',
        '原18边界、120/300/5400秒、64参数点/24导数、2GiB/256MiB、一次求解、重试0不变。实际可靠纠错/可行性/行为保持均待同一有限合同验证，旧停止目录不恢复。训练、闭环、V3、8C-5及认证开发访问不开放，G8_original=false。','']
    with (PREP/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    seal(PREP,entry)
    assert sum(p.stat().st_size for p in PREP.rglob('*') if p.is_file())<=read(PLAN)['preflight_output_bytes']
    print(dict(preflight_passed=True,checks=n,bindings=len(read(PREP/'delivery_manifest.json')['bindings'])))


def supplement(out,entry):
    b=read(out/'binding_review.json');assert b['passed']
    telemetry=read(out/'telemetry_review.json');d=read(out/'decision.json');diag=read(PREP/'diagnosis.json')
    rows=[]
    for v in telemetry['cells']:
        totals=v['event_review']['completed']
        rows.append(dict(cell=v['cell'],normal_return=v['normal_return'],counts_are_lower_bounds=v['counts_are_lower_bounds'],
            observed_completed_stage_totals=totals,binding_lifecycle_complete=v['normal_return']))
    write_at(out,'binding_observation.json',dict(cells=rows,new_solver_calls=0,
         nested_inclusive_times_must_not_be_added=True,hard_termination_final_binding_unknown=True))
    lines=['# 全量绑定接口修复：真实有限验证及作用链状态','',
      f"**{d['status']}；完整有限证书{d['completed']}/18，SAFE_CORRECTION={d['finite_correction_cells']}。**",'',
      f"metadata序列化诊断中位数：旧{diag['old_median_seconds']:.6f}秒、二进制{diag['binary_median_seconds']:.6f}秒。真实运行成本以下表及完整事件为准；不能把诊断比值当作求解提速或学习收益。",'',
      '|边界|正常完成|完整旧摘要调用|快摘要调用|约束打包包含秒|导数打包包含秒|',
      '|---|---|---:|---:|---:|---:|']
    for v in rows:
        t=v['observed_completed_stage_totals'];n=lambda name,key:t.get(name,{}).get(key,0)
        lines.append(f"|{v['cell']}|{v['normal_return']}|{n('legacy_binding','calls')}|{n('binary_binding','calls')}|{n('constraint_pack','inclusive_seconds'):.6f}|{n('Jacobian_pack','inclusive_seconds'):.6f}|")
    lines.extend(['','表中只计已完整返回的观察调用；未返回、部分尾部和计数下界见binding_observation.json与stop_arithmetic.json。打包包含快校验与内部数值计算，不能重复累计。旧摘要与完整逐状态安全证书均未删除，原科学设置及预算保持。','',
      '作用链：原指导进入策略已有证据；本次实际有限更新是否纠错，以原certificate及独立数值复核结果为准。若没有最终候选，后两环节仍未知；即使完整有限证书通过，也仅覆盖固定18边界，不证明后续训练/闭环长期保持。','',
      '**本次独立登记关闭；不续跑、不重试、不追加预算。G8_original=false，四项收益false，训练、40位置窗口、认证开发访问、V3与8C-5关闭。** 历史4N绑定差异与全部旧No-Go保留。','',
      '完整通用结果：RESULTS.md；原7680状态证书与映射/代理复核：review.json、representation_review.json；完整性生命周期范围：binding_review.json。',''])
    with (out/'BINDING_REPAIR.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    seal(out,entry)


def trial():
    assert read(RUN/'binding_review.json')['passed']
    with patch.object(prior,'RUN',RUN),patch.object(prior,'seal',supplement):prior.trial()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--preflight',action='store_true');p.add_argument('--verify',action='store_true');a=p.parse_args()
    if a.verify:
        out=PREP if a.preflight else RUN;m=read(out/'delivery_manifest.json');verify(m['bindings'],m['external'])
        print(dict(read_only=True,bindings=len(m['bindings']),mismatches=0))
    elif a.preflight:preflight()
    else:trial()
