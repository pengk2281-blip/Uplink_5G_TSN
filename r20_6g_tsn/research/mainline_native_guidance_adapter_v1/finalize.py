import argparse
from unittest.mock import patch
from .common import *
from ..mainline_constraint_representation_trial_v1 import finalize as prior

def preflight():
    entry=read(PREP/'entry.json');p=read(PREP/'repair_primary_manifest.json');verify(p['bindings'],p['external'])
    if (PREP/'failure.json').exists() or (PREP/'review_failure.json').exists():raise ValueError('failed preflight')
    a=read(PREP/'implementation_checks.json');b=read(PREP/'binding_controls.json');r=read(PREP/'independent_review.json')
    q=read(PREP/'independent_binding_review.json');n=read(PREP/'independent_native_review.json');s=read(PREP/'native_synthetic.json')
    assert all(x['passed'] for x in (a,b,r,q,n,s)) and not RUN.exists()
    checks=sum(x['checks'] for x in (a,b,r,q,n))
    write_at(PREP,'decision.json',dict(status='NATIVE_GUIDANCE_ADAPTER_PREFLIGHT_PASSED',checks=checks,
        original_control_checks=a['checks']+b['checks']+r['checks']+q['checks'],actual_native_integration_checks=n['checks'],
        native_synthetic_solves=1,actual_native_calls=s['compiled_calls'],actual_7680_certificate_cells=0,
        research_solver_calls=0,research_checkpoint_reads=0,research_updates=0,**prior.closed()))
    lines=['# 原VQ指导更新：独立编译后端接入预检','',f"**{checks}项检查通过；原研究7680状态完整证书尚为0/18。**",'',
        f"原接口/完整导数及事务控制{checks-n['checks']}项重新核对；真实编译上下文另有{n['checks']}项独立检查。固定4状态B5合成例仅求解一次，底层返回{s['compiled_calls']}次，最终{s['result_status']}。",'',
        '原假后端与受控成功/拒绝分支仍仅为接口证据。实际编译调用使用原2305参数、完整约束和原计数预算，无受控代理值；全量状态/事件、原摘要生命周期、禁止发布/训练/保存及钩子恢复独立核对。四状态证书不代替7680研究证书。','',
        '仅替换原Python SLSQP驱动的底层可调用对象；完整值/J、行表示、实际存储证书及独立复核保持。浮点路径不要求逐位等价，未宣称稳定提速、可靠纠错或学习收益。原科学预算不改，独立有限研究试验须先登记。','',
        '**G8_original=false，四项收益false；训练、40位置窗口、V3、8C-5与认证开发访问关闭。** 历史4N绑定例外与全部旧失败保留。','']
    (PREP/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8');seal(PREP,entry)
    assert sum(p.stat().st_size for p in PREP.rglob('*') if p.is_file())<=read(PLAN)['preflight_output_bytes']
    print(dict(preflight_passed=True,checks=checks,bindings=len(read(PREP/'delivery_manifest.json')['bindings'])))

def supplement(out,entry):
    assert read(out/'native_review.json')['passed'] and read(out/'binding_review.json')['passed']
    d=read(out/'decision.json');t=read(out/'telemetry_review.json');lines=['# 原VQ指导更新：编译后端有限验证','',
        f"**{d['status']}；完成{d['completed']}/18，SAFE_CORRECTION={d['finite_correction_cells']}。**",'',
        '本次接入保持原CE/PPO与完整安全合同，仅使用已预检的独立编译批量三角求解后端。前瞻性浮点轨迹变化已冻结；原worker/certificate/reviewer未改。结果不能替代闭环SLA、学习收益或RL独立必要性。','',
        '|边界|正常返回|后端返回次数|后端返回累计秒|','|---|---|---:|---:|']
    for row in t['cells']:
        k=row['event_review']['completed'].get('slsqp_backend',{})
        lines.append(f"|{row['cell']}|{row['normal_return']}|{k.get('calls',0)}|{k.get('inclusive_seconds',0):.6f}|")
    lines.extend(['','上表只计完整返回调用；pending与下界、停止时刻见stop_arithmetic.json。接口/后端时间嵌套，不能重复相加；不同运行轨迹的单次时间不能证明稳定提速。','',
        '若无最终候选，则实际纠错和行为保持仍未知；强制终止后的内存与摘要生命周期未知，不以封存哈希替代回退。即使取得完整有限证书，也只覆盖固定18边界，不能自动允许训练窗口。','',
        '**本次独立登记关闭，不续跑、不重试、不追加预算。G8_original=false；四项收益false，训练、V3、8C-5与认证开发访问关闭。** 旧No-Go和4N绑定例外保留。','',
        '完整原数值验收见RESULTS.md、review.json；全代理见representation_review.json；完整性与后端见binding_review.json、native_review.json。',''])
    with (out/'NATIVE_GUIDANCE.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    seal(out,entry)

def trial():
    with patch.object(prior,'RUN',RUN),patch.object(prior,'seal',supplement):prior.trial()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--preflight',action='store_true');p.add_argument('--verify',action='store_true');a=p.parse_args()
    out=PREP if a.preflight else RUN
    if a.verify:
        m=read(out/'delivery_manifest.json');verify(m['bindings'],m['external']);print(dict(read_only=True,bindings=len(m['bindings']),mismatches=0))
    elif a.preflight:preflight()
    else:trial()
