import argparse
from time import monotonic
from .common import *
from . import checks,review

def prepare():
    end=monotonic()+read(PLAN)['preflight_seconds'];entry=freeze();deadline(end)
    print(dict(prepared=True,stage=entry['stage'],research_trial_registered=False))

def finalize():
    end=monotonic()+180;entry=read(OUT/'entry.json');verify(entry['bindings'],entry['external'])
    primary=read(OUT/'implementation_checks.json');independent=read(OUT/'independent_review.json')
    assert primary['passed'] and independent['passed'] and not (OUT/'implementation_failure.json').exists()
    assert not RUN.exists() and primary['compiled_numeric_calls']==independent['compiled_numeric_calls']==0
    assert len(primary['cases'])==len(independent['cases'])==6
    native=read(BASE/'artifacts/mainline_native_guidance_review_completion_v1/decision.json')
    write_at(OUT,'decision.json',dict(status='SIGNED_RISK_ADAPTER_PREFLIGHT_PASSED_RESEARCH_NOT_REGISTERED',
        implementation_checks=primary['checks'],independent_checks=independent['checks'],
        maximum_independent_J_error=independent['maximum_independent_J_error'],
        full_constructor_and_transaction_synthetic_preflight_passed=True,
        research_checkpoint_reads=0,research_solver_calls=0,compiled_numeric_calls=0,research_parameter_points=0,
        research_trial_registered=False,original_research_window_closed=True,
        training_permission=False,reliable_correction_verified=False,global_feasibility='UNKNOWN',
        G8_original=False,G8_claims_closure=True,V3=False,Stage8C5_allowed=False,
        inherited_native_preflight_status=native['status']))
    lines=['# 有符号风险差分：完整更新构造器接入预检','',
        '**同一数值修复已接入完整构造器与原事务上下文；本轮只完成合成预检，研究求解尚未登记。**','',
        f"主实现{primary['checks']}项检查、独立复核{independent['checks']}项通过。B4/B5/B6×零/非零读出、两套不同合成数据及各两个固定点，完整约束行与全部2305参数列核对；独立自动求导最大差{independent['maximum_independent_J_error']:.5e}，冻结容忍1e-10+1e-8相对。",'',
        '排序、原policy损失及双位移约束的值和导数逐位保持。概率风险值改用精确teacher G与全状态部署logit的外向有符号下界；风险导数保留原解析公式，以固定80位概率/精确分数系数计算。风险J不宣称与旧浮点J逐位相等，独立图与endpoint分别核对导数近似和风险符号。', '',
        '模拟driver覆盖正常不收敛、旧完整代理拒绝、新有符号门槛拒绝、证书调用及异常。旧代理通过但新门槛有负值时，不生成参数提议、不调用实际证书；两道门槛通过后调用原证书，其四状态结果仍按原规范验收并独立重算。四状态控制不是7680状态证书，也不是实际SLSQP成功。', '',
        '完整batch/metadata、旧摘要生命周期、行映射和新全状态缓存均校验；logit、采样权重、参数、概率系数和风险J缓存损坏均拒绝。精确平局及二进制采样风险最终仍由原证书保护。live policy/value/optimizer/RNG/计数保持，禁止训练、保存和certified=True发布；正常/异常hook恢复通过。', '',
        '实际编译数值调用、研究checkpoint读取、研究前向/导数/参数点、环境重放与训练均0。Native后端已存在的数值预检继承，当前仅测试新callbacks及模拟打包，不能宣称新的实际求解或运行收益。原4N绑定例外与全部失败记录保留；两套区间复核共享Decimal.exp内核。', '',
        '**下一步范围：同一修复的一次独立18边界有限验证。** 必须另行登记并按原顺序、120秒求解/300秒单元/5400秒执行、64参数点/24次J、maxiter20/ftol1e-9及2GiB预算执行。额外全状态前向、区间差分和风险导数开销必须计数；不能增预算或假定提速。原完整浮点门槛、有符号门槛、实际存储理想/二进制证书与独立复核均需通过。', '',
        '当前不证明严格可行内点、全局可行、实际纠错或保持正确行为；SLSQP有限容忍收敛仍可能返回严格门槛外的点。若有界验证失败，如实封存并停止，不根据结果调margin、倍率、loss或场景。训练/40位置窗口、G8_original、V3及8C-5状态不变。','']
    with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    check_limits(end);verify(entry['bindings'],entry['external']);deadline(end);seal(OUT,entry)
    print(dict(preflight_passed=True,implementation=primary['checks'],independent=independent['checks'],
        maximum_J_error=independent['maximum_independent_J_error'],bindings=len(read(OUT/'delivery_manifest.json')['bindings']),research_trial_registered=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','checks','review','finalize','verify']);a=p.parse_args()
    if a.mode=='prepare':prepare()
    elif a.mode=='checks':r=checks.run(read(OUT/'entry.json'));print(dict(passed=True,checks=r['checks'],seconds=r['seconds']))
    elif a.mode=='review':r=review.main();print(dict(passed=True,checks=r['checks'],seconds=r['seconds']))
    elif a.mode=='finalize':finalize()
    else:
        m=read(OUT/'delivery_manifest.json');verify(m['bindings'],m['external']);print(dict(bindings=len(m['bindings']),mismatches=0))
