import argparse
from unittest.mock import patch
from .common import *
from ..mainline_constraint_representation_trial_v1.finalize import closed
from ..mainline_native_guidance_adapter_v1 import finalize as prior

def preflight():
    entry=read(PREP/'entry.json');p=read(PREP/'repair_primary_manifest.json');verify(p['bindings'],p['external'])
    assert not (PREP/'failure.json').exists() and not (PREP/'review_failure.json').exists() and not RUN.exists()
    names=['implementation_checks.json','binding_controls.json','independent_review.json','independent_binding_review.json',
        'independent_native_review.json','initialized_controls.json','recovery_review.json']
    rows=[read(PREP/name) for name in names];assert all(r['passed'] for r in rows)
    count=sum(r['checks'] for r in rows)
    write_at(PREP,'decision.json',dict(status='NATIVE_GUIDANCE_ADAPTER_PREFLIGHT_PASSED',checks=count,
        inherited_primary_checks=213,inherited_compiled_solves=1,new_compiled_solves=0,
        original_failed_preflight_rewritten=False,original_native_process_exit_code=1,
        actual_7680_certificate_cells=0,new_research_solver_calls=0,research_updates=0,**closed()))
    lines=['# 编译后端接入：基线修正及既有数值分支复核','',f'**{count}项检查支持接入；未重复编译求解，原7680研究证书0/18。**','',
        '修正首次优化器初始化之前保存钩子基线的检查错误。新正常非收敛/异常控制均在初始化之后保存基线，原NativeConstructor与原worker上下文的全部钩子、live快照和随机状态恢复核对通过；新数值后端调用0。','',
        '父150+63主检查与一次真实编译数值分支按字节继承，75+17独立图/字段复核重新执行；完整数值分支与逐状态风险独立复核。父进程exit=1及原预检未通过保持；其历史上下文后的函数身份没有独立落盘，不宣称恢复历史身份观测。当前上下文恢复由新控制提供。','',
        '父四状态候选纠正2个动作，但实际存储位移精确范数大于原上界，原证书UNSAFE及拒绝保持；这说明求解成功不能代替行为证书。没有修正候选或阈值。','',
        '接入准入只支持原预算下一次独立有限研究登记，不证明原数据可行、可靠纠错或学习收益。原科学方法、证书及全部预算保持。','',
        '**G8_original=false，四项收益false；训练、40位置窗口、V3、8C-5与认证开发访问关闭。** 历史例外与全部旧No-Go保留。','']
    with (PREP/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    seal(PREP,entry);assert sum(p.stat().st_size for p in PREP.rglob('*') if p.is_file())<=read(PLAN)['preflight_output_bytes']
    print(dict(preflight_passed=True,checks=count,bindings=len(read(PREP/'delivery_manifest.json')['bindings'])))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--preflight',action='store_true');p.add_argument('--verify',action='store_true');a=p.parse_args()
    if a.verify:
        out=PREP if a.preflight else RUN;m=read(out/'delivery_manifest.json');verify(m['bindings'],m['external']);print(dict(bindings=len(m['bindings']),mismatches=0))
    elif a.preflight:preflight()
    else:
        with patch.object(prior,'RUN',RUN):prior.trial()
