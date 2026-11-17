"""Separate inputs and audit of the only deliberately changed operation."""
import ast
import math
from decimal import Context,Decimal,ROUND_CEILING,ROUND_FLOOR,ROUND_HALF_EVEN,Inexact,Overflow
from fractions import Fraction as F
from time import monotonic
from .common import *
from .numeric import ExpMemo,risks,coefficients
from .difference import difference
from ..mainline_behavior_repair_design_v1.numeric_spec import risks as original_risks
from ..mainline_baseline_risk_cache_v1.numeric import Baseline
from ..mainline_signed_risk_adapter_v1.constructor import coefficients as original_coefficients

def main():
    cfg=read(PLAN);begin=monotonic();end=begin+cfg['review_seconds'];e=read(OUT/'entry.json')
    pm=read(OUT/'primary_manifest.json');verify(pm['bindings'],pm['external']);p=read(OUT/'primary.json');assert p['passed']
    names=[];hits=0;escalations=0
    # A different family stresses large integer scores, subnormals, adjacent logits,
    # rational thresholds, all masks and precision escalation without a neural model.
    for n in range(2,10):
        for scale in (0.,2.**-1000,2.**-53,.125,3.125,-10000.):
            limits(end)
            mask=[j%3!=1 for j in range(n)]
            scores=[str(F(10**120+j,20+j)) for j in range(n)]
            old=[scale+j*.03125 if ok else -math.inf for j,ok in enumerate(mask)]
            new=[math.nextafter(v,-math.inf if j%2 else math.inf) if ok else -math.inf for j,(v,ok) in enumerate(zip(old,mask))]
            m=dict(mask=mask,guidance=scores);entry=Baseline.prepare(old,scores,mask);memo=ExpMemo()
            original=entry.difference(new);actual=difference(entry,new,memo);assert original==actual
            assert original_coefficients(new,m).tobytes()==coefficients(new,m,memo).tobytes()
            hits+=memo.hits;escalations+=any(v['precision']==160 for v in actual.values())
            for precision in (80,160):
                a=original_risks(new,scores,mask,precision);b=risks(new,scores,mask,precision,ExpMemo())
                assert {k:(v.lower.as_tuple(),v.upper.as_tuple()) for k,v in a.items()}=={k:(v.lower.as_tuple(),v.upper.as_tuple()) for k,v in b.items()}
            names.extend(f'{n}_{scale}_'+s for s in ('proof_and_coefficients','both_precisions_Decimal_representation'))
    # Key controls: same operand with different exp context never aliases.
    memo=ExpMemo()
    contexts=[Context(prec=80),Context(prec=160),Context(prec=80,Emin=-99,Emax=99),
              Context(prec=80,clamp=1),Context(prec=80,capitals=0)]
    for c in contexts:
        ref=c.copy();answer=memo.exp(c,Decimal('-.125'))
        assert answer.as_tuple()==ref.exp(Decimal('-.125')).as_tuple() and c.flags==ref.flags
    assert memo.calls==5 and memo.hits==0;names.append('five_context_fields_do_not_alias')
    for rounding in (ROUND_FLOOR,ROUND_CEILING,ROUND_HALF_EVEN):
        c=Context(prec=80,rounding=rounding);ref=c.copy();assert memo.exp(c,Decimal('-.125')).as_tuple()==ref.exp(Decimal('-.125')).as_tuple()
        assert c.flags==ref.flags
    assert memo.calls==5 and memo.hits==3;names.append('exp_rounding_only_reuse_restores_flags')
    c=Context(prec=80);c.traps[Inexact]=True;before=memo.calls
    for i in range(2):
        try:memo.exp(c,Decimal('-.125'))
        except Inexact:pass
        else:raise AssertionError('trapped call reused untrapped result')
    assert memo.calls==before+2;names.append('traps_bound_and_exceptions_never_cached')
    # Audit generated difference against sealed original AST, allowing one call addition.
    source=(BASE/'research/mainline_baseline_risk_cache_v1/numeric.py').read_text(encoding='utf-8')
    node=next(n for n in ast.walk(ast.parse(source)) if isinstance(n,ast.FunctionDef) and n.name=='difference')
    actual=next(n for n in ast.walk(ast.parse((Path(__file__).parent/'difference.py').read_text(encoding='utf-8'))) if isinstance(n,ast.FunctionDef))
    actual.args.args=[v for v in actual.args.args if v.arg!='memo']
    calls=[n for n in ast.walk(actual) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='risks']
    assert len(calls)==1 and isinstance(calls[0].args[-1],ast.Name) and calls[0].args[-1].id=='memo';calls[0].args.pop()
    assert ast.dump(node,include_attributes=False)==ast.dump(actual,include_attributes=False)
    names.append('all_original_difference_operations_and_reject_order_retained')
    ratios=[]
    assert [v['states'] for v in p['timing']]==cfg['sizes']
    for row in p['timing']:
        from statistics import median
        assert len(row['batches'])==cfg['rounds']
        ref=median(v['reference']['seconds'] for v in row['batches']);cand=median(v['candidate']['seconds'] for v in row['batches'])
        assert (ref,cand,cand/ref)==(row['reference_median_seconds'],row['candidate_median_seconds'],row['ratio'])
        for v in row['batches']:
            c=v['candidate']['counts'];assert c['requests']==c['calls']+c['hits'] and c['hits']>0
        ratios.append(cand/ref)
    passed=all(v<=cfg['maximum_ratio'] for v in ratios)
    names.append('prospective_rotating_cost_threshold_arithmetic')
    verify(e['bindings'],e['external']);limits(end)
    write_at(OUT,'review.json',dict(passed=True,checks=len(names),names=names,independent_cases=48,
        endpoint_representations_equal=True,coefficient_bytes_equal=True,independent_hits=hits,
        precision160_cases=escalations,shared_reference_primitives_disclosed=True,
        timing_not_repeated=True,research_data_reads=0,research_solver_calls=0,seconds=monotonic()-begin))
    write_at(OUT,'decision.json',dict(status='EXP_REUSE_SYNTHETIC_PREFLIGHT_PASSED' if passed else 'EXP_REUSE_COST_NO_GO',
        semantic_controls_passed=True,synthetic_cost_benefit=passed,ratios=ratios,
        constructor_integration_preflight_allowed=passed,real_research_registered=False,training_permission=False,
        old_trials_resumed=False,complete18_reliable_correction='UNKNOWN',G8_original=False,G8_claims_closure=True,V3=False))
    text=['# 当前风险计算：同参指数复用合成预检','',
        '**完整风险差值、区间端点和解析梯度保持；成本门槛'+('通过。' if passed else '未通过，停止候选。'),' ',
        f'主检查{p["checks"]}项；独立复核{len(names)}项，另用48个不同合成输入。区间80/160位Decimal表示、证明明细和梯度binary64字节一致。独立发现{escalations}个160位升级输入；保留未解析拒绝、掩码异常和陷阱传播。','',
        '仅在一个状态的一次当前风险评价内，复用精度、指数范围、clamp、capitals、陷阱设置及Decimal表示均相同的exp结果。不同的区间上下界、80/160位精度和指数操作数不会混用。上下界的邻点扩张、所有分数转化、加乘除顺序及80→160升级保留，异常结果不缓存，命中恢复黏性标志。','',
        'exp使用正确舍入到最近偶数，与Context.rounding无关，依据[Python官方Decimal文档](https://docs.python.org/3.10/library/decimal.html#decimal.Decimal.exp)。本实现未以近似指数替代原计算。冻结基线difference的复制由AST复核，仅增加私有memo参数；独立审查复用原数值规范与基线参考，不宣称另写数学证明。','',
        *[f'{v["states"]}状态：五轮交替中位数{v["reference_median_seconds"]:.6f}→{v["candidate_median_seconds"]:.6f}秒，比例{v["ratio"]:.6f}；每规模必须≤0.90。' for v in p['timing']],'',
        '输入均为预先定义的确定性合成风险输入。没有读取研究checkpoint或DEVELOPMENT/held-out状态，没有研究前向/J、求解、训练、新O及模型保存。该阶段尚未接入构造器或真实事务；整体可靠纠错仍只取得此前2/18证书，真实超时是否解除未知。','']
    with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(text))
    seal(OUT,e);m=read(OUT/'delivery_manifest.json');verify(m['bindings'],m['external'])
    print(dict(status=read(OUT/'decision.json')['status'],checks=len(names),ratios=ratios),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as ex:
        if OUT.exists():write_at(OUT,'review_failure.json',dict(error=repr(ex),no_retry=True))
        raise
