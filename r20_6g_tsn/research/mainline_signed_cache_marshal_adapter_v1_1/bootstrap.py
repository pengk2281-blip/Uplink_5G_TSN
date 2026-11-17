"""Before registration, preserve and disclose the frozen guard control scripts."""
from pathlib import Path
import ast
import json
HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]
OLD=BASE/'research/mainline_marshal_guard_adapter_v1'

def emit(name,text):
    with (HERE/name).open('x',encoding='utf-8') as f:f.write(text)

def main():
    src=(BASE/'research/mainline_baseline_risk_cache_v1/numeric.py').read_text(encoding='utf-8')
    node=next(n for n in ast.walk(ast.parse(src)) if isinstance(n,ast.FunctionDef) and n.name=='replace')
    body='\n'.join(s[4:] for s in src.splitlines()[node.lineno-1:node.end_lineno])
    body=body.replace('result=original.copy(); details=[]; cache={}; at=self.witness_count','result=original.copy(); details=[]; cache={}; memos={}; at=self.witness_count')
    body=body.replace('if i not in cache: cache[i]=entry.difference(new[i,:n].tolist())',
        'if i not in cache:\n                memos[i]=ExpMemo();cache[i]=difference(entry,new[i,:n].tolist(),memos[i])')
    body=body.replace('return result,details','return result,details,memos')
    emit('table.py','import numpy as np\nfrom ..mainline_exp_reuse_preflight_v1_1.numeric import ExpMemo\nfrom ..mainline_exp_reuse_preflight_v1_1.difference import difference\n\n'+body+'\n')
    for name in ('common.py','bridge.py','checks.py','review.py'):
        t=(OLD/name).read_text(encoding='utf-8')
        t=t.replace('mainline_marshal_guard_adapter_v1','mainline_signed_cache_marshal_adapter_v1_1').replace('MAINLINE_MARSHAL_GUARD_ADAPTER_V1_PROTOCOL','MAINLINE_SIGNED_CACHE_MARSHAL_ADAPTER_V1_1_PROTOCOL')
        t=t.replace('MarshalConstructor','ExpReuseConstructor')
        if name=='common.py':
            at="    d=read(MARSHAL/'decision.json')"
            t=t.replace(at,"    d=read(BASE/'artifacts/mainline_exp_reuse_preflight_v1_1/decision.json')\n    if d['status']!='EXP_REUSE_SYNTHETIC_PREFLIGHT_PASSED' or not d['constructor_integration_preflight_allowed']:\n        raise PermissionError('reviewed exact exp and cost parent required')\n"+at)
        elif name=='checks.py':
            at="        row.update(marshal_binding=deepcopy(obj.marshal_record)"
            extra="""        counts=obj.exp_counts
        assert counts['evaluations']==obj.signed_counts['signed_value_calls'] and counts['requests']==counts['calls']+counts['hits']
        assert counts['hits']>0 and not obj.exp_record['persistent_memos']
        before=obj.marshal_serializations;saved=deepcopy(obj.exp_record);obj.exp_record['flags_restored']=False
        try:
            try:obj.bound()
            except ValueError:pass
            else:raise AssertionError('changed exp record admitted')
            assert before==obj.marshal_serializations
        finally:obj.exp_record=saved
        obj.bound()
        before=obj.marshal_serializations
        from ..mainline_exp_reuse_preflight_v1_1 import numeric
        with patch.object(numeric,'coefficients',lambda *a:None):
            try:obj.bound()
            except ValueError:pass
            else:raise AssertionError('changed exp function admitted')
            assert before==obj.marshal_serializations
        obj.bound()
        row.update(exp_reuse=deepcopy(obj.exp_record),exp_counts=deepcopy(counts),ephemeral_only=True)
        names.extend(label+'_'+s for s in ('exp_accounting_and_no_persistent_memo','exp_record_and_function_rejected_before_writer'))
"""
            assert at in t;t=t.replace(at,extra+at)
        elif name=='review.py':
            t=t.replace("status='MARSHAL_GUARD_ADAPTER_PREFLIGHT_PASSED_RESEARCH_NOT_REGISTERED'","status='EXP_REUSE_ADAPTER_PREFLIGHT_PASSED_RESEARCH_NOT_REGISTERED'")
            # Preserve all original marshal controls and independent graph checks.
            t=t.replace("assert case['full_basis_builtin_equivalent'] and len(case['marshal_provenance_controls'])==8", "assert case['full_basis_builtin_equivalent'] and len(case['marshal_provenance_controls'])==8\n        c=case['exp_counts'];assert c['requests']==c['calls']+c['hits'] and c['hits']>0 and case['ephemeral_only']\n        names.append(case['variant']+'_'+case['head']+'_exp_count_record')")
            at="            assert snapshot(l).fingerprint()==before and obj.native.calls==obj.native_calls_before"
            extra="""            assert obj.exp_counts['evaluations']==obj.signed_counts['signed_value_calls']
            assert obj.exp_counts['requests']==obj.exp_counts['calls']+obj.exp_counts['hits']
            assert not obj.exp_record['persistent_memos'] and obj.exp_counts['hits']>0
            saved=deepcopy(obj.plan['exp_reuse']);obj.plan['exp_reuse']['operand_full_decimal_tuple']=False
            try:
                try:obj.bound()
                except ValueError:pass
                else:raise AssertionError('independent exp plan mutation admitted')
            finally:obj.plan['exp_reuse']=saved
            obj.bound();names.extend(variant+'_'+s for s in ('independent_exp_accounting','independent_exp_plan_mutation_reject'))
"""
            assert at in t;t=t.replace(at,extra+at)
            start=t.index("    lines=['# ");stop=t.index("    with (OUT/'RESULTS.md')",start)
            t=t[:start]+"""    lines=['# 同参指数复用：完整构造器与事务接入','',
        f'**主检查{p["checks"]}项、独立检查{len(names)}项通过，真实有限验证尚未登记。**','',
        f'B4/B5/B6×zero/nonzero六个九状态输入、12点，原值/J、完整有符号风险值/J、全部2305列、theta/logits/weights/系数均逐位一致。独立不同四状态输入六点自动微分，最大差{maximum:.3e}。原基线表、内部余量、原工作计数和严格门槛保持。','',
        '同参指数memo只在当前评价局部存在，返回后仅保留计数。不存在跨状态、跨参数点指数缓存。函数身份、源码、计划记录及篡改拒绝核对；完整22字段marshal2、17项ABI、全量绑定及父受保护零尾部后端保持。五个模拟事务分支实际创建新构造器，拒绝、pass、异常和全局接口恢复保持。','',
        '父合成两规模风险与系数计算中位数下降约21%，不代表真实总求解提速。主回调及独立图/自动微分沿用封存审查原语，明确披露复用。无研究checkpoint、研究求解、训练、live提交、模型保存、环境、新O及held-out开发读取；未重跑旧No-Go。','',
        '允许新登记原18顺序、原预算有限验证。整体可靠纠错仍未知；此前独立登记2/18证书不能补齐新登记。训练/窗口、8C-5/V3关闭。','']
"""+t[stop:]
        emit(name,t)
    cfg=json.loads((BASE/'configs/mainline_marshal_guard_adapter_v1.json').read_text(encoding='utf-8'))
    cfg.update(id='MAINLINE-EXP-REUSE-ADAPTER-v1',parents=['r20_6g_tsn/artifacts/mainline_exp_reuse_preflight_v1_1/delivery_manifest.json'])
    with (BASE/'configs/mainline_signed_cache_marshal_adapter_v1_1.json').open('x',encoding='utf-8') as f:json.dump(cfg,f,ensure_ascii=False,indent=2)

if __name__=='__main__':main()
