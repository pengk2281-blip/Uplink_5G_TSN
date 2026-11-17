"""Prospective read-only cost review; no semantic checkpoint or computation reads."""
from pathlib import Path
import json
BASE=Path(__file__).resolve().parents[1]

def main():
    old=BASE/'research/mainline_exp_reuse_cost_audit_v1'
    new=BASE/'research/mainline_signed_cache_marshal_cost_audit_v1';new.mkdir(exist_ok=False)
    for p in sorted(old.glob('*.py')):
        t=p.read_text(encoding='utf-8').replace('mainline_exp_reuse_cost_audit_v1','mainline_signed_cache_marshal_cost_audit_v1')
        t=t.replace('MAINLINE_EXP_REUSE_COST_AUDIT_V1_PROTOCOL','MAINLINE_SIGNED_CACHE_MARSHAL_COST_AUDIT_V1_PROTOCOL')
        t=t.replace('mainline_exp_reuse_trial_v1_1','mainline_signed_cache_marshal_trial_v1')
        if p.name=='common.py':
            t=t[:t.index('_raw_read=read')]+"PARENT=RUN/'delivery_manifest.json'\n"
        elif p.name=='run.py':
            t=t.replace('mainline_exp_reuse_adapter_v1/constructor.py','mainline_exp_reuse_adapter_v1_1/constructor.py')
            t=t.replace("('full_cache_guard','mainline_signed_risk_adapter_v1/constructor.py',('bound','signed_J'))",
                        "('full_cache_guard','mainline_signed_cache_marshal_adapter_v1_1/constructor.py',('bound','full_cache_hash','cache_check'))")
            t=t.replace('no internal exp/marshal/risk subcomponent timings exist; unassigned residuals cannot identify a unique cause',
                        'signed_cache_binding measures complete cache validation separately; exp/marshal internal and residual causes remain unknown')
            t=t.replace("files=[PLAN,PROTO,PARENT,*sorted(Path(__file__).parent.glob('*.py'))]",
                        "files=[PLAN,PROTO,PARENT,BASE/'research/mainline_signed_cache_marshal_cost_bootstrap_v1.py',*sorted(Path(__file__).parent.glob('*.py'))]")
            t=t.replace("for cell in cfg['cells']", "for cell in [p.stem for p in sorted((RUN/'telemetry').glob('*.jsonl'))]")
        elif p.name=='review.py':
            t=t.replace("selected=('slsqp_backend','binary_binding','binding_guard','signed_risk_values')", "selected=('slsqp_backend','binary_binding','binding_guard','signed_cache_binding','signed_risk_values')")
            t=t.replace('同参指数复用后：原预算实际成本复核','完整缓存序列化接入后：原预算实际成本复核')
            t=t.replace('|其他绑定秒|风险值秒|','|其他绑定秒|完整缓存秒|风险值秒|')
            t=t.replace('|---|---:|---:|---:|---:|---:|---:|---:|','|---|---:|---:|---:|---:|---:|---:|---:|---:|')
            t=t.replace('日志没有风险区间/系数/exp或marshal内部细分计时，其他binding_guard及pack残余也不能视为纯哈希或复制。',
                        '新增完整缓存检查计时已单列；布局、固定表及其他binding_guard/pack残余仍不能视为纯哈希或复制。风险区间/系数/exp及marshal内部未细分。')
            t=t.replace('READ_ONLY_POST_EXP_REUSE_COST_AUDIT_PASSED','READ_ONLY_POST_CACHE_MARSHAL_COST_AUDIT_PASSED')
        with (new/p.name).open('x',encoding='utf-8') as f:f.write(t)
    c=json.loads((BASE/'configs/mainline_exp_reuse_cost_audit_v1.json').read_text(encoding='utf-8'))
    c.pop('cells',None)
    c.update(id='MAINLINE-SIGNED-CACHE-MARSHAL-COST-AUDIT-v1',
        cells_scope='all_started_sealed_journals',parent='r20_6g_tsn/artifacts/mainline_signed_cache_marshal_trial_v1/delivery_manifest.json',
        primary_seconds=240,review_seconds=240,new_cache_stage_separated=True)
    with (BASE/'configs/mainline_signed_cache_marshal_cost_audit_v1.json').open('x',encoding='utf-8') as f:json.dump(c,f,ensure_ascii=False,indent=2)

if __name__=='__main__':main()
