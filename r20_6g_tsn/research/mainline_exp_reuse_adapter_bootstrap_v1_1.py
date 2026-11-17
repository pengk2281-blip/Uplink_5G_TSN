"""Fresh synthetic adapter: stable plan types and complete digest roundtrip."""
from pathlib import Path
import json
BASE=Path(__file__).resolve().parents[1]

def main():
    old=BASE/'research/mainline_exp_reuse_adapter_v1';new=BASE/'research/mainline_exp_reuse_adapter_v1_1';new.mkdir(exist_ok=False)
    for p in sorted(old.glob('*.py')):
        t=p.read_text(encoding='utf-8').replace('mainline_exp_reuse_adapter_v1','mainline_exp_reuse_adapter_v1_1').replace('MAINLINE_EXP_REUSE_ADAPTER_V1_PROTOCOL','MAINLINE_EXP_REUSE_ADAPTER_V1_1_PROTOCOL')
        if p.name=='constructor.py':t=t.replace('precision=(80,160)','precision=[80,160]')
        elif p.name=='common.py':
            at="    d=read(BASE/'artifacts/mainline_exp_reuse_preflight_v1_1/decision.json')"
            extra="    closed=read(BASE/'artifacts/mainline_exp_reuse_plan_review_v1/decision.json')\n    if not closed['full_source_and_numeric_review_closed']:raise PermissionError('complete old forensic closure required')\n"
            assert at in t;t=t.replace(at,extra+at)
            t=t.replace("files=[PLAN,PROTO,*parents,*sorted(Path(__file__).parent.glob('*.py'))]", "files=[PLAN,PROTO,*parents,*sorted(Path(__file__).parent.glob('*.py')),BASE/'research/mainline_exp_reuse_adapter_bootstrap_v1_1.py']")
        elif p.name=='checks.py':
            at="        row.update(exp_reuse=deepcopy(obj.exp_record)"
            extra="""        import json
        from ..mainline_behavior_repair_trial_v1.transaction import digest
        decoded=json.loads(json.dumps(obj.plan,allow_nan=False))
        assert decoded==obj.plan and digest(decoded)==obj.plan_hash==digest(obj.plan)
        assert decoded['exp_reuse']['precision']==[80,160]
        row['full_plan_JSON_digest_roundtrip']=True
        names.append(label+'_complete_plan_JSON_type_and_digest_roundtrip')
"""
            assert at in t;t=t.replace(at,extra+at)
        elif p.name=='review.py':
            t=t.replace('finite_original18_trial_registration_allowed=True', 'finite_original18_trial_registration_allowed=False,future_trial_requires_new_compute_evidence=True')
            t=t.replace("status='EXP_REUSE_ADAPTER_PREFLIGHT_PASSED_RESEARCH_NOT_REGISTERED'","status='EXP_REUSE_JSON_ADAPTER_PREFLIGHT_PASSED_RESEARCH_NOT_REGISTERED'")
            t=t.replace("assert case['full_basis_builtin_equivalent']", "assert case['full_plan_JSON_digest_roundtrip']\n        assert case['full_basis_builtin_equivalent']")
            at="            assert obj.exp_counts['evaluations']==obj.signed_counts['signed_value_calls']"
            extra="""            import json
            decoded=json.loads(json.dumps(obj.plan,allow_nan=False))
            assert decoded==obj.plan and digest(decoded)==obj.plan_hash
            oldtype=deepcopy(decoded);oldtype['exp_reuse']['precision']=(80,160)
            assert digest(oldtype)!=obj.plan_hash
            names.extend(variant+'_'+s for s in ('independent_complete_JSON_digest_roundtrip','tuple_type_loss_counterexample_rejected'))
"""
            assert at in t;t=t.replace(at,extra+at)
            t=t.replace('# 同参指数复用：完整构造器与事务接入','# 同参指数复用：JSON稳定计划与完整事务接入')
            t=t.replace('真实有限验证尚未登记。','后续真实有限验证尚未登记；本轮不重跑同数值算法的研究试验。')
            t=t.replace('允许新登记原18顺序、原预算有限验证。','已修复完整plan的JSON往返与类型敏感摘要。未来研究登记须保留此门槛，并依据新的计算候选另行登记；本轮不重跑已停止数值算法。')
        with (new/p.name).open('x',encoding='utf-8') as f:f.write(t)
    c=json.loads((BASE/'configs/mainline_exp_reuse_adapter_v1.json').read_text(encoding='utf-8'))
    c.update(id='MAINLINE-EXP-REUSE-JSON-ADAPTER-v1.1',parents=['r20_6g_tsn/artifacts/mainline_exp_reuse_plan_review_v1/delivery_manifest.json'],
        plan_precision_type='JSON stable list',complete_plan_digest_roundtrip_required=True,numeric_candidate_changed=False,
        old_real_trial_repeated=False)
    with (BASE/'configs/mainline_exp_reuse_adapter_v1_1.json').open('x',encoding='utf-8') as f:json.dump(c,f,ensure_ascii=False,indent=2)

if __name__=='__main__':main()
