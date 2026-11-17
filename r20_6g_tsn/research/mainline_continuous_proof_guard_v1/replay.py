"""Reissue existing candidates under the guarded API; never repeat the solver."""
from copy import deepcopy
from time import monotonic
from unittest.mock import patch
import numpy as np,torch
from .common import *
from .origin import IssuedOrigin
from ..mainline_current_origin_chain_v1_2.origin import ShadowSession,Step
from ..mainline_current_origin_chain_v1_2.runtime import archive
from ..mainline_continuous_correction_trial_v1.counts import initial_counts
from ..mainline_continuous_correction_trial_v1.runtime import blocked
from ..mainline_safe_witness_trial_v1.base_review import arrays_for
from ..mainline_behavior_repair_trial_v1 import worker
from ..mainline_behavior_repair_trial_v1.transaction import digest,snapshot
from ..mainline_behavior_contract_review_20261008.common import load_metadata

def arrays(path):
    with np.load(path,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}

def main():
    if OUT.exists():raise FileExistsError('one additive proof guard reissue')
    begin=monotonic();parent=SOURCE/'delivery_manifest.json';m=read(parent);prep=read(PREP/'delivery_manifest.json')
    verify(m['bindings'],m['external']);verify(prep['bindings'],prep['external'])
    assert read(SOURCE/'review.json')['passed'] and read(PREP/'decision.json')['passed']
    for p in m['bindings'].keys()&prep['bindings'].keys():assert m['bindings'][p]==prep['bindings'][p]
    e=dict(bindings={**m['bindings'],**prep['bindings'],parent.relative_to(ROOT).as_posix():sha(parent),
        (PREP/'delivery_manifest.json').relative_to(ROOT).as_posix():sha(PREP/'delivery_manifest.json')},external=m['external'],
        source_solver_repeated=False,new_parameter_candidates=0,training_permission=False,original_acceptance_changed=False)
    write_at(OUT,'entry.json',e);torch.set_num_threads(1);counts=initial_counts();meta,pairs=load_metadata();answers=[];live_rows=[]
    try:
        with patch.object(worker.Learner,'update',blocked),patch.object(torch.optim.Adam,'step',blocked),patch.object(torch,'save',blocked),patch.object(worker,'publish',blocked):
            for cell in read(SOURCE/'execution.json')['completed']:
                l,b,_,_=arrays_for(cell);counts['policy_forward_batches']+=2
                counts['policy_forward_states']+=len(b['ids'])+len(b['second'] if cell.startswith('B5_') else b['idx'])
                session=ShadowSession(l);old_result=read(SOURCE/'cells'/f'{cell}.json');adopted=[]
                for role in old_result['path_attempted']:
                    before=SOURCE/'origins'/cell/role;old=read(before/'record.json');old_adopt=read(before/'adoption.json')
                    o=IssuedOrigin(session,b,meta,pairs,counts,generation=session.generation,
                        source_kind='original_checkpoint' if session.generation==0 else 'certified_shadow_successor')
                    stored=arrays(before/'origin.npz');prop=arrays(before/'proposals'/f'{cell}.npz')
                    assert np.array_equal(o.packet['theta_before'],stored['theta_before'])
                    assert np.allclose(o.packet['gradient'],stored['gradient'],atol=1e-12,rtol=1e-9)
                    assert np.allclose(o.packet['Adam_delta'],stored['Adam_delta'],atol=1e-10,rtol=1e-8)
                    for module,opt,prefix in [(o.l.policy,o.l.opt,''),*(([(o.l.value,o.l.vopt,'value_')]) if cell.startswith('B4_') else [])]:
                        from ..mainline_current_origin_chain_v1_2.runtime import opt_arrays,predicted_arrays
                        bm=opt_arrays(module,opt);pm=predicted_arrays(o.packet['value_Adam_states' if prefix else 'Adam_states'])
                        assert np.array_equal(bm['m'],stored[prefix+'m_before']) and np.array_equal(bm['v'],stored[prefix+'v_before'])
                        assert np.array_equal(bm['steps'],stored[prefix+'step_before'])
                        assert np.array_equal(pm['m'],stored[prefix+'m_predicted']) and np.array_equal(pm['v'],stored[prefix+'v_predicted'])
                        assert np.array_equal(pm['steps'],stored[prefix+'step_predicted'])
                    leaf=OUT/'origins'/cell/role
                    step=o.evaluate(prop['stored_parameters'],claim=o.token,out=leaf,name=cell,end=monotonic()+600)
                    assert step.payload['finite']==old['finite']
                    assert np.array_equal(o.packet['logits_before'],prop['logits_before']) and np.array_equal(o.packet['weights_before'],prop['weights_before'])
                    assert np.array_equal(step.payload['logits_after'],prop['logits_after']) and np.array_equal(step.payload['weights_after'],prop['weights_after'])
                    assert np.array_equal(step.payload['value_after'],prop['stored_value_parameters'])
                    archive(o,step,leaf,cell,b)
                    repacked=Step(deepcopy(step.payload),step.fingerprint)
                    try:o.advance_shadow(repacked)
                    except ValueError as exc:assert 'not issued' in str(exc)
                    else:raise AssertionError('real archived copy bypassed issuance')
                    assert snapshot(session.shadow).fingerprint()==o.before_hash
                    if old_adopt['adopted']:
                        after=o.advance_shadow(step);adopted.append(role)
                    else:
                        if step.payload['finite']['status'] not in ('SAFE_PROGRESS','SAFE_CORRECTION'):
                            try:o.advance_shadow(step)
                            except ValueError as exc:assert 'unsafe or non-progress' in str(exc)
                            else:raise AssertionError('old rejected step adopted')
                        after=o.before_hash
                    write_at(leaf,'adoption.json',dict(adopted=old_adopt['adopted'],after_snapshot_hash=after,
                        newly_issued_object_used=True,repacked_same_content_rejected=True,old_numerical_decision_unchanged=True))
                    answers.append(dict(cell=cell,role=role,finite_certificate_equal_to_independently_reviewed_source=True,
                        probabilities_and_parameters_bitwise_equal=True,current_gradients_and_Adam_verified=True,
                        parameter_and_moment_handoff_bitwise_verified=True,adopted=old_adopt['adopted'],repacked_proof_rejected=True))
                assert adopted==old_result['path_adopted'];session.validate_live()
                live_rows.append(dict(cell=cell,live_unchanged=True,adopted_steps=len(adopted),source_chain_success=old_result['finite_step_shadow_correction_verified']))
        verify(e['bindings'],e['external'])
        d=dict(status='ISSUED_PROOF_REAL_CHAIN_REISSUE_CLOSED',coverage=len(live_rows),checks=len(answers),
            adopted_steps=sum(r['adopted_steps'] for r in live_rows),source_successful_chains=sum(r['source_chain_success'] for r in live_rows),
            new_solver_calls=0,new_parameter_candidates=0,counts=counts,original_acceptance_changed=False,seconds=monotonic()-begin)
        write_at(OUT,'review.json',dict(passed=True,checks=answers,source_independent_certificate_equivalence=True,
            duplicate_probability_and_loss_implementation_not_claimed=True,live_rows=live_rows))
        write_at(OUT,'decision.json',d)
        (OUT/'RESULTS.md').write_text('# 连续证书签发来源与真实链复放\n\n'
            '**错参数与合格证书重新封装的漏洞已在合成复制体中复现并修复。采用接口现在只接受当前实例现场签发、内容与摘要未变的对象。**\n\n'
            f"9项合成正反例通过；对原数值实验的{len(live_rows)}个边界、{len(answers)}份已有逐步候选重新认证，复放{d['adopted_steps']}个获准步骤。每份证书与已独立审定来源逐项相同，参数、概率及矩状态逐位一致；重新封装的相同内容证书逐一拒绝。无SLSQP重跑、无新增候选或未执行后缀。\n\n"
            '新前向、autograd、Adam预测和影子采用计入decision.json，不能称没有新增计算。全状态风险重认证复用原实现，与已独立复核证书作等价核对，不冒充第二套新的风险实现。接口采用保护针对误关联及重封装，不证明任意修改Python私有状态时仍可隔离。\n\n'
            '真实有限步纠错结果与原试验保持一致；原单步接受规则、六点3/6、全18/G8未通过、实际训练/发布/模型保存关闭保持。\n',encoding='utf-8')
    except BaseException as exc:write_at(OUT,'failure.json',dict(error=repr(exc),counts=counts,scientific_solver_repeated=False));raise
    finally:seal(OUT,e)
    print(read(OUT/'decision.json'),flush=True)

if __name__=='__main__':main()
