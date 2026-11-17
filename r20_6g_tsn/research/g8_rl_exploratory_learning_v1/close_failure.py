"""Read-only closure after the mandatory runtime stop; no retry or update."""
from pathlib import Path
from fractions import Fraction as F
import json
import numpy as np
import torch
from .common import *
from ..g8_rl_public_expansion_v1.model import PublicExpansion
from ..g8_rl_real_interface_v1.runtime import PublicRequest
from ..g8_rl_public_expansion_v1.common import request
from ..g8_legal_choice_review_v1.run import from_packets
from ..g8_relation_table_v1_2.run import restore
from ..stage8c4n.structure import safety
from ...model.config import load_model_config


def main():
    assert (OUT/'failure.json').exists() and not REPORT.exists()
    failure=read(OUT/'failure.json');assert failure['stop_entire_experiment'] and failure['no_automatic_retry']
    bindings=read(OUT/'entry.json')['bindings']
    for name,digest in bindings.items():assert sha(ROOT/name)==digest
    counters=sorted((OUT/'counter').glob('*.json'));completed=sorted((OUT/'completed').glob('*.json'))
    assert len(counters)==33 and len(completed)==32
    assert read(counters[-1])['label']=='train/noVQ/42/1'
    assert not (OUT/'weights').exists() and not (OUT/'private_validation_tapes.json').exists()
    model=load_model_config(require_verified_gates=False);tapes=read(OUT/'private_train_tapes.json')
    decisions=decodes=0
    for path in completed:
        record=read(path);assert record['metadata']['kind']=='baseline' and record['metadata']['split']=='train'
        tr=load(ROOT/record['path']);assert sha(ROOT/record['path'])==record['sha256']
        values=from_packets(tr['packet_outcomes'],tr['metrics'])
        assert all(values[k]==F(record['values'][k]) for k in KEYS)
        tape=tapes[record['metadata']['index']]
        for e in tr['actual_decodes']:
            assert e['success']==tape['private_TB_outcomes'][e['packet_id']][e['attempt']-1];decodes+=1
        for row in tr['actions']:
            obs,ctx=restore(row['observation'],row['context']);view=safety(model,obs,ctx,use_dominance=False)
            assert row['action'] in [a for a,b in zip(view.actions,view.h_mask) if b]
            assert all(q['generation']<=ctx.tick for q in row['history'])
            decisions+=1
    tr=load(OUT/'runs/baseline/train/tape0.json.gz')
    start=next(j for j,row in enumerate(tr['actions']) if row['tick']>=32*30720 and sum(row['legal'])>=2)
    data=request(tr['actions'][start],start,start,tapes[0]['horizon_ticks'])
    # Match the in-memory scheduler schema (tuples), without executing an engine.
    data['actions']=tuple(data['actions']);data['legal']=tuple(data['legal'])
    obs,ctx=restore(data['observation'],data['context']);view=safety(model,obs,ctx,use_dominance=False)
    content_same=(tuple(view.actions)==tuple(data['actions']) and tuple(view.h_mask)==tuple(data['legal']))
    assert content_same
    try:PublicExpansion(model).update(data,tr['actions'][start+11]['tick'])
    except AssertionError:reproduced=True
    else:raise AssertionError('original type failure not reproduced')
    payload=json.dumps(data,sort_keys=True,separators=(',',':'));normalized=PublicRequest(payload).data()
    ob,ct,v,ff,event=PublicExpansion(model).update(normalized,tr['actions'][start+11]['tick'])
    assert event['independent_H_equal'] and event['candidate_coverage_complete']
    assert tuple(v.actions)==tuple(data['actions']) and tuple(v.h_mask)==tuple(data['legal'])
    feature_checks=[]
    for seed in SEEDS:
        nets=Networks(seed);before=parameter_hash(nets.actor)
        for arm in ARMS:
            x,s=features(ob,ct,v,normalized['history'],normalized['baseline_action'],0,arm)
            with torch.no_grad():prob=nets.probabilities(torch.tensor(x,dtype=torch.float64),torch.tensor(v.h_mask,dtype=torch.bool))
            assert v.actions[int(prob.argmax())]==normalized['baseline_action']
            assert np.isfinite(x).all() and np.isfinite(s).all()
            feature_checks.append(dict(seed=seed,arm=arm,candidate_shape=list(x.shape),greedy_initial_recent=True))
        assert before==parameter_hash(nets.actor)
    patch='''*** Proposed correction only; not applied to the frozen failed run ***
--- research/g8_rl_exploratory_learning_v1/runtime.py
+++ research/g8_rl_exploratory_learning_v1/runtime.py
@@
-from ..g8_rl_real_interface_v1.runtime import validate,accepted
+from ..g8_rl_real_interface_v1.runtime import PublicRequest,validate,accepted
@@
             data.update(decision=j,baseline_action=row['action'],window_slot=j-self.start,public_session_end=self.horizon)
+            payload=json.dumps(data,sort_keys=True,separators=(',',':'))
+            data=PublicRequest(payload).data()
             validate(data);obs,restored,view,ff,event=self.expansion.update(data,self.last)
'''
    (OUT/'proposed_correction.patch').write_text(patch,encoding='utf-8')
    diagnostic=dict(failure_reproduced_without_environment=True,root=start,
        original_actions_type='tuple',expected_actions_type='list',action_and_H_contents_identical=True,
        normalization_keeps_H_check=True,normalized_request_passed=True,feature_checks=feature_checks,
        post_failure_environment_executions=0,post_failure_optimizer_updates=0,
        correction_applied_to_failed_sources=False,new_training_updates=0)
    write(OUT/'read_only_failure_diagnostic.json',diagnostic)
    models=[dict(seed=s,arm=a,completed_training_episodes=0,optimizer_updates=0,
        started_training_episodes=int(s==42 and a=='noVQ'),training_feasibility=None,
        final_training_metrics=None,validation_metrics=None,generalization_gap=None,single_sample_dependency=None)
        for s in SEEDS for a in ARMS]
    result=dict(status='stopped_on_mechanism_error_before_first_policy_action',mechanism16_passed=False,
        stopped_at_seed=42,stopped_at_arm='noVQ',stopped_at_episode=1,
        started_executions=33,complete_executions=32,incomplete_executions=1,
        completed_training_episodes=0,optimizer_updates=0,baseline_decisions_checked=decisions,
        baseline_decode_checks=decodes,run_elapsed_seconds=failure['elapsed_seconds'],
        validation_started=False,generalization_evaluable=False,single_sample_dependency_evaluable=False,
        RL_advantage_established=False,RL_value_conclusion='not evaluated; implementation failure',
        old_branch_remains_stopped=True,old_weights_unchanged=True,automatic_retry=False,
        counts_failed_attempt_against_budget=True,remaining_started_execution_allowance=547,G8_original=False)
    write(OUT/'model_statuses.json',models);write(OUT/'decision.json',result)
    text=f'''# 探索性小规模学习：机制故障停止报告

2026-10-15。**本次在首个学习回合、首个受控动作前触发公开请求格式断言，已严格停止，没有自动修补重试。** 这是新增接口的实现错误，不是RL性能结果。题目、物理场景和旧有限分支停止状态保持，原G8仍未通过。

## 授权范围与实际执行

原计划为3种子、无显式VQ/有VQ状态两臂，每模型先16回合机制检查，通过后最多64回合；总580次完整执行、30分钟。为了同权重泛化评价，执行前将初始贪心F设为与recent恒等并复用基准，预留48次最终训练侧复测。该预算分配已写入执行前协议。

实际完成32条新训练坐标的recent基准。第33次执行为noVQ/seed42/episode1，在32ms后第一个控制根进入状态扩展时中止。**完成学习回合0、actor更新0、critic更新0；其余模型未开始回合。** 没有最终权重、验证集结果、确认集访问或最好检查点选择。

计数为32次完整执行+1次未完整执行，已启动共33次；失败尝试也计预算。实验运行到故障为{failure['elapsed_seconds']:.3f}秒，未超580次/30分钟上限。没有把失败尝试删除、改名或不计费。

## 原因与只读复核

原recent调度器在内存中把actions和legal保存为元组。已核验扩展器使用JSON边界的数据格式，将重算结果转成列表后比较。新增学习接口遗漏了JSON序列化/反序列化，直接把元组传入扩展器；因此动作内容和H完全相同，仍因容器类型不同触发断言。

只读复核从同一外生样本的已完成recent轨迹取首个控制状态，恢复实时元组格式后重现断言；再经既有不可变PublicRequest边界规范化后通过。动作与H内容前后相同，独立H检查没有放宽。三个种子、两种特征的有限值和初始贪心recent检查也通过，但没有执行新环境或更新参数。

**已准备最小修正补丁，但未应用于冻结的失败源，也未重启训练。** 修复只恢复原有请求规范化边界，不删除或忽略H断言。一次只读输入检查不能保证后续16回合机制门会通过。

已独立核对32条recent基准、{decisions}份合法因果决策、{decodes}次固定解码和完整业务结算。原始源、物理配置、旧权重及此前证据哈希不变。

## 用户要求的结果目前能报告什么

|种子|无VQ完整训练回合|有VQ完整训练回合|最终策略可行性|泛化差距|单一样本依赖|
|---|---:|---:|---|---|---|
|42|0（启动1次未完成）|0|未评估|未评估|未评估|
|43|0|0|未评估|未评估|未评估|
|44|0|0|未评估|未评估|未评估|

32条recent基准的合法性和完整结算已通过，不能替代学习政策可行性。前16回合检查没有完成，因此不继续17–64；不能把未评估填写为0、无差距或无依赖，也不能用该实现故障支持或否定RL优势。

## 停止条件与后续边界

已触发执行前协议的“机制错误/未完整结算立即停止整个试验，不修补后重新训练追正号”条件。本次只做失败取证和修正方案准备，不自动重试、不换随机源、不改目标与评价。

若另行登记修复后的运行，应先做覆盖实时请求边界的集成机制核查，并继续计入此次失败成本；当前原授权上限内还剩547次已启动执行额度。原计划的剩余548次不能不改预算分配就直接续跑。任何新运行需要明确版本、执行计数和停止规则，不能把这次失败从研究记录中抹去。

协议：[G8_RL_EXPLORATORY_LEARNING_V1_PROTOCOL.md](G8_RL_EXPLORATORY_LEARNING_V1_PROTOCOL.md)。本报告与`failure.json`、`decision.json`、`model_statuses.json`、`read_only_failure_diagnostic.json`、`proposed_correction.patch`共同保存在`artifacts/g8_rl_exploratory_learning_v1`。旧分支继续停止，原G8未通过。
'''
    REPORT.write_text(text,encoding='utf-8')
    for name,digest in bindings.items():assert sha(ROOT/name)==digest
    for p in (REPORT,*Path(__file__).parent.glob('*.py'),*OUT.rglob('*')):
        if p.is_file():bindings[p.relative_to(ROOT).as_posix()]=sha(p)
    write(OUT/'delivery_manifest.json',dict(bindings=bindings,stopped_on_error=True,started_executions=33,
        complete_executions=32,training_updates=0,automatic_retry=False,old_branch_remains_stopped=True,G8_original=False))
    print(result,flush=True);print(REPORT,flush=True)


if __name__=='__main__':main()
