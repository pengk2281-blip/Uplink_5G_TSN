"""Read-only closure of prospective transfer and exact original G8 mapping."""
from pathlib import Path
from time import monotonic
from fractions import Fraction as F
import numpy as np,torch
from .mainline_warm_transfer_v1.common import ROOT,BASE,OUT as SOURCE,PREP,CONTROL,read,sha,verify,write_at,save_at,seal,CELLS,EPOCHS
from .mainline_continuous_full18_v1_1.review import arrays
from .mainline_continuous_full18_v1_1.runtime import terminal
from .mainline_behavior_contract_review_20261008.common import load_metadata
from .mainline_safe_witness_trial_v1.method import interior_start
OUT=BASE/'artifacts/mainline_warm_transfer_close_v1'
G8DOC=BASE/'docs/G8_CURRENT_CORRECTION_EVIDENCE_20261014.md'

def main():
    if OUT.exists():raise FileExistsError('one read-only transfer closure')
    begin=monotonic();m=read(SOURCE/'delivery_manifest.json');verify(m['bindings'],m['external'])
    files=[SOURCE/'delivery_manifest.json',Path(__file__),G8DOC,BASE/'docs/G8_FORMAL_ADJUDICATION.md',
           BASE/'docs/R16到Rel20_分阶段执行计划_20260930.md',BASE/'artifacts/g8_claims_adjudication/decision.json']
    e=dict(bindings=dict(m['bindings']),external=m['external'])
    for p in files:
        k=p.relative_to(ROOT).as_posix();h=sha(p)
        if k in e['bindings']:assert e['bindings'][k]==h
        e['bindings'][k]=h
    write_at(OUT,'entry.json',e)
    try:
        d=read(SOURCE/'decision.json');assert d['passed'];review=read(SOURCE/'review.json');seed=read(SOURCE/'seed_review.json')
        meta,_=load_metadata();answers=[];primary={};retention=[];steps=[]
        for cell in read(SOURCE/'execution.json')['completed']:
            result=read(SOURCE/f'cells/{cell}.json');last=None;stages=[]
            for b in result['batches']:
                for role in b['path_attempted']:
                    leaf=SOURCE/'windows'/cell/f"batch{b['epoch']:02d}/origins"/cell/role
                    o=arrays(leaf/'origin.npz');prop=arrays(leaf/f'proposals/{cell}.npz');record=read(leaf/'adoption.json');s=read(leaf/'seed_selection.json')
                    basis=arrays(leaf/'solver/basis.npz');plan=read(leaf/'solver/plan.json');solver=read(leaf/'solver/solver.json');stages.extend(solver['stages'])
                    guard=plan['interior_guard']['guard'];adam=o['Adam_delta']/float(torch.tensor(o['Adam_delta']).norm())
                    if s['kind']=='CURRENT_ADAM':assert np.array_equal(basis['seed'],interior_start(adam,guard))
                    else:
                        origin=arrays(leaf/'seed_source.npz');assert s['guard']==guard and np.array_equal(origin['current_Adam'],adam)
                        assert np.array_equal(basis['seed'],interior_start(origin['direction'],guard))
                    steps.append(dict(cell=cell,epoch=b['epoch'],role=role,seed=s['kind'],iterations=solver['iterations'],
                        adopted=record['adopted'],status=record['status'],shared_iterations=record['shared_iteration_cost']))
                    if record['adopted']:last=prop
            final=arrays(SOURCE/f'final/{cell}.npz')
            if last is not None:
                assert np.array_equal(final['theta'],last['stored_parameters'])
                for b in result['batches']:
                    if not b['success'] or b['status']=='NO_ERROR_HOLD':continue
                    goal=read(SOURCE/'windows'/cell/f"batch{b['epoch']:02d}/targets"/f'{cell}.json');t=goal['target'];z=last['logits_after']
                    gap=min(F(float(z[t['global_index'],t['q']]))-F(float(z[t['global_index'],j])) for j in t['bad'])
                    retention.append(dict(cell=cell,epoch=b['epoch'],gap=str(gap),pass_original_terminal=terminal(z,t,goal['original_terminal_positive_margin'],meta)))
            rest=sum(s['iterations'] for s in stages if s['stage']=='restoration');target=sum(s['iterations'] for s in stages if s['stage']=='target_progress')
            assert rest+target==result['counts']['continuous_iterations']
            counts=result['counts']
            for k,n in counts.items():primary[k]=primary.get(k,0)+n
            answers.append(dict(cell=cell,method='指导PPO' if cell.startswith('B4') else '无回报闭环监督',
                completed_batches=len(result['batches']),window_success=result['window_success'],iterations=counts['continuous_iterations'],
                restoration_iterations=rest,target_iterations=target,parameter_evaluations=counts['parameter_evaluations'],jacobian_evaluations=counts['jacobian_evaluations'],
                adopted_steps=sum(len(b['path_adopted']) for b in result['batches']),unexecuted_batches=result['unexecuted_batches'],
                no_error_holds=sum(b['status']=='NO_ERROR_HOLD' for b in result['batches']),
                stops=[b.get('stop') for b in result['batches'] if not b['success']],supervision=read(SOURCE/f'supervision/{cell}.json')))
        original=read(BASE/'artifacts/g8_claims_adjudication/decision.json');assert original['G8_original'] is False and original['G8_claims_closure'] is True
        warm_by_cell={cell:sum(s['cell']==cell and s['seed']=='PREVIOUS_ACCEPTED_SAME_BATCH_DIRECTION' for s in steps) for cell in CELLS}
        a=dict(rows=answers,steps=steps,warm_steps_by_cell=warm_by_cell,primary_counts=primary,independent_review=review,warm_seed_review=seed,
            retention=retention,retained=sum(r['pass_original_terminal'] for r in retention),completed_targets=len(retention),
            G8_original=False,G8_claims_closure=True,source_original_G8_rule_verbatim='建模贡献由额外状态信息及其可识别性支持；方法贡献由等状态/等预算/独立校准消融支持；分析贡献只有形成独立的新性质后再判定。没有稳定独立增量时，保留可复核结果并修改贡献主张。',
            learning_benefit_verified=False,amortization_benefit_verified=False,closed_loop_benefit_verified=False,RL_independent_necessity_verified=False,
            prospective_transfer_after_B5_method_selection=True,performance_ablation=False,online_trajectories_generated=False,
            scientific_native_costs_not_increased_by_closure=True,source_pipeline_seconds=d['seconds'])
        write_at(OUT,'analysis.json',a)
        write_at(OUT,'decision.json',dict(passed=True,status='CROSS_BRANCH_THREE_BATCH_AND_G8_MAPPING_CLOSED',
            windows_attempted=d['attempted_windows'],windows_completed=d['completed_windows'],window_successes=d['window_successes'],
            batches_completed=d['completed_batches'],registered_batches=d['registered_batches'],independent_review_passed=True,
            G8_original=False,G8_claims_closure=True,new_training_permission=False,new_network_and_solver_calls_in_closure=0,seconds=monotonic()-begin))
        lines=['# 跨分支三批次连续纠错与G8证据映射','',
            f"**两个固定窗口首次验证，完成{d['completed_batches']}/6批次；三个批次全部完成的窗口{d['window_successes']}/2。** 方法在B5诊断后固定，本轮B4种子7及B6种子19未参与暖初值诊断。每窗口仍共享200次迭代和1000参数/导数/标量评价，最多16步，未按批次重开预算。",'',
            '|窗口|方法|批次完成|共享迭代|恢复/目标|参数/导数|采用步数|窗口通过|','|---|---|---:|---:|---:|---|---:|---|']
        for r in answers:lines.append(f"|{r['cell']}|{r['method']}|{r['completed_batches']}/3|{r['iterations']}|{r['restoration_iterations']}/{r['target_iterations']}|{r['parameter_evaluations']}/{r['jacobian_evaluations']}|{r['adopted_steps']}|{r['window_success']}|")
        lines+=['',f"独立复核覆盖{review['independent_state_comparisons']}条状态比较，候选{len(review['checks'])}份、累计证书{len(review['cumulative_checks'])}份，暖方向来源{len(seed['checks'])}步。窗口末点已完成目标保持{a['retained']}/{a['completed_targets']}；真实无错误保持分支覆盖{sum(r['no_error_holds'] for r in answers)}批，合成覆盖另计。19项新增三批次/总结正反例预检通过，原28项窗口与12项方向预检证据继承。",'',
            '首批使用原批次，后两批分别使用原索引奇数和偶数位置；两者在原索引位置上互斥且完整划分，允许原teacher采样ID本身重复。B4每个后续批次oldlogp重新锚定当前策略，优势、动作和价值目标仍是历史记录。底层7680教师状态保持。这是历史代理的持续切换，不是新的在线轨迹或新on-policy训练。','',
            f"真实暖初始化分支覆盖：{warm_by_cell}。每批只用一步完成时保持冷初始化，不为覆盖强行拆步；暖分支覆盖0的方法不能称为真实暖启动已经验证。",'',
            '**结果意义：** 新增证据针对安全纠错器在不同损失分支及连续批次中的可迁移性。只有每步实际完整认证、相邻参数/矩状态绑定和批次累计保护通过时采用，不依靠末点裁剪。它不证明未来未见状态的安全、普遍预算充分性或全局最短纠错路径；不同种子和分支也不是同条件性能消融。','',
            '**原G8仍不能通过；限缩贡献结项已通过。** 原G8要求额外状态可识别性、等状态/预算/独立校准消融和独立新分析性质。本轮没有增加这三类正向创新认证证据。B5是BC，B6不使用回报；B4分支能够纠错也不能独立归因给RL回报。恢复变快不是学习收益、teacher调用摊销或闭环SLA收益。', '',
            f"原正式状态保持G8_original=false、G8_claims_closure=true；算法效果与原创性不由证书数量自动成立。实际Learner.update、Adam.step、发布、模型保存、新教师查询与环境推进0。完整原文对应和已采用限缩审定见[G8说明](../../docs/G8_CURRENT_CORRECTION_EVIDENCE_20261014.md)。",'',
            f"完成窗口的主工作政策前向{primary.get('policy_forward_batches',0)}批/{primary.get('policy_forward_states',0)}状态、价值前向{primary.get('value_forward_batches',0)}批/{primary.get('value_forward_states',0)}状态，autograd{primary.get('autograd_calls',0)}次。独立复核前向与梯度在analysis.json分列；新管线执行至决定{d['seconds']:.3f}秒，独立复核{review['seconds']:.3f}秒。资源中断窗口的未完成计数单独见原监督日志，不混入完成窗口计数。源记录和失败/停止证据全部保持。",'',
            '**下一步：** 若连续历史窗口通过，优先核对在线批次中动作、概率锚点、优势及价值目标的同轨迹来源，进行可回滚的影子集成准入验证。若预算或安全停止，先分析已执行前缀并保持未执行后缀为未知。欲认证原正向G8，还须另行冻结贡献假设及等条件性能消融，不能使用已读认证数据反馈开发或改判旧失败。','']
        (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8');verify(e['bindings'],e['external']);seal(OUT,e)
    except BaseException as exc:
        write_at(OUT,'failure.json',dict(error=repr(exc)))
        if not (OUT/'delivery_manifest.json').exists():seal(OUT,e)
        raise
    print(read(OUT/'decision.json'),flush=True)

if __name__=='__main__':main()
