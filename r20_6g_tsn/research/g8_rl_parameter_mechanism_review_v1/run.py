from pathlib import Path
from fractions import Fraction as F
from ..g8_rl_real_interface_v1.common import BASE,ROOT,read,write,sha
from ...model.config import load_model_config

OUT=BASE/'artifacts/g8_rl_parameter_mechanism_review_v1'
REPORT=BASE/'docs/G8_RL_PARAMETER_MECHANISM_REVIEW_20261015.md'
ATTACHMENT=Path('C:/Users/KPP/.codex/attachments/93f2e5fa-a32b-4cd5-bf49-65394cc23b12/已粘贴的文本.txt')


def main():
    assert not OUT.exists()
    parent=BASE/'artifacts/g8_rl_certified_diagnostic_v1/delivery_manifest.json'
    bindings=dict(read(parent)['bindings'])
    for n,h in bindings.items():assert sha(ROOT/n)==h
    settings=read(BASE/'configs/stage8c3c.json');profile=read(BASE/'configs/study_profile.json')['parameters']
    model=load_model_config(require_verified_gates=False)
    clocks=[F(w.start_tick,model.ticks_per_ms) for w in model.windows]
    intervals=[b-a for a,b in zip(clocks,clocks[1:])]+[F(model.calendar_period_ticks,model.ticks_per_ms)+clocks[0]-clocks[-1]]
    contracts={k:dict(period_ms=F(v['period_ticks'],settings['ticks_per_ms']),deadline_ms=F(v['deadline_ticks'],settings['ticks_per_ms']),
        epsilon=v['epsilon'],eta_time=v['eta_time']) for k,v in settings['contracts'].items() if k in ('A','B')}
    assert contracts['A']['period_ms']==2 and contracts['B']['period_ms']==4
    cycle=F(settings['receiver_cycle_ticks'],settings['ticks_per_ms']);delay=F(settings['receiver_delay_ticks'],settings['ticks_per_ms'])
    assert cycle==delay==F(1,8) and len(clocks)==2
    common=(BASE/'research/g8_rl_exploratory_learning_v2/common.py').read_text(encoding='utf-8')
    learn=(BASE/'research/g8_rl_exploratory_learning_v2/learn.py').read_text(encoding='utf-8')
    assert 'torch.nn.Linear(50,32)' in common and 'torch.nn.Linear(33,32)' in common
    assert 'teacher' not in learn and 'guideloss' not in learn
    facts=dict(receiver_cycle_ms=str(cycle),receiver_delay_ms=str(delay),report_source_type=settings['report_source_type'],
        contracts={k:{a:str(v) if isinstance(v,F) else v for a,v in d.items()} for k,d in contracts.items()},
        UL_start_ms=[str(v) for v in clocks],UL_intervals_ms=[str(v) for v in intervals],
        radio_budget_bits=[v.budget_bits for v in model.windows],PDU_bits=model.pdu_bits(20),
        physical_parameters={k:profile[k] for k in ('available_rb_budget','max_attempts','tb_error_probability','error_correlation',
            'cqf_cycle_ms','cqf_buffer_capacity_packets','access_mechanism')},
        current_candidate_features=50,current_global_features=33,current_total_parameters=3430,
        current_episodes_per_model=64,current_candidate_updates_per_model=8,current_batch_size=8,
        current_teacher_loss=False,current_objective='complete time cost with four side metrics, J separate',
        unchanged_previous_real_task_started=read(BASE/'artifacts/g8_rl_exploratory_learning_v2/decision.json')['counts']['cumulative_started'],
        new_environment_executions=0,new_training_updates=0,new_planning_calls=0)
    claims=[
        dict(id=1,claim='Z/Y更新仅每4ms且缺年龄',verdict='incorrect or partly outdated',evidence=['configs/stage8c3c.json','structured_rl/observer.py','research/g8_rl_exploratory_learning_v2/common.py']),
        dict(id=2,claim='84维代表所有当前RL表示',verdict='version conflation',evidence=['research/g8_rl_exploratory_learning_v2/common.py','docs/G8_RL_GREEDY_ATTRIBUTION_FINDINGS_20261015.md']),
        dict(id=3,claim='PER估计可帮助当前iid已知p',verdict='conditional hypothesis; no present gain established',evidence=['configs/study_profile.json','docs/G8_DRIFT_SENSITIVITY_FINDINGS_20261014.md']),
        dict(id=4,claim='当前仍需将奖励对齐J',verdict='outdated objective; corrected earlier',evidence=['docs/G8_REWARD_ALIGNMENT_FINDINGS_20261014.md','research/g8_rl_exploratory_learning_v2/common.py']),
        dict(id=5,claim='当前0.2指导占20%梯度',verdict='wrong version and invalid gradient inference',evidence=['rl_training/stage8c4n_learning.py','research/g8_rl_exploratory_learning_v2/learn.py']),
        dict(id=6,claim='资源动作是唯一独立价值方向',verdict='unsupported exclusivity; changes control problem',evidence=['docs/MODEL_BOUNDARY.md','docs/G8_RL_FRONTIER_S0_FINDINGS_20261015.md']),
        dict(id=7,claim='参数太少解释RL差距',verdict='not established',evidence=['docs/G8_THREE_ARM_VALUE_FINDINGS_20261014.md']),
        dict(id=8,claim='尚未尝试BC起点RL',verdict='contradicted by completed experiment',evidence=['docs/G8_REWARD_ALIGNMENT_FINDINGS_20261014.md','docs/G8_BC_CONTINUATION_FINDINGS_20261014.md']),
        dict(id=9,claim='在线适应是RL独占理论优势',verdict='unsupported exclusivity',evidence=['docs/G8_LOAD_DRIFT_FINDINGS_20261015.md']),
        dict(id=10,claim='改约束RL仍是尚未开始的新方向',verdict='partly implemented; present method not CPO',evidence=['research/g8_rl_exploratory_learning_v2/learn.py']),
        dict(id=11,claim='recent=oracle证明当前策略全局最优',verdict='invalid inference',evidence=['docs/G8_LOAD_DRIFT_FINDINGS_20261015.md','docs/G8_REMAINING_GAP_ANALYSIS_20261015.md']),
        dict(id=12,claim='改进点很多因此RL优势被隐藏',verdict='not identifiable from existing evidence',evidence=['docs/G8_RL_GREEDY_ATTRIBUTION_FINDINGS_20261015.md','docs/G8_RL_CERTIFIED_DIAGNOSTIC_FINDINGS_20261015.md'])]
    write(OUT/'facts.json',facts);write(OUT/'claim_review.json',claims)
    evidence={ROOT/path if path.startswith('rl_training/') else BASE/path for claim in claims for path in claim['evidence']}
    evidence.update((BASE/'model/config.py',BASE/'configs/stage8c3c.json',BASE/'structured_rl/observer.py',
        BASE/'research/stage8c4n/structure.py',
        BASE/'docs/assessment_20260930/paper_sources/A_Joint_Flow_Scheduling_Scheme_for_the_Uplink_of_5G-TSN_in_Industrial_Internet_of_Things_Systems.txt',
        REPORT,parent,*Path(__file__).parent.glob('*.py')))
    for n,h in bindings.items():assert sha(ROOT/n)==h
    for p in evidence:
        assert p.is_file();name=p.relative_to(ROOT).as_posix()
        if name in bindings:assert bindings[name]==sha(p)
        bindings[name]=sha(p)
    write(OUT/'review.json',dict(passed=True,prior_bindings_unchanged=True,prior_binding_count=len(read(parent)['bindings']),
        input_attachment_sha256=sha(ATTACHMENT),new_environment_executions=0,new_training_updates=0,new_planning_calls=0,
        previous_real_task_count=578,old_branch_remains_stopped=True,old_v2_stop_unchanged=True,
        frozen_gate_decision_not_modified=True,updated_interpretation='random-training feasibility is not generally necessary for greedy-deployment feasibility',
        RL_advantage_established=False,real_task_headroom='unknown',G8_original=False))
    for p in OUT.rglob('*'):
        if p.is_file():bindings[p.relative_to(ROOT).as_posix()]=sha(p)
    write(OUT/'delivery_manifest.json',dict(bindings=bindings,external_input=dict(path=str(ATTACHMENT),sha256=sha(ATTACHMENT)),
        report=str(REPORT),new_environment_executions=0,new_training_updates=0))
    print(dict(report=str(REPORT),prior_bindings_checked=len(read(parent)['bindings']),claims_reviewed=len(claims),facts=facts),flush=True)


if __name__=='__main__':main()
