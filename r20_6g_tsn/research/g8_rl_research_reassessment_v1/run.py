from pathlib import Path
from hashlib import sha256
from time import monotonic
import json

BASE=Path(__file__).resolve().parents[2];ROOT=BASE.parent
PARENT=BASE/'artifacts/g8_rl_boundary_readonly_v1'
OUT=BASE/'artifacts/g8_rl_research_reassessment_v1'
REPORT=BASE/'docs/G8_RL_RESEARCH_REASSESSMENT_20261016.md'


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return sha256(p.read_bytes()).hexdigest()
def save(p,value):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2)


def main():
    started=monotonic();assert not OUT.exists()
    parent=PARENT/'delivery_manifest.json';receipt=PARENT/'final_receipt.json'
    assert read(receipt)['passed'] and read(receipt)['manifest_sha256']==sha(parent)
    bindings=dict(read(parent)['bindings']);assert len(bindings)==7489
    for name,h in bindings.items():assert sha(ROOT/name)==h,name
    registration=PARENT/'protocol_registration.json';old_registration=read(registration)
    assert old_registration['status']=='REGISTERED_NOT_EXECUTED'
    assert old_registration['oracle_information_diagnostic_only']
    learn=BASE/'research/g8_rl_exploratory_learning_v2/learn.py'
    runtime=BASE/'research/g8_rl_exploratory_learning_v2/runtime.py'
    tabular=BASE/'research/g8_rl_feedback_estimator_v1/core.py'
    ls=learn.read_text(encoding='utf-8');ts=tabular.read_text(encoding='utf-8')
    snippets=['returns=tensor(np.asarray([b[\'costs\'] for b in batch]))',
        'advantage=((returns[i]-baseline)*coeff).sum().detach()',
        'target=returns.repeat_interleave(12,0)']
    for snippet in snippets:assert snippet in ls,snippet
    assert 'if seen and not any(counts[z].values()):return PRIOR,True' in ts
    feedback_decision=read(BASE/'artifacts/g8_rl_feedback_estimator_v1/decision.json')
    assert feedback_decision['old_real_task_starts']==578 and not feedback_decision['real_training_admitted']
    sources=[BASE/'docs'/name for name in (
        'G8_THREE_ARM_VALUE_FINDINGS_20261014.md','G8_BC_CONTINUATION_FINDINGS_20261014.md',
        'G8_READONLY_CLOSURE_FINDINGS_20261015.md',
        'G8_RL_EXPLORATORY_LEARNING_V2_CLOSURE_20261015.md',
        'G8_RL_GREEDY_ATTRIBUTION_FINDINGS_20261015.md',
        'G8_RL_FRONTIER_S0_FINDINGS_20261015.md','G8_RL_PUBLIC_EXPANSION_FINDINGS_20261015.md',
        'G8_RL_FEEDBACK_ESTIMATOR_FINDINGS_20261016.md',
        'G8_RL_BOUNDARY_READONLY_ANALYSIS_20261016.md','G8_RL_BOUNDARY_ISOLATION_V1_PROTOCOL.md')]
    # Some earlier narrative reports were not inherited by the experiment manifest.
    # Bind them explicitly rather than claim they were already covered.
    additional={p.relative_to(ROOT).as_posix():sha(p) for p in sources
                if p.relative_to(ROOT).as_posix() not in bindings}
    save(OUT/'evidence_review.json',dict(passed=True,parent_bindings_verified=len(bindings),
        source_hashes={p.relative_to(ROOT).as_posix():sha(p) for p in (*sources,learn,runtime,tabular)},
        additional_narrative_sources_explicitly_bound=additional,
        preparation_inventory_correction='An initial read-only inventory assertion expected all historical narratives in the parent manifest; no output, model operation or experiment occurred before it stopped. Missing narratives are now explicitly hash-bound.',
        actual_v2_target_snippets=snippets,
        tabular_unknown_boundary_rule='if seen and not any(counts[z].values()):return PRIOR,True',
        conclusion='The tabular cutoff is not the literal return-target mechanism of real-task v2.',
        scope_caveat='Static source and frozen-results review, not a new causal intervention or performance test.',
        boundary_protocol_sha256_before=sha(BASE/'docs/G8_RL_BOUNDARY_ISOLATION_V1_PROTOCOL.md')))
    save(OUT/'decision.json',dict(analysis_only=True,
        accept_last_small_graph_closure_as_optional=True,
        boundary_protocol_still_registered_not_executed=True,
        no_more_oracle_refinement_chain_recommended=True,
        next_priority='Freeze a transferable public-feedback candidate and a fair real-task comparison specification.',
        real_training_reopened=False,
        real_comparison_conditional_on_new_deployable_candidate=True,
        no_current_candidate_automatically_qualified_by_oracle_controls=True,
        old_branch_stopped=True,real_v2_stopped=True,old_real_task_starts=578,
        G8_original=False,RL_independent_advantage_proven=False,
        current_real_task_optimality_gap='unknown',
        single_event_label_noise_established=False,
        original_registered_protocol_and_budgets_unchanged=True,
        new_paths=0,new_Q_updates=0,new_value_propagations=0,new_policy_evaluations=0,
        new_real_tasks=0,new_real_training=0))
    for name,h in bindings.items():assert sha(ROOT/name)==h,name
    for name,h in additional.items():assert sha(ROOT/name)==h,name
    assert read(registration)==old_registration
    bindings.update(additional)
    for p in (parent,receipt,REPORT,*Path(__file__).parent.glob('*.py'),*OUT.glob('*.json')):
        bindings[p.relative_to(ROOT).as_posix()]=sha(p)
    save(OUT/'delivery_manifest.json',dict(bindings=bindings,parent_manifest_sha256=sha(parent),
        historical_inputs_unchanged=True,analysis_only=True))
    for name,h in bindings.items():assert sha(ROOT/name)==h,name
    save(OUT/'final_receipt.json',dict(passed=True,verified_bindings=len(bindings),
        manifest_sha256=sha(OUT/'delivery_manifest.json'),audit_seconds=monotonic()-started,
        new_Q_updates=0,new_value_propagations=0,new_policy_evaluations=0,
        new_paths=0,new_real_tasks=0,new_real_training=0,old_real_task_starts=578))
    print(dict(passed=True,verified_bindings=len(bindings),analysis_only=True,
        no_experiments_started=True,audit_seconds=monotonic()-started),flush=True)


if __name__=='__main__':main()
