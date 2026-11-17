from pathlib import Path
from fractions import Fraction as F
from ..research.mainline_warm_transfer_v1.common import ROOT,BASE,read,sha,verify,write_at,seal

OUT=BASE/'artifacts/g8_relation_primary_close_v1'
PARENT=BASE/'artifacts/g8_table_primary_target_v1'
DOC=BASE/'docs/G8_RELATION_PRIMARY_PROGRESS_20261014.md'

def main():
    if OUT.exists():raise FileExistsError('append-only evidence close')
    m=read(PARENT/'delivery_manifest.json');verify(m['bindings'],m['external']);assert read(PARENT/'decision.json')['passed']
    entry=dict(bindings=dict(m['bindings']),external=m['external'],new_training=False,automatic_retries=0)
    for p in (PARENT/'delivery_manifest.json',DOC,Path(__file__)):entry['bindings'][p.relative_to(ROOT).as_posix()]=sha(p)
    write_at(OUT,'entry.json',entry)
    cross=read(BASE/'artifacts/g8_relation_table_cross_v1_2/analysis.json');derivative=read(BASE/'artifacts/g8_table_derivative_v1/analysis.json');primary=read(PARENT/'analysis.json')
    assert cross['conflicting_table_groups']==[] and cross['query_architecture_forced_regret_cases']==[]
    assert derivative['ordinary_autograd_calls']==180 and derivative['completed_state_module_positions']==42120
    assert primary['conditional_primary_increment_verified'] and not primary['stable_method_increment_verified']
    negative=primary['old_negative_example']['primary']
    assert F(negative[0]['expected']['mean_positive_excess'])==F(379,800)
    assert F(negative[0]['expected']['worst_flow'])==F(319,400)
    assert F(negative[2]['expected']['mean_positive_excess'])==F(23,40)
    assert F(negative[2]['expected']['worst_flow'])==1
    raw=cross['full_raw_workspace_estimate'];assert raw['workspace']+raw['jacobian']>cross['worker_memory_limit']
    write_at(OUT,'analysis.json',dict(table_states=7020,legal_policy_rows_per_position=12875,all_column_positions=3,ordinary_autograd_calls=180,old_three_candidate_states=12,new_primary_state=1,raw_memory_exceeds_3GiB=True,conditional_modeling_task_relevance=True,stable_method_increment=False,independent_calibration=False,analysis_originality_adjudicated=False,new_solver_calls=0,new_optimizer_steps=0,new_adoptions=0,G8_original=False,G8_claims_closure=True))
    write_at(OUT,'decision.json',dict(passed=True,status='RELATION_INFORMATION_DERIVATIVES_AND_CONDITIONAL_PRIMARY_EVIDENCE_CLOSED',G8_original=False,goal_achieved=False,next='EQUIVALENT_RISK_RESOURCE_AND_TRUE_ONLINE_UPDATE_ADMISSION'))
    (OUT/'RESULTS.md').write_text(DOC.read_text(encoding='utf-8'),encoding='utf-8')
    seal(OUT,entry);print(dict(passed=True,G8_original=False,bindings=len(read(OUT/'delivery_manifest.json')['bindings'])),flush=True)

if __name__=='__main__':main()
