from pathlib import Path
from ..research.mainline_warm_transfer_v1.common import ROOT,BASE,read,sha,verify,write_at,seal

OUT=BASE/'artifacts/g8_table_update_admission_close_v1'
PARENT=BASE/'artifacts/g8_table_initial_feature_proof_v1'
DOC=BASE/'docs/G8_TABLE_UPDATE_ADMISSION_PROGRESS_20261014.md'

def main():
    if OUT.exists():raise FileExistsError('append-only update admission close')
    m=read(PARENT/'delivery_manifest.json');verify(m['bindings'],m['external']);assert read(PARENT/'decision.json')['passed']
    entry=dict(bindings=dict(m['bindings']),external=m['external'],new_training=False,automatic_retries=0)
    for p in (PARENT/'delivery_manifest.json',DOC,Path(__file__)):entry['bindings'][p.relative_to(ROOT).as_posix()]=sha(p)
    write_at(OUT,'entry.json',entry)
    compact=read(BASE/'artifacts/g8_table_min_constraint_v1_2/analysis.json');source=read(BASE/'artifacts/g8_table_source_admission_v1/analysis.json');initial=read(BASE/'artifacts/g8_table_initial_feasibility_v1/analysis.json');proof=read(PARENT/'analysis.json')
    assert compact['exact_finite_full_and_min_feasibility_verified'] and compact['resource']['passed']
    assert source['actual_full_model_sampling'] and source['parameters_and_Adam_unchanged'] and len(source['source_binding_checks'])==10
    assert initial['exact_fixed_feature_strict_infeasibility_certified'] and proof['unrounded_binary_feature_strict_readout_infeasibility_certified']
    write_at(OUT,'analysis.json',dict(guard_states=7053,original_structural_rows=13890,compact_initial_rows=5692,reserved_rows=6467,resource=compact['resource'],true_online_source=source,
        first_order_initialization_diagnostic=initial,unrounded_support_proof=proof,preserved_failed_artifacts=['g8_table_min_constraint_v1','g8_table_min_constraint_v1_1'],
        full_nonlinear_constructor_passed=False,new_slsqp_calls=0,new_adoptions=0,independent_calibration=False,stable_method_increment=False,G8_original=False,G8_claims_closure=True))
    write_at(OUT,'decision.json',dict(passed=True,status='COMPACT_RESOURCE_TRUE_ONLINE_SOURCE_AND_INITIALIZATION_DIAGNOSIS_CLOSED',G8_original=False,goal_achieved=False,next='FULL_NONLINEAR_SAFE_CONSTRUCTOR_STORAGE_AND_CALLBACK_ADMISSION'))
    (OUT/'RESULTS.md').write_text(DOC.read_text(encoding='utf-8'),encoding='utf-8');seal(OUT,entry);print(dict(passed=True,G8_original=False),flush=True)

if __name__=='__main__':main()
