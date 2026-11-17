from pathlib import Path
from ..research.mainline_warm_transfer_v1.common import ROOT,BASE,read,sha,verify,write_at,seal

OUT=BASE/'artifacts/g8_full_table_window_close_v1'
PARENTS=[BASE/'artifacts/g8_table_window_review_v1',BASE/'artifacts/g8_guidance_value_development_v1',BASE/'artifacts/g8_nonzero_initial_source_v1']
DOC=BASE/'docs/G8_FULL_TABLE_WINDOW_PROGRESS_20261014.md'

def main():
    if OUT.exists():raise FileExistsError('one full window evidence close')
    bindings={};external={}
    for parent in PARENTS:
        m=read(parent/'delivery_manifest.json');verify(m['bindings'],m['external']);assert read(parent/'decision.json')['passed']
        for k,v in m['bindings'].items():
            if k in bindings:assert bindings[k]==v
            bindings[k]=v
        for k,v in m['external'].items():
            if k in external:assert external[k]==v
            external[k]=v
        bindings[(parent/'delivery_manifest.json').relative_to(ROOT).as_posix()]=sha(parent/'delivery_manifest.json')
    for p in (DOC,Path(__file__)):bindings[p.relative_to(ROOT).as_posix()]=sha(p)
    entry=dict(bindings=bindings,external=external,new_training=False,automatic_retries=0);write_at(OUT,'entry.json',entry)
    review=read(PARENTS[0]/'analysis.json');q=read(PARENTS[1]/'analysis.json');nonzero=read(PARENTS[2]/'analysis.json')
    assert review['all_rejections_correct'] and review['complete_comparisons']==14138 and nonzero['parameters_and_Adam_unchanged']
    write_at(OUT,'analysis.json',dict(zero_initialization_window_success=False,zero_initialization_attempted_batches=2,unsafe_candidates_correctly_rejected=True,source_nonzero_geometry=nonzero['geometry'],guidance_value_development=q,independent_method_calibration=False,stable_method_increment=False,analysis_originality_adjudicated=False,G8_original=False,G8_claims_closure=True))
    write_at(OUT,'decision.json',dict(passed=True,status='FULL_ZERO_WINDOW_REJECTION_AND_NEXT_INITIALIZATION_SOURCE_EVIDENCE_CLOSED',G8_original=False,goal_achieved=False,next='COMPLETE_NONZERO_FULL_NONLINEAR_WINDOW_AND_INDEPENDENT_REVIEW'))
    (OUT/'RESULTS.md').write_text(DOC.read_text(encoding='utf-8'),encoding='utf-8');seal(OUT,entry);print(dict(passed=True,G8_original=False,bindings=len(bindings)),flush=True)

if __name__=='__main__':main()
