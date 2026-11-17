"""Bind successor reports/storage/reload corrections without rewriting history."""
import json
from r20_6g_tsn.experiments.stage8_constraint_active import OUT,capture
from r20_6g_tsn.experiments.stage8_constraint_final import read
from r20_6g_tsn.verification.stage7_integrity import ROOT,WORKSPACE,sha,write


def run():
    entry=capture();review=read(OUT/'review.json');audit=read(OUT/'output_audit.json')
    evaluation=read(OUT/'evaluation/review.json');reload=read(OUT/'evaluation/reload_review.json')
    if not review['valid'] or review['G8'] or not audit['passed'] or not reload['passed'] or len(reload['rows'])!=25:
        raise ValueError('technical evidence incomplete')
    if any(sha(ROOT/path)!=value for path,value in review['input_hashes'].items()):raise ValueError('review input modified')
    if evaluation['independent_counts']['decisions']!=audit['independently_recomputed_decisions'] or evaluation['independent_counts']['batches']!=audit['independently_recomputed_batches']:
        raise ValueError('independent counter mismatch')
    if any(sha(WORKSPACE/path)!=value for path,value in audit['replay_hashes'].items()):raise ValueError('audit replay changed')
    files=[WORKSPACE/'docs/STAGE8_CONSTRAINT_ACTIVE_RESULTS.md',WORKSPACE/'docs/STAGE8_CONSTRAINT_ACTIVE_EXECUTION_INDEX.md',
        WORKSPACE/'tests/test_stage8_constraint_storage.py']
    files += [ROOT/'tools'/n for n in ('audit_constraint_active_feasibility.py','audit_constraint_active_outputs.py',
        'replay_constraint_active_compact.py','repeat_constraint_active_checkpoints.py','summarize_constraint_active.py','finalize_constraint_active.py')]
    files += [OUT/n for n in ('output_audit.json','physical_SLA_certificate.json','output_audit_run.txt','training_run.txt','evaluation_run.txt',
        'ordinary_tests.txt','formal_tests.txt','evaluation/reload_review.json','evaluation/reload_representation_error.json')]
    for j in range(4):files += [OUT/f'evaluation/shard{j}.json',OUT/f'evaluation_shard{j}.txt']
    for seed in (42,7,19,101,202):files += [OUT/f'evaluation/reload_seed{seed}.json',OUT/f'reload_seed{seed}.txt']
    completion=dict(completed=True,G1_G7=True,G8=False,technical_valid=True,protected_files=len(entry['hashes']),
        independent_VQ_supported=review['independent_VQ_supported'],stop_VQ_optimization=review['stop_VQ_optimization'],
        review_sha256=sha(OUT/'review.json'),evidence={path.relative_to(ROOT).as_posix():sha(path) for path in files},
        research_scope='conditional positive means, no stable independently attributed constraint benefit; no extra training/search',
        title_and_previous_evidence_unchanged=True)
    if (OUT/'completion_manifest.json').exists():raise ValueError('already finalized')
    write(OUT/'completion_manifest.json',completion)
    print(json.dumps({k:v for k,v in completion.items() if k!='evidence'},ensure_ascii=False,indent=2))


if __name__=='__main__':run()
