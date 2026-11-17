"""Read-only historical protection and versioned no-training research receipt."""
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
REPO=ROOT.parent
OUT=ROOT/'artifacts/stage8c2'
sys.path.insert(0,str(REPO))
from r20_6g_tsn.check_migration import load_profile,load_stage_status,validate,verified_gate


def load(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def semantic_math_hash(data):
    copy=json.loads(json.dumps(data))
    for case in copy['cases']:case.pop('CPU_seconds',None)
    return hashlib.sha256(json.dumps(copy,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode('utf-8')).hexdigest()


def main():
    entry=load(OUT/'entry.json')
    changes=[]
    for relative,want in entry['hashes'].items():
        p=(REPO/relative).resolve()
        if REPO.resolve() not in p.parents or not p.is_file() or sha(p)!=want:
            changes.append(relative)
    status=load_stage_status()
    gates={f'G{i}':verified_gate(i,status) for i in range(1,9)}
    provenance=validate(load_profile())
    math=load(OUT/'exact_cases.json');kernel=load(OUT/'kernel_crosscheck.json')
    sources=load(OUT/'source_review.json');business=load(OUT/'business_contract.json')
    source_errors=[]
    for r in sources['inherited_sources']+sources['additional_sources']:
        if r.get('retrieved'):
            p=(REPO/r['path']).resolve()
            if not p.is_file() or sha(p)!=r['sha256']:source_errors.append(r['id'])
    scripts=sorted((ROOT/'research/stage8c2').glob('*.py'))
    for p in scripts:ast.parse(p.read_text(encoding='utf-8'))
    old=load(ROOT/'artifacts/stage8b_idle_audit/review.json')
    repeat=load(OUT/'reproducibility.json')
    checks=dict(protection=not changes,G1_G7=all(gates[f'G{i}'] for i in range(1,8)),G8_false=not gates['G8'],
                provenance=not provenance,sources=not source_errors,
                independent_exact=all(c['passed'] for c in math['checks']),kernel_crosscheck=all(c['passed'] for c in kernel['checks']),
                no_training=math['training'] is False and kernel['training'] is False,
                no_business_profile_change=business['formal_profile_changed'] is False,
                eta_unknown_explicit=business['class_A']['eta']['value'] is None,
                no_novelty_certification=sources['originality_certified'] is False,
                repeatability=repeat['mathematical_semantics_identical'] and repeat['kernel_evidence_byte_identical'])
    docs=[ROOT/'docs'/n for n in ['VQ_NEAREST_NEIGHBOR_MATRIX.md','STAGE8C2_MATHEMATICAL_REVIEW.md','STAGE8C2_EXECUTION_INDEX.md']]
    inputs={p.relative_to(REPO).as_posix():sha(p) for p in sorted(set(list(OUT.rglob('*'))+scripts+docs))
            if p.is_file() and p.name!='review.json'}
    report=dict(id='STAGE8C2-REVIEW-v1',audited_utc=datetime.now(timezone.utc).isoformat(),valid=all(checks.values()),
                checks=checks,gates=gates,G8=False,training_executed=False,held_out_executed=False,
                protected_files=len(entry['hashes']),protection_changes=changes,source_errors=source_errors,provenance_errors=provenance,
                exact_cases=math['case_count'],fresh_exact_checks=math['check_count'],kernel_replays=kernel['deterministic_replays'],
                fresh_kernel_checks=kernel['check_count'],fresh_total_checks=math['check_count']+kernel['check_count'],
                full_test_discovery_rerun=False,historical_test_evidence=old['tests'],
                next_stage_allowed=False,candidates={
                    'C1':dict(status='not_admitted_as_new_VQ; retain exact control/analysis',reason='Joint debt/finite-horizon drift control has strong prior coverage; marginal repayment indices fail exact cases.'),
                    'C2':dict(status='business_problem_retained; implementation_admission_deferred',reason='eta and count-vs-time contract unresolved; two nearest full texts missing; same-info classical risk controls match key decisions.'),
                    'C3':dict(status='deferred'), 'C4':dict(status='not_proposed')},
                novelty_verified=False,independent_performance_verified=False,RL_necessity_verified=False,
                mathematical_semantic_sha256=semantic_math_hash(math),working_title_unchanged=True,input_hashes=inputs)
    (OUT/'review.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:report[k] for k in ['valid','gates','protected_files','protection_changes','fresh_total_checks','next_stage_allowed']},ensure_ascii=False))
    if not report['valid']:raise SystemExit(2)


if __name__=='__main__':main()
