"""Read-only protection/gate checks and successor receipt, no training imports."""
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2];REPO=ROOT.parent;OUT=ROOT/'artifacts/stage8c_contract'
sys.path.insert(0,str(REPO))
from r20_6g_tsn.check_migration import load_stage_status,verified_gate,validate,load_profile

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(n):return json.loads((OUT/n).read_text(encoding='utf-8'))

def main():
    entry=load('entry.json');math=load('mathematical_cases.json');kernel=load('kernel_crosscheck.json')
    source=load('source_review.json');business=load('business_contract.json');repeat=load('reproducibility.json')
    changes=[p for p,h in entry['hashes'].items() if not (REPO/p).is_file() or sha(REPO/p)!=h]
    status=load_stage_status();gates={f'G{i}':verified_gate(i,status) for i in range(1,9)}
    errors=validate(load_profile());source_errors=[]
    for s in source['inherited_sources']+source['additional_sources']:
        if s.get('retrieved') and (not (REPO/s['path']).is_file() or sha(REPO/s['path'])!=s['sha256']):source_errors.append(s['id'])
    for p in (ROOT/'research/stage8c_contract').glob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
    checks=dict(historical_protection=not changes,G1_G7=all(gates[f'G{i}'] for i in range(1,8)),G8_false=not gates['G8'],
        profile_valid=not errors,source_hashes=not source_errors,math=all(x['passed'] for x in math['checks']),
        independent_G4_crosscheck=all(x['passed'] for x in kernel['checks']),
        no_training=math['training'] is False and kernel['training'] is False,
        no_model_change=business['formal_profile_changed'] is False,
        source_types_explicit=all(x['source_type'] in ('standard_explicit','standard_derived','literature_value','legacy_reused','research_assumption','unknown') for c in ('class_A','class_B') for x in business[c].values() if isinstance(x,dict) and 'source_type' in x),
        unresolved_not_hidden=business['class_A']['eta_count']['value'] is None and business['class_A']['receiver_report_delay']['value'] is None,
        no_false_novelty=source['control_novelty_certified'] is False,
        repeatability=repeat['math_byte_identical'] and repeat['kernel_byte_identical'])
    docs=[ROOT/'docs'/n for n in ('C2_BUSINESS_CONTRACT_REVIEW.md','C1_DBP_CONTROL_GAP_ANALYSIS.md','VECTOR_VQ_CONSTRAINT_CONFLICTS.md','VQ_NEAREST_NEIGHBOR_MATRIX.md','STAGE8C_EXECUTION_INDEX.md')]
    inputs={p.relative_to(REPO).as_posix():sha(p) for p in sorted(set(list(OUT.rglob('*'))+list((ROOT/'research/stage8c_contract').glob('*.py'))+docs)) if p.is_file() and p.name!='review.json' and '__pycache__' not in str(p)}
    old=json.loads((ROOT/'artifacts/stage8c2/review.json').read_text(encoding='utf-8'))
    r=dict(id='STAGE8C-CONTRACT-REVIEW-v1',audited_utc=datetime.now(timezone.utc).isoformat(),valid=all(checks.values()),checks=checks,
        gates=gates,protected_files=len(entry['hashes']),protection_changes=changes,source_errors=source_errors,
        authorized_live_doc_updates=entry['authorized_live_doc_updates'],math_cases=len(math['cases']),fresh_math_checks=math['check_count'],
        G4_replays=kernel['deterministic_replays'],fresh_G4_checks=kernel['check_count'],fresh_total_checks=math['check_count']+kernel['check_count'],
        historical_test_evidence=old['historical_test_evidence'],full_test_discovery_rerun=False,
        no_full_test_reason='Existing full discovery includes RL-training smoke tests; this round expressly prohibits training.',
        training_executed=False,held_out_executed=False,new_production_controller_implemented=False,test_only_exact_probe=True,
        business_contract='time-based communication service unavailability',
        strict_static_debt_vs_DP_separation=True,finite_horizon_drift_gap_proved=False,
        standard_motion_control_availability_feasible_with_frozen_radio=False,
        nearest_full_text_unclosed=source['nearest_full_text_still_unclosed'],novelty_certified=False,RL_necessity_certified=False,
        candidates={'C1':'strict local-rule gap proved; closest control research candidate; new-law/nearest-full-text unresolved',
                    'C2-A':'not selected as industrial availability contract; count eta unknown',
                    'C2-T':'business/time eta closed; source novelty, receiver report and standard-SLA feasibility remain',
                    'vector_VQ':'finite conflict proved; strong CMDP/simple guard not excluded',
                    'C4':'no new candidate admitted'},
        next_stage_allowed=False,G8=False,working_title_unchanged=True,input_hashes=inputs)
    (OUT/'review.json').write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:r[k] for k in ('valid','gates','protected_files','protection_changes','fresh_total_checks','next_stage_allowed')},ensure_ascii=False))
    if not r['valid']:raise SystemExit(2)

if __name__=='__main__':main()
