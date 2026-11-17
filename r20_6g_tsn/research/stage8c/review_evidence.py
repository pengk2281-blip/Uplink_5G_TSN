"""Read-only historical protection audit plus a versioned Stage 8C review.

This entry does not run discovery, an optimizer, a policy or a simulator.
It records inherited test evidence separately from fresh mathematical checks.
"""
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

PACKAGE = Path(__file__).resolve().parents[2]
REPO = PACKAGE.parent
OUT = PACKAGE / 'artifacts' / 'stage8c_novelty'
sys.path.insert(0, str(REPO))
from r20_6g_tsn.check_migration import load_profile, load_stage_status, validate, verified_gate


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    entry = load(OUT / 'entry.json')
    changes = []
    for relative, expected in entry['hashes'].items():
        path = (REPO / relative).resolve()
        if REPO.resolve() not in path.parents or not path.is_file():
            changes.append(dict(path=relative, reason='missing or out of workspace'))
        elif sha(path) != expected:
            changes.append(dict(path=relative, reason='hash changed'))

    stage_status = load_stage_status()
    gates = {f'G{n}': verified_gate(n, stage_status) for n in range(1, 9)}
    provenance_errors = validate(load_profile())
    mathematics = load(OUT / 'mathematical_cases.json')
    sources = load(OUT / 'source_register.json')
    search = load(OUT / 'search_audit.json')
    source_errors = []
    for row in sources['sources']:
        if row.get('retrieved'):
            p = (REPO / row['path']).resolve()
            if REPO.resolve() not in p.parents or not p.is_file() or sha(p) != row['sha256']:
                source_errors.append(row['id'])
    historical = load(PACKAGE / 'artifacts' / 'stage8b_idle_audit' / 'review.json')

    new_python = sorted((PACKAGE / 'research' / 'stage8c').glob('*.py'))
    for p in new_python:
        ast.parse(p.read_text(encoding='utf-8'))

    files = list(OUT.rglob('*')) + new_python + [
        PACKAGE / 'docs' / 'VQ_NOVELTY_GAP_ANALYSIS.md',
        PACKAGE / 'docs' / 'STAGE8C_EXECUTION_INDEX.md',
    ]
    input_hashes = {
        p.relative_to(REPO).as_posix(): sha(p)
        for p in sorted(set(files))
        if p.is_file() and p.name != 'review.json'
    }
    checks = dict(
        historical_protection=not changes,
        G1_G7=all(gates[f'G{n}'] for n in range(1, 8)),
        G8_remains_false=gates['G8'] is False,
        provenance=not provenance_errors,
        source_archive_integrity=not source_errors,
        mathematical_cases=all(c['passed'] for c in mathematics['checks']),
        source_scope_explicit=all(s.get('review_scope') for s in sources['sources']),
        novelty_not_claimed=search['conclusion']['originality_certified'] is False,
        no_training_in_mathematical_evidence=mathematics['training_executed'] is False,
    )
    report = dict(
        id='STAGE8C-1-REVIEW-v1', audited_utc=datetime.now(timezone.utc).isoformat(),
        valid=all(checks.values()), checks=checks, gates=gates,
        G8=False, training_executed=False, held_out_executed=False,
        new_algorithm_implemented=False, novelty_verified=False,
        performance_verified=False, stage8c_1='completed_with_explicit_source_limits',
        stage8c_2='initial_mathematical_drafts_only',
        protected_files=len(entry['hashes']), protection_changes=changes,
        provenance_errors=provenance_errors, source_errors=source_errors,
        evidence=dict(
            mathematical_cases=len(mathematics['cases']),
            exact_checks=len(mathematics['checks']),
            registered_sources=len(sources['sources']),
            local_copies=sum(bool(s.get('retrieved')) for s in sources['sources']),
            primary_full_text_reviews=len(search['primary_full_text_review']),
            incomplete_candidate_nearest_full_text=search['next_required_full_text'],
        ),
        tests=dict(
            fresh_exact_arithmetic_passed=all(c['passed'] for c in mathematics['checks']),
            fresh_exact_check_count=len(mathematics['checks']),
            full_test_discovery_rerun_this_round=False,
            historical_latest=historical['tests'],
            historical_review='r20_6g_tsn/artifacts/stage8b_idle_audit/review.json',
            reason='Documentation/source review and independent exact arithmetic only. Historical 584-test results are inherited, not presented as a new run.',
        ),
        working_title='面向6G-TSN混合流的虚拟队列引导强化学习调度研究',
        recommended_candidates=['C2 business-survival/class constraint', 'C1 joint opportunity-conditioned control'],
        deferred_candidate='C3 cross-domain stage-budget debt',
        input_hashes=input_hashes,
    )
    (OUT / 'review.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({k:report[k] for k in ['valid','gates','protected_files','evidence']}, ensure_ascii=False))
    if not report['valid']:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
