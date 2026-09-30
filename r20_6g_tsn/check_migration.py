"""Validate provenance, stage-2 parameters and sequential migration gates."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys
from .parameters import load_study_profile, load_sources, validate_study

ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = Path(__file__).resolve().parent


def load_profile():
    return json.loads((WORKSPACE / 'configs/migration_profile.json').read_text(encoding='utf-8'))


def unresolved_fields(profile):
    return [section + '.' + key
            for section in ['wireless', 'tsn', 'traffic_and_observation']
            for key, value in profile[section].items() if value is None]


def validate(profile):
    errors = []
    for item in profile['source_files']:
        p = (ROOT / item['path']).resolve()
        if ROOT.resolve() not in p.parents:
            errors.append('source path outside repository: ' + item['path'])
        elif not p.is_file():
            errors.append('missing source: ' + item['path'])
        elif hashlib.sha256(p.read_bytes()).hexdigest() != item['sha256']:
            errors.append('source version changed: ' + item['path'])
    prov = json.loads((WORKSPACE / 'inherited/provenance.json').read_text(encoding='utf-8'))
    inherited = WORKSPACE / 'inherited/flow_types.py'
    if hashlib.sha256(inherited.read_bytes()).hexdigest() != prov['destination_sha256']:
        errors.append('inherited definitions differ from registered copy')
    for p in WORKSPACE.rglob('*.py'):
        tree = ast.parse(p.read_text(encoding='utf-8-sig'))
        for n in ast.walk(tree):
            modules = ([n.module or ''] if isinstance(n, ast.ImportFrom)
                       else [a.name for a in n.names] if isinstance(n, ast.Import) else [])
            if any(m.startswith(('reproduction', 'extensions', 'torch', 'numpy')) for m in modules):
                errors.append('migration preparation imports legacy/runtime dependency: ' + p.name)
    if profile['inherited_application_profile']['is_rel20_requirement']:
        errors.append('paper application deadlines must not be labelled Rel-20 requirements')
    return errors


def load_stage_status():
    return json.loads((WORKSPACE / 'docs/execution_20260930/stage_status.json').read_text(encoding='utf-8'))


def verified_gate(number, stages):
    """A prose status or filled fields alone cannot stand in for gate evidence."""
    item = stages.get('gates', {}).get(f'G{number}', {})
    if item.get('status') != 'passed':
        return False
    evidence_path = (WORKSPACE / item.get('evidence_path', '')).resolve()
    if WORKSPACE.resolve() not in evidence_path.parents or not evidence_path.is_file():
        return False
    if hashlib.sha256(evidence_path.read_bytes()).hexdigest() != item.get('evidence_sha256'):
        return False
    evidence = json.loads(evidence_path.read_text(encoding='utf-8'))
    if evidence.get('gate') != f'G{number}' or evidence.get('passed') is not True:
        return False
    required_hashes = ({'docs/MODEL_BOUNDARY.md', 'docs/EVENT_CONTRACT.md',
                        'configs/source_registry.json'} if number == 1
                       else {'configs/study_profile.json', 'configs/source_registry.json'})
    if not required_hashes.issubset(evidence.get('input_hashes', {})):
        return False
    for path, expected in evidence.get('input_hashes', {}).items():
        location = (WORKSPACE / path).resolve()
        if WORKSPACE.resolve() not in location.parents or not location.is_file():
            return False
        if hashlib.sha256(location.read_bytes()).hexdigest() != expected:
            return False
    if number > 1:
        profile_path = WORKSPACE / 'configs/study_profile.json'
        if evidence.get('input_hashes', {}).get('configs/study_profile.json') != hashlib.sha256(profile_path.read_bytes()).hexdigest():
            return False
    return True


def assess_readiness(profile=None, study=None, stages=None):
    profile = load_profile() if profile is None else profile
    study = load_study_profile() if study is None else study
    stages = load_stage_status() if stages is None else stages
    errors = validate(profile)
    if profile['source_files'] != load_sources():
        errors.append('preparation source list differs from canonical source registry')
    parameter_check = validate_study(study)
    errors += parameter_check['errors']
    gates = {}
    for i in range(1, 9):
        gates[f'G{i}'] = verified_gate(i, stages) and all(gates.values())
    ready_model = not errors and parameter_check['parameter_fields_complete'] and gates['G1'] and gates['G2']
    ready_rl = ready_model and all(gates[f'G{i}'] for i in range(3, 6))
    ready_training = ready_rl and (WORKSPACE / 'env.py').is_file() and (WORKSPACE / 'rl/interfaces.py').is_file()
    from .inherited.flow_types import FLOW_CONFIGS
    return {'preparation_valid': not errors, 'stage': profile['stage'],
            'ready_for_system_model': ready_model,
            'ready_for_rl_adaptation': ready_rl,
            'ready_for_wireless_training': ready_training,
            'validated_migration_baseline': ready_training and gates['G6'] and gates['G7'],
            'verified_gates': gates,
            'registered_source_count': len(profile['source_files']),
            'inherited_application_deadlines_ms': [c.deadline_ms for c in FLOW_CONFIGS.values()],
            'legacy_unresolved_model_fields': unresolved_fields(profile),
            'study_parameter_check': parameter_check,
            'errors': errors}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--strict-ready', action='store_true', help='return 2 until parameters, model and baseline gates permit training')
    args = ap.parse_args(argv)
    result = assess_readiness()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result['errors']:
        return 1
    return 2 if args.strict_ready and not result['ready_for_wireless_training'] else 0


if __name__ == '__main__':
    sys.exit(main())
