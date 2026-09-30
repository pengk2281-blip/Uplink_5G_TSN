"""Validate migration preparation, without loading legacy radio/RL modules."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys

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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--strict-ready', action='store_true', help='return 2 until model assumptions are resolved')
    args = ap.parse_args(argv)
    profile = load_profile()
    errors = validate(profile)
    pending = unresolved_fields(profile)
    from .inherited.flow_types import FLOW_CONFIGS
    result = {'preparation_valid': not errors, 'stage': profile['stage'],
              'ready_for_wireless_training': not errors and not pending,
              'registered_source_count': len(profile['source_files']),
              'inherited_application_deadlines_ms': [c.deadline_ms for c in FLOW_CONFIGS.values()],
              'unresolved_model_fields': pending, 'errors': errors}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if errors:
        return 1
    return 2 if args.strict_ready and pending else 0


if __name__ == '__main__':
    sys.exit(main())
