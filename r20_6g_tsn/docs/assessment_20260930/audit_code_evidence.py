"""Static, read-only inventory of the migration boundary and source hashes."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).parent
files = [
    'reproduction/core/system_model_v3.py',
    'reproduction/core/mcg_gf_noma_v3.py',
    'reproduction/core/cmappo_v3.py',
    'reproduction/core/simulation_v4.py',
    'reproduction/fig910.py',
    'extensions/legacy_5g/periodic_mechanism.py',
]
for pattern in ['r222*.py', 'r224*.py']:
    files += [p.relative_to(ROOT).as_posix() for p in (ROOT / 'extensions').rglob(pattern)]
inventory = []
for name in files:
    path = ROOT / name
    source = path.read_text(encoding='utf-8-sig')
    tree = ast.parse(source)
    definitions = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            definitions.append({'name': node.name, 'line': node.lineno})
    load_refs = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
            if node.attr in ['rtt_slots', 'tti_duration_ms', 'slot_duration_ms', 'tsn_slot_duration_us']:
                load_refs.setdefault(node.attr, []).append(node.lineno)
    inventory.append({'path': name, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                      'definitions': sorted(definitions, key=lambda x: x['line']),
                      'time_attribute_loads': load_refs})
profile = json.loads((ROOT / 'r20_6g_tsn/configs/migration_profile.json').read_text(encoding='utf-8'))
unknown = {group: [key for key, val in profile[group].items() if val is None]
           for group in ['wireless', 'tsn', 'traffic_and_observation']}
result = {'audit_date': '2026-09-30', 'source_inventory': inventory,
          'missing_profile_values': unknown,
          'checkpoint_files': [p.relative_to(ROOT).as_posix() for p in
                               (ROOT / 'artifacts/legacy_5g/models').rglob('*.pt')]}
(OUT / 'code_audit.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps({'audited_files': len(inventory), 'missing_profile_values': unknown,
                  'checkpoint_count': len(result['checkpoint_files'])}, ensure_ascii=False))
