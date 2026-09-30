"""Check the cleanup against its pre-move inventory and baseline commit."""
import ast
import contextlib
import hashlib
import io
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).parent
plan = json.loads((HERE / 'plan.json').read_text(encoding='utf-8'))
moves = sorted(plan['moves'], key=lambda x: len(x[0]), reverse=True)


def mapped(name):
    for a, b in moves:
        if name == a or name.startswith(a + '/'):
            return b + name[len(a):]
    return name


def removed(name):
    return any(name == d or name.startswith(d + '/') for d in plan['deletes'])


missing, binary_changes, deleted = [], [], []
for row in plan['file_inventory']:
    name = row['path']
    if removed(name):
        deleted.append(row)
        continue
    dest = ROOT / mapped(name)
    if not dest.is_file():
        missing.append([name, str(dest)])
    elif dest.suffix.lower() in {'.docx', '.pptx', '.pdf', '.pt', '.pkl', '.png', '.json', '.csv'}:
        if hashlib.sha256(dest.read_bytes()).hexdigest() != row['sha256']:
            binary_changes.append(mapped(name))

compile_errors = []
for folder in ['reproduction', 'extensions', 'tests', 'archive/legacy_5g']:
    for p in (ROOT / folder).rglob('*.py'):
        try:
            ast.parse(p.read_text(encoding='utf-8-sig'), filename=str(p))
        except SyntaxError as e:
            compile_errors.append(str(e))
registry = json.loads((ROOT / 'extensions/legacy_5g/tool_registry.json').read_text(encoding='utf-8'))
registry_missing = [n for n, rel in registry.items() if not (ROOT / rel).is_file()]

# Run the ORIGINAL checker against the ORIGINAL manuscript and unchanged logs.
# Redirect paths only; do not change the checker assertions or historical text.
baseline = plan['baseline_commit']
raw = subprocess.check_output(['git', 'show', baseline + ':tools/verify_manuscript_numbers.py'], cwd=ROOT).decode('utf-8-sig')
text = subprocess.check_output(['git', 'show', baseline + ':docs/paper_manuscript_draft.md'], cwd=ROOT).decode('utf-8-sig')
manu = HERE / 'baseline_manuscript.md'
manu.write_text(text, encoding='utf-8')
ns = {'__name__': 'baseline_audit', '__file__': str(ROOT / 'tools/verify_manuscript_numbers.py')}
out = io.StringIO()
with contextlib.redirect_stdout(out):
    exec(compile(raw, 'baseline_checker', 'exec'), ns)
    ns['ROOT'] = ROOT
    ns['MANU'] = manu
    ns['_load'] = lambda rel: json.loads((ROOT / mapped(rel)).read_text(encoding='utf-8'))
    baseline_check_exit = ns['main']()
(HERE / 'baseline_numbers_check.txt').write_text(out.getvalue(), encoding='utf-8')
report = {'baseline': baseline, 'planned_move_entries': len(moves),
          'retained_inventory_files': len(plan['file_inventory']) - len(deleted),
          'deleted_inventory_files': len(deleted), 'deleted_inventory_bytes': sum(x['bytes'] for x in deleted),
          'missing_retained_files': missing, 'changed_preserved_binary_or_data': binary_changes,
          'python_syntax_errors': compile_errors, 'registry_missing': registry_missing,
          'original_numbers_check_exit': baseline_check_exit,
          'original_numbers_check': out.getvalue()}
(HERE / 'audit_result.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(report, ensure_ascii=False, indent=2))
raise SystemExit(bool(missing or binary_changes or compile_errors or registry_missing))
