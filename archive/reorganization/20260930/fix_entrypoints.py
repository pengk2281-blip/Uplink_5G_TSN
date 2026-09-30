from pathlib import Path
import json
import re
import subprocess

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).parent
PLAN = json.loads((HERE / 'plan.json').read_text(encoding='utf-8'))
BASE = PLAN['baseline_commit']


def original(name):
    return subprocess.check_output(['git', 'show', BASE + ':' + name], cwd=ROOT).decode('utf-8-sig')


for name in ['run_all.bat', 'run_all.sh']:
    s = original(name)
    for stem in ['train_cmappo_aligned', 'generate_paper_figures_v2', 'verify_results']:
        s = s.replace(stem + '.py', '-m reproduction.entrypoints.' + stem)
    for folder in ['models', 'results']:
        s = s.replace(folder + '/', 'artifacts/legacy_5g/' + folder + '/')
        s = s.replace(folder + '\\', 'artifacts\\legacy_5g\\' + folder + '\\')
        s = s.replace("'" + folder + "'", "'artifacts/legacy_5g/" + folder + "'")
    s = s.replace('OUTDIR=figures_fidelity', 'OUTDIR=reproduction/outputs/figures_fidelity')
    s = s.replace('OUTDIR=figures\n', 'OUTDIR=reproduction/outputs/figures\n')
    s = s.replace('OUT_DIR="figures_fidelity"', 'OUT_DIR="reproduction/outputs/figures_fidelity"')
    s = s.replace('OUT_DIR="figures"', 'OUT_DIR="reproduction/outputs/figures"')
    if name.endswith('.bat'):
        s = s.replace('@echo off', '@echo off\ncd /d "%~dp0..\\.."', 1)
    else:
        s = s.replace('set -euo pipefail', 'set -euo pipefail\ncd "$(dirname "$0")/../.."', 1)
    (ROOT / 'reproduction/entrypoints' / name).write_text(s, encoding='utf-8', newline='\n')

(ROOT / 'extensions/legacy_5g/launchers/run_templateB_repro.bat').write_text(
    '@echo off\ncd /d "%~dp0..\\..\\.."\npython run.py extensions %*\n', encoding='utf-8')
(ROOT / 'extensions/legacy_5g/launchers/run_r224_sweep.bat').write_text(
    '@echo off\ncd /d "%~dp0..\\..\\.."\npython -m extensions.legacy_5g.tools.r224_regime_sweep_probe --sweep %*\n', encoding='utf-8')

for p in (ROOT / 'archive/legacy_5g/tools').rglob('*.py'):
    s = p.read_text(encoding='utf-8')
    fixed = s.replace('import reproduction.periodic_mechanism as', 'import extensions.legacy_5g.periodic_mechanism as')
    if fixed != s:
        p.write_text(fixed, encoding='utf-8', newline='\n')

# Preserve document wording; repair path tokens from original baseline text.
file_moves = [(a, b) for a, b in PLAN['moves'] if Path(a).suffix]
for a, b in PLAN['moves']:
    if not (b.startswith('docs/') and b.endswith('.md')):
        continue
    s = original(a)
    for old, new in sorted(file_moves, key=lambda x: len(x[0]), reverse=True):
        s = re.sub(r'(?<![\w/])' + re.escape(old) + r'(?![\w])', lambda m: new, s)
    for folder in ['logs', 'models', 'results', 'figures', 'models_budget_p1b']:
        s = re.sub(r'(?<![\w/])' + folder + '/', 'artifacts/legacy_5g/' + folder + '/', s)
    # Unlisted tool references are resolved according to the complete registry.
    for filename, path in PLAN['tool_registry'].items():
        s = re.sub(r'(?<![\w/])tools/' + re.escape(filename), lambda m: path, s)
    (ROOT / b).write_text(s, encoding='utf-8', newline='\n')
print('active launchers and document paths repaired')
