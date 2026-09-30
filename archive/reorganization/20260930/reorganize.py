"""Repository reorganization plan and import/path repair, after pushed baseline."""
from pathlib import Path
import ast
import hashlib
import json
import re
import subprocess

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
BASELINE = '195868f32a257aa4b94c29dd7924e263ce7604ea'
CORE = ['system_model_v3', 'mcg_gf_noma_v3', 'cmappo_v3', 'simulation_v4']
ENTRY = ['generate_paper_figures_v2', 'train_cmappo_aligned', 'verify_results']


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def plan():
    assert subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT).decode().strip() == BASELINE
    # Server SHA was independently checked with ls-remote after successful push.
    remote = subprocess.check_output(['git', 'rev-parse', 'origin/main'], cwd=ROOT).decode().strip()
    assert remote == BASELINE, 'Baseline must be pushed before any move/delete'
    tool_files = {p.name: p for p in (ROOT / 'tools').rglob('*.py')}
    seeds = {'run_templateB_repro.py', 'verify_manuscript_numbers.py',
             'q1_analytical_numerical_validation.py', 'r222_gateway_vq_shaping_probe.py',
             'r224_regime_sweep_probe.py', 'r224_aggregate.py', 'r224_plot.py',
             'fidelity_track_control.py', 'paper_d13_figures.py', 'paper_fedf_fig15.py',
             'paper_d13_fig_main_result.py'}
    sources = [ROOT / 'reproduction' / 'periodic_mechanism.py']
    active = set(seeds)
    pending = [tool_files[n] for n in seeds]
    pending += sources
    while pending:
        p = pending.pop()
        tree = ast.parse(p.read_text(encoding='utf-8-sig'))
        refs = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and len(n.value) < 200:
                refs |= {Path(s).name for s in re.findall(r'[\w]+\.py', n.value)}
            elif isinstance(n, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or '']
                refs |= {x.split('.')[-1] + '.py' for x in names}
        for n in refs & tool_files.keys():
            if n not in active:
                active.add(n)
                pending.append(tool_files[n])
    moves = []
    def move(a, b):
        if (ROOT / a).exists():
            assert not (ROOT / b).exists(), b
            moves.append([a, b])
    for n in CORE:
        move(n + '.py', 'reproduction/core/' + n + '.py')
    for n in ENTRY:
        move(n + '.py', 'reproduction/entrypoints/' + n + '.py')
    for n in ['run_all.bat', 'run_all.sh']:
        move(n, 'reproduction/entrypoints/' + n)
    for n in ['run_full_repro_r66.bat', 'run_r71_adoption.bat', 'run_r76b_retrain.bat']:
        move(n, 'archive/legacy_5g/launchers/' + n)
    for n in ['run_r224_sweep.bat', 'run_templateB_repro.bat']:
        move(n, 'extensions/legacy_5g/launchers/' + n)
    for n in ['Table_III_参数表.json', 'Table_III_参数表.md']:
        move(n, 'reproduction/configs/' + n)
    move('reproduction/periodic_mechanism.py', 'extensions/legacy_5g/periodic_mechanism.py')
    registry = {}
    for n, p in sorted(tool_files.items()):
        old = p.relative_to(ROOT).as_posix()
        new = ('extensions/legacy_5g/tools/' if n in active else 'archive/legacy_5g/tools/') + p.relative_to(ROOT / 'tools').as_posix()
        move(old, new)
        registry[n] = new
    move('tools/README.md', 'docs/archive/tools_index_20260914.md')
    move('paper.md', 'docs/literature/original_paper.md')
    move('ARCHIVE.md', 'archive/README.md')
    move('docs/history', 'docs/archive/history')
    for p in (ROOT / 'docs').glob('*.md'):
        n = p.name
        if n.startswith('thesis_proposal_v') or n.startswith('background_section_draft'):
            target = 'docs/archive/proposals/'
        elif any(s in n.lower() for s in ['literature', 'neighbor', 'closest_work', 'background_claim']):
            target = 'docs/literature/'
        elif any(s in n.lower() for s in ['handoff', 'audit', 'review', 'checklist', 'conformance', 'fact_check', 'verification', 'health', 'structure_scan', 'sync']):
            target = 'docs/reports/legacy_5g/'
        else:
            target = 'docs/design/legacy_5g/'
        move('docs/' + n, target + n)
    for p in (ROOT / '开题汇报').rglob('*'):
        if not p.is_file() or '.slidep' in p.parts:
            continue
        rel = p.relative_to(ROOT / '开题汇报')
        n = p.name
        if rel.parts[0] == '措辞复核定稿_20260929':
            target = 'docs/proposal/current/' + n
        elif n.startswith('1710105829_'):
            target = 'docs/templates/' + n
        elif rel.parts[0] == 'ZJY':
            target = 'docs/reference_examples/ZJY/' + n
        elif p.suffix == '.pdf':
            target = 'docs/literature/papers/' + n
        elif p.suffix == '.md':
            target = 'docs/reports/' + n
        else:
            target = 'docs/archive/proposal_materials_20260928/' + rel.as_posix()
        move(p.relative_to(ROOT).as_posix(), target)
    move('ppt_workspace', 'archive/presentation_workspace_20260930')
    for n in ['logs', 'models', 'figures', 'results']:
        move(n, 'artifacts/legacy_5g/' + n)
    move('output', 'archive/document_drafts_20260930')
    protocols = ['21916-g20.txt', '22870-k00.txt', '38.760-3-060.txt', '38760-1-050_cl.txt',
                 '38760-1-050_rm.txt', '38760-4-001.txt', '38914-k00.txt',
                 'R1-2606929_TR update.txt', 'R2-2606038.txt']
    for n in protocols:
        move('.codex-doc-build/audit_6g/' + n, 'docs/literature/standards/selected_20260929/' + n)
    move('.codex-doc-build', 'archive/document_build_20260930')
    move('.codex-ppt-build', 'archive/presentation_build_20260930')
    move('.slidep', 'archive/local_tool_logs/slidep_root')
    move('开题汇报/.slidep', 'archive/local_tool_logs/slidep_proposal')
    deletes = []
    dependencies = ROOT / '.codex-ppt-build/node_modules'
    assert dependencies.exists() and len(list(dependencies.glob('*/package.json'))) > 5
    deletes.append('.codex-ppt-build/node_modules')
    for parent in ['.codex-doc-build', '.codex-ppt-build']:
        for p in (ROOT / parent).rglob('*'):
            if not p.is_file() or 'node_modules' in p.parts:
                continue
            if p.suffix.lower() in ['.png', '.pdf'] or (parent == '.codex-ppt-build' and p.suffix == '.pptx'):
                deletes.append(p.relative_to(ROOT).as_posix())
    for p in ROOT.rglob('__pycache__'):
        if '.git' not in p.parts and '.workbuddy' not in p.parts and 'node_modules' not in p.parts:
            deletes.append(p.relative_to(ROOT).as_posix())
    if (ROOT / '.mplconfig').exists():
        deletes.append('.mplconfig')
    ignored_areas = {'.git', '.workbuddy', 'node_modules', '__pycache__'}
    manifest = []
    for p in ROOT.rglob('*'):
        rel = p.relative_to(ROOT)
        if not p.is_file() or any(x in ignored_areas for x in rel.parts):
            continue
        manifest.append({'path': rel.as_posix(), 'bytes': p.stat().st_size, 'sha256': sha(p)})
    data = {'baseline_commit': BASELINE, 'moves': moves, 'deletes': sorted(set(deletes)),
            'tool_registry': registry, 'active_tool_roots': sorted(seeds),
            'active_tool_count': len(active), 'historical_tool_count': len(tool_files) - len(active),
            'file_inventory': manifest}
    (HERE / 'plan.json').write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    print('planned moves', len(moves), 'active tools', len(active), 'historical tools', len(tool_files)-len(active), 'delete targets', len(set(deletes)))


def repair():
    data = json.loads((HERE / 'plan.json').read_text(encoding='utf-8'))
    maps = sorted(data['moves'], key=lambda x: len(x[0]), reverse=True)
    directory_replacements = {'tools/': 'extensions/legacy_5g/tools/',
        'logs/': 'artifacts/legacy_5g/logs/', 'models/': 'artifacts/legacy_5g/models/',
        'results/': 'artifacts/legacy_5g/results/', 'figures/': 'artifacts/legacy_5g/figures/',
        'models_budget_p1b/': 'artifacts/legacy_5g/models_budget_p1b/'}
    targets = list((ROOT / 'reproduction').rglob('*.py')) + list((ROOT / 'extensions').rglob('*.py')) + list((ROOT / 'tests').rglob('*.py')) + list((ROOT / 'archive/legacy_5g').rglob('*.py')) + list((ROOT / 'archive/scripts').glob('*.py'))
    for p in targets:
        old = p.read_text(encoding='utf-8-sig')
        s = old
        rel = p.relative_to(ROOT).as_posix()
        moved_tool = rel.startswith(('extensions/legacy_5g/tools/', 'archive/legacy_5g/tools/'))
        if moved_tool:
            s = re.sub(r'Path\(__file__\)\.resolve\(\)\.parents\[(\d+)\]', lambda m: f'Path(__file__).resolve().parents[{int(m[1])+2}]', s)
            tree = ast.parse(s)
            insert_line = 0
            if tree.body and isinstance(tree.body[0], ast.Expr) and isinstance(tree.body[0].value, ast.Constant) and isinstance(tree.body[0].value.value, str):
                insert_line = tree.body[0].end_lineno
            for node in tree.body:
                if isinstance(node, ast.ImportFrom) and node.module == '__future__':
                    insert_line = node.end_lineno
            depth = len(p.relative_to(ROOT).parts) - 1
            boot = f'\nimport sys as _repo_sys\nfrom pathlib import Path as _RepoPath\n_REPO_ROOT = _RepoPath(__file__).resolve().parents[{depth}]\nfor _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):\n    if str(_path) not in _repo_sys.path:\n        _repo_sys.path.insert(0, str(_path))\nfrom extensions.legacy_5g.paths import tool_path\n'
            # parent index: file in root/a/b/c.py -> parents[2] = root
            lines = s.splitlines(keepends=True)
            lines.insert(insert_line, boot)
            s = ''.join(lines)
        if rel == 'extensions/legacy_5g/periodic_mechanism.py':
            s = s.replace('Path(__file__).resolve().parents[1]', 'Path(__file__).resolve().parents[2]')
            s = s.replace('import numpy as np  # noqa: E402', 'from extensions.legacy_5g.paths import tool_path\nimport numpy as np  # noqa: E402')
        for n in CORE:
            s = re.sub(r'(?m)^(\s*)from ' + n + r' import ', r'\1from reproduction.core.' + n + ' import ', s)
            s = re.sub(r'(?m)^(\s*)import ' + n + r'(\s*(?:as \w+)?\s*(?:#.*)?)$', r'\1from reproduction.core import ' + n + r'\2', s)
            s = s.replace('__import__("' + n + '")', '__import__("reproduction.core.' + n + '", fromlist=["*"])')
        for n in ENTRY:
            s = re.sub(r'(?m)^(\s*)from ' + n + r' import ', r'\1from reproduction.entrypoints.' + n + ' import ', s)
            s = re.sub(r'(?m)^(\s*)import ' + n + r'(\s*(?:as \w+)?\s*(?:#.*)?)$', r'\1from reproduction.entrypoints import ' + n + r'\2', s)
        s = s.replace('from reproduction.periodic_mechanism import', 'from extensions.legacy_5g.periodic_mechanism import')
        s = s.replace('from reproduction import periodic_mechanism', 'from extensions.legacy_5g import periodic_mechanism')
        s = re.sub(r'ROOT\s*/\s*["\']tools["\']\s*/\s*([^\n,;)]+)', r'tool_path(\1)', s)
        # Update literal paths, including dynamic output and imported script sources.
        for before, after in maps:
            if '.' in Path(before).name and not before.startswith('.'):
                s = s.replace(before, after)
        for before, after in directory_replacements.items():
            # Do not rewrite a newly repaired canonical path twice.
            s = re.sub(r'(?<![\w/])' + re.escape(before), after, s)
        for n in ['logs', 'models', 'results', 'figures', 'models_budget_p1b']:
            s = s.replace('"' + n + '"', '"artifacts/legacy_5g/' + n + '"')
            s = s.replace("'" + n + "'", "'artifacts/legacy_5g/" + n + "'")
        s = s.replace('ROOT / "tools"', 'ROOT / "extensions/legacy_5g/tools"')
        s = s.replace('ROOT / "docs" / "paper_manuscript_draft.md"', 'ROOT / "docs/design/legacy_5g/paper_manuscript_draft.md"')
        s = s.replace('ROOT / "paper.md"', 'ROOT / "docs/literature/original_paper.md"')
        if s != old:
            ast.parse(s)
            p.write_text(s, encoding='utf-8', newline='\n')
    for p in (ROOT / 'docs').rglob('*.md'):
        old = p.read_text(encoding='utf-8-sig')
        s = old
        for a, b in maps:
            if not a.startswith('.'):
                s = s.replace(a, b)
        for a, b in directory_replacements.items():
            s = re.sub(r'(?<![\w/])' + re.escape(a), b, s)
        if s != old:
            p.write_text(s, encoding='utf-8', newline='\n')
    # Preserve archived launchers, repair active launchers explicitly.
    for p in list((ROOT / 'reproduction/entrypoints').glob('run_all.*')) + list((ROOT / 'extensions/legacy_5g/launchers').glob('*.bat')):
        s = p.read_text(encoding='utf-8-sig')
        for a, b in maps:
            s = s.replace(a, b)
        s = s.replace('cd /d "%~dp0"', 'cd /d "%~dp0..\\.."' if 'reproduction' in p.parts else 'cd /d "%~dp0..\\..\\.."')
        s = s.replace('python reproduction/entrypoints/', 'python -m reproduction.entrypoints.').replace('python reproduction\\entrypoints\\', 'python -m reproduction.entrypoints.')
        for n in ENTRY:
            s = s.replace('reproduction.entrypoints.' + n + '.py', 'reproduction.entrypoints.' + n)
        s = s.replace('python extensions/legacy_5g/tools/', 'python -m extensions.legacy_5g.tools.')
        s = re.sub(r'(extensions\.legacy_5g\.tools\.\w+)\.py', r'\1', s)
        for a, b in directory_replacements.items():
            s = re.sub(r'(?<![\w/])' + re.escape(a), b, s)
        p.write_text(s, encoding='utf-8', newline='\n')
    (ROOT / 'extensions/legacy_5g/tool_registry.json').write_text(json.dumps(data['tool_registry'], ensure_ascii=False, indent=2), encoding='utf-8')
    print('imports and path references repaired')


if __name__ == '__main__':
    import sys
    {'plan': plan, 'repair': repair}[sys.argv[1]]()
