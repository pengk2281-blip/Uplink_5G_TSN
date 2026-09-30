"""Stage moved tracked evidence even when its suffix is ignored."""
import json
from pathlib import Path
import subprocess
ROOT = Path(__file__).resolve().parents[3]
plan = json.loads((Path(__file__).parent / 'plan.json').read_text(encoding='utf-8'))
tracked = subprocess.check_output(['git', 'ls-tree', '-r', '--name-only', '-z', plan['baseline_commit']], cwd=ROOT).decode('utf-8').split('\0')
moves = sorted(plan['moves'], key=lambda x: len(x[0]), reverse=True)
preserved = []
for name in tracked:
    target = name
    for a, b in moves:
        if name == a or name.startswith(a + '/'):
            target = b + name[len(a):]
            break
    if target != name and (ROOT / target).is_file():
        preserved.append(target)
subprocess.run(['git', 'add', '-A'], cwd=ROOT, check=True)
for i in range(0, len(preserved), 80):
    subprocess.run(['git', 'add', '-f', '--', *preserved[i:i+80]], cwd=ROOT, check=True)
print('preserved moved tracked files staged:', len(preserved))
