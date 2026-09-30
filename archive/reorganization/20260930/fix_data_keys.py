"""Restore data schema identifiers; only filesystem paths may change."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
folders = {'logs', 'models', 'results', 'figures', 'models_budget_p1b'}
count = 0
for area in ['reproduction', 'extensions', 'tests', 'archive/legacy_5g', 'archive/scripts']:
    for p in (ROOT / area).rglob('*.py'):
        s = p.read_text(encoding='utf-8-sig')
        tree = ast.parse(s)
        parents = {c: n for n in ast.walk(tree) for c in ast.iter_child_nodes(n)}
        edits = []
        lines = s.splitlines(keepends=True)
        starts = [0]
        for line in lines:
            starts.append(starts[-1] + len(line))
        for n in ast.walk(tree):
            if not isinstance(n, ast.Constant) or not isinstance(n.value, str):
                continue
            if n.value not in {'artifacts/legacy_5g/' + x for x in folders}:
                continue
            parent = parents.get(n)
            restore = isinstance(parent, ast.Subscript) and parent.slice is n
            restore |= isinstance(parent, ast.Dict) and n in parent.keys
            restore |= (isinstance(parent, ast.Call) and isinstance(parent.func, ast.Attribute)
                        and parent.func.attr in {'get', 'setdefault', 'pop'} and parent.args and parent.args[0] is n)
            if isinstance(parent, (ast.List, ast.Tuple)):
                above = parents.get(parent)
                restore |= (isinstance(above, ast.Assign) and any(isinstance(t, ast.Name) and t.id == '__all__' for t in above.targets))
            if restore:
                a = starts[n.lineno - 1] + len(lines[n.lineno-1].encode('utf-8')[:n.col_offset].decode('utf-8'))
                b = starts[n.end_lineno - 1] + len(lines[n.end_lineno-1].encode('utf-8')[:n.end_col_offset].decode('utf-8'))
                edits.append((a, b, repr(n.value.rsplit('/', 1)[-1])))
        for a, b, value in sorted(edits, reverse=True):
            s = s[:a] + value + s[b:]
        if edits:
            p.write_text(s, encoding='utf-8', newline='\n')
            count += len(edits)
print('restored schema keys:', count)
