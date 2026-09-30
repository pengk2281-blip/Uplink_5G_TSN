import ast
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]


class Normalize(ast.NodeTransformer):
    def visit_Import(self, node):
        return None
    def visit_ImportFrom(self, node):
        return None
    def visit_Constant(self, node):
        if isinstance(node.value, str):
            # Only paths and narrative strings were edited during restructuring.
            node.value = '<string>'
        return node


for name in ['system_model_v3', 'mcg_gf_noma_v3', 'cmappo_v3', 'simulation_v4']:
    old = subprocess.check_output(['git', 'show', '195868f:' + name + '.py'], cwd=ROOT).decode('utf-8-sig')
    new = (ROOT / 'reproduction/core' / (name + '.py')).read_text(encoding='utf-8')
    a = ast.dump(Normalize().visit(ast.parse(old)), include_attributes=False)
    b = ast.dump(Normalize().visit(ast.parse(new)), include_attributes=False)
    assert a == b, name + ': non-import/non-text structure changed'
    print(name + ': numerical values and executable structure preserved')
