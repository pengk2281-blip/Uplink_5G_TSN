"""Generate an explicitly disclosed copy before prospective registration."""
from pathlib import Path
import ast
HERE=Path(__file__).resolve().parent
BASE=HERE.parents[1]

def main():
    source=(BASE/'research/mainline_baseline_risk_cache_v1/numeric.py').read_text(encoding='utf-8')
    tree=ast.parse(source)
    node=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='difference')
    lines=source.splitlines()
    body='\n'.join(line[4:] for line in lines[node.lineno-1:node.end_lineno])
    body=body.replace('def difference(self, new, oldweights=None, newweights=None):',
                      'def difference(self, new, memo, oldweights=None, newweights=None):')
    assert body.count('after = risks(new, self.scores, self.mask, precision)')==1
    body=body.replace('after = risks(new, self.scores, self.mask, precision)',
                      'after = risks(new, self.scores, self.mask, precision, memo)')
    imports='from ..mainline_baseline_risk_cache_v1.numeric import KINDS\nfrom decimal import Decimal, Context, ROUND_FLOOR, ROUND_CEILING\nfrom fractions import Fraction as F\nfrom ..mainline_behavior_repair_design_v1.numeric_spec import validate, binary_weight_risks\nfrom ..mainline_signed_risk_difference_v1.core import binary64_lower\nfrom .numeric import risks\n\n'
    with (HERE/'difference.py').open('x',encoding='utf-8') as f:f.write(imports+body+'\n')

if __name__=='__main__': main()
