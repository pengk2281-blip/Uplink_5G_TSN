"""Reproduce deterministic evidence and finite grid, excluding CPU timing."""
from contextlib import redirect_stdout
from fractions import Fraction as F
from io import StringIO
from itertools import product
import hashlib
import json
from pathlib import Path
import sys

HERE=Path(__file__).parent;ROOT=HERE.parents[1];OUT=ROOT/'artifacts/stage8c_guidance'
sys.path.insert(0,str(HERE))
import contract_review,conflict_review,kernel_probe
from opportunity_review import analyse,ExactWindow,Packet,frozen_inputs
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    hashes={n:sha(OUT/n) for n in ('contract_evidence.json','mixed_contract.json','conflict_evidence.json','kernel_evidence.json')}
    with redirect_stdout(StringIO()):
        contract_review.main();conflict_review.main();kernel_probe.main()
    identical={n:sha(OUT/n)==h for n,h in hashes.items()}
    evidence=json.loads((OUT/'opportunity_evidence.json').read_text(encoding='utf-8'));rows=[];t=frozen_inputs()
    for n in (2,3):
        for L in (3,4):
            ops=t.opportunities(60000)[:L]
            for cuts in product(range(1,L+1),repeat=n):
                for high in (0,1):
                    z=tuple(F(11,10) if j==high else F(1) for j in range(n))
                    for initial_attempt in (0,1):
                        pp=[Packet(chr(65+j),j,deadline=t.delivery(*ops[cuts[j]-1]),attempts=initial_attempt if j==0 else 0) for j in range(n)]
                        rows.append(analyse(ExactWindow(t,pp,ops),z,f'n{n}-L{L}-cuts{cuts}-high{high}-attempt{initial_attempt}'))
    exact=rows==evidence['enumeration'];assert exact and all(identical.values())
    record=dict(id='STAGE8C3-REPEATABILITY-v1',passed=True,byte_identical=identical,
                all_enumerated_rows_identical=exact,state_count=len(rows),
                CPU_memory_diagnostics_excluded=True,training=False)
    (OUT/'repeatability.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(record))

if __name__=='__main__':main()
