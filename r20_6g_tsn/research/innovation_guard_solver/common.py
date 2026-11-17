import importlib
import json
from pathlib import Path
from datetime import datetime, timezone
from r20_6g_tsn.research.innovation_guard.common import REPO,ROOT,read,sha,quality

OUT=ROOT/'artifacts/innovation_guard_solver_repair'
PARENT=ROOT/'artifacts/innovation_guard_feasibility'
CONFIG=ROOT/'configs/innovation_guard_solver_repair.json'
PROTOCOL=ROOT/'docs/INNOVATION_GUARD_SOLVER_REPAIR_PROTOCOL.md'


def write(name,obj):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():raise FileExistsError(p)
    p.write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def freeze():
    e=read(PARENT/'evidence_manifest.json');b={**e['files'],**e['source_and_input_bindings']};ext=dict(e['external_runtime_bindings'])
    assert not [p for p,h in b.items() if sha(REPO/p)!=h]
    paths=list(Path(__file__).parent.glob('*.py'))+[CONFIG,PROTOCOL,PARENT/'evidence_manifest.json',ROOT/'docs/EXPERIMENT_E5_N1_REVIEW.md']
    b.update({p.relative_to(REPO).as_posix():sha(p) for p in paths})
    for name in ('scipy.optimize._nnls','scipy.optimize._cython_nnls'):
        p=Path(importlib.import_module(name).__file__).resolve();ext[str(p)]=sha(p)
    c=read(CONFIG);old=read(ROOT/'configs/innovation_guard_feasibility.json')
    assert all(c[k]==old[k] for k in ('variants','seeds','feasibility_tolerance','complementarity_tolerance','retention_min','dtype','threads'))
    write('entry.json',dict(config=c,bindings=b,external_runtime_bindings=ext,utc=datetime.now(timezone.utc).isoformat(),
        frozen_before_any_real_cell_solver=True,exact_same_parent_problem=True,policy_updates=0,environment_steps=0,held_out_reads=0,G8=False))


def integrity():
    e=read(OUT/'entry.json')
    return [p for p,h in e['bindings'].items() if sha(REPO/p)!=h]+[p for p,h in e['external_runtime_bindings'].items() if sha(Path(p))!=h]


def objectives(a,u,d,y):
    import numpy as np
    q=a.T@y
    primal=.5*float((d-u)@(d-u));dual=-.5*float(q@q)-float(y@(a@u));gap=primal-dual
    return dict(primal=primal,dual=dual,gap=gap,gap_identity_residual=abs(gap-float(y@(a@d))),
        nnls_residual_norm=float(np.linalg.norm(a.T@y+u)),projected_norm=float(np.linalg.norm(d)))
