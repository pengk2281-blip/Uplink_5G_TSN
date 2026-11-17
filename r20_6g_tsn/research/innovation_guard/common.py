import importlib
import json
import time
from pathlib import Path
from datetime import datetime,timezone
from fractions import Fraction as F
from r20_6g_tsn.research.innovation_gradient.common import REPO,ROOT,read,sha,flatgrad,memory_hash
from r20_6g_tsn.research.innovation_symmetry.common import canonical,encode

OUT=ROOT/'artifacts/innovation_guard_feasibility'
CONFIG=ROOT/'configs/innovation_guard_feasibility.json'
PROTOCOL=ROOT/'docs/INNOVATION_GUARD_FEASIBILITY_PROTOCOL.md'
E4=ROOT/'artifacts/innovation_optimizer_audit'


def write(name,obj):
    p=OUT/name;p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():raise FileExistsError(p)
    p.write_text(json.dumps(encode(obj),ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def freeze():
    e=read(E4/'evidence_manifest.json');b={**e['files'],**e['source_and_input_bindings']};ext=dict(e['external_runtime_bindings'])
    assert not [p for p,h in b.items() if sha(REPO/p)!=h]
    paths=list(Path(__file__).parent.glob('*.py'))+[CONFIG,PROTOCOL,E4/'evidence_manifest.json',ROOT/'docs/EXPERIMENT_E4_DIAGNOSIS_CLOSURE.md']
    b.update({p.relative_to(REPO).as_posix():sha(p) for p in paths})
    for name in ('scipy.optimize._lbfgsb_py','scipy.optimize._minimize','scipy.optimize._lbfgsb'):
        p=Path(importlib.import_module(name).__file__).resolve();ext[str(p)]=sha(p)
    write('entry.json',dict(config=read(CONFIG),utc=datetime.now(timezone.utc).isoformat(),bindings=b,external_runtime_bindings=ext,
        frozen_before_teacher_replay_and_guard_scores=True,policy_updates=0,new_random_tapes=0,held_out_reads=0,G8=False))


def integrity():
    e=read(OUT/'entry.json')
    return [p for p,h in e['bindings'].items() if sha(REPO/p)!=h]+[p for p,h in e['external_runtime_bindings'].items() if sha(Path(p))!=h]


def make_pairs(scores,data,c):
    from r20_6g_tsn.research.innovation_readiness.run import row_bytes
    groups={};pairs=[]
    for sid in c['train_configs']:
        assert len(scores[sid])==len(data['perconfig'][sid])==2560
        for idx,(s,row) in enumerate(zip(scores[sid],data['perconfig'][sid])):
            t=row['target'];g=[F(v) for v in s['guidance']]
            assert s['target']==t and s['mask']==list(row['mask'])
            for j,legal in enumerate(row['mask']):
                gap=g[t]-g[j]
                if not legal or gap<=F(c['pair_gap']):continue
                key=(tuple(row_bytes(f) for f in row['features']),tuple(row['mask']),t,j)
                if key not in groups:
                    groups[key]=len(pairs);pairs.append(dict(representative=dict(config=sid,record_index=idx),target=t,competitor=j,occurrences=[]))
                pairs[groups[key]]['occurrences'].append(dict(config=sid,record_index=idx,gap=str(gap)))
    return pairs


def matrix(policy,pairs,data,torch):
    import numpy as np
    from rl_training.stage8c4n_learning import pack
    params=tuple(policy.parameters());a=np.empty((len(pairs),sum(p.numel() for p in params)),dtype=np.float64);norms=[]
    for k,pair in enumerate(pairs):
        r=pair['representative'];row=data['perconfig'][r['config']][r['record_index']]
        x,pre,mask=pack([row]);z=policy(x,pre,mask)
        g=flatgrad(z[0,pair['target']]-z[0,pair['competitor']],params,torch).numpy()
        norm=float(np.linalg.norm(g));norms.append(norm);a[k]=g/norm if norm else g
    return a,norms


def project(a,u,c):
    import numpy as np
    from scipy.optimize import minimize
    start=time.perf_counter();last=np.zeros(len(a),dtype=np.float64);timed_out=False
    if not len(a):return u.copy(),last,dict(success=True,status=0,message='empty cone',iterations=0,seconds=0.)
    b=a@u
    def fun(y):
        q=a.T@y
        return .5*float(q@q)+float(b@y),a@q+b
    class Budget(Exception):pass
    def callback(y):
        nonlocal last
        last=y.copy()
        if time.perf_counter()-start>c['per_cell_seconds']:raise Budget()
    try:
        r=minimize(fun,last,jac=True,method='L-BFGS-B',bounds=[(0,None)]*len(a),callback=callback,
            options={k:c[k] for k in ('maxiter','maxfun','maxls','gtol','ftol')})
        y=r.x;meta=dict(success=bool(r.success),status=int(r.status),message=str(r.message),iterations=int(r.nit))
    except Budget:
        timed_out=True;y=last;meta=dict(success=False,status=-1,message='fixed time budget exhausted',iterations=None)
    d=u+a.T@y
    meta.update(seconds=time.perf_counter()-start,timed_out=timed_out)
    return d,y,meta


def quality(a,u,d,y,c):
    import numpy as np
    ad=a@d;raw=a@u
    violation=float(np.maximum(-ad,0).max()) if len(ad) else 0.
    comp=float(np.abs(y*ad).max()) if len(ad) else 0.
    residual=float(np.max(np.abs(d-u-a.T@y))) if len(u) else 0.
    certified=violation<=c['feasibility_tolerance'] and comp<=c['complementarity_tolerance'] and bool((y>=0).all()) and residual<=c['feasibility_tolerance']
    retention=float(np.linalg.norm(d))/float(np.linalg.norm(u)) if np.linalg.norm(u) else None
    return dict(certified=certified,minimum_guarded_margin_direction=float(ad.min()) if len(ad) else None,
        max_violation=violation,max_complementarity=comp,stationarity_residual=residual,
        retention=retention,projection_distance=float(np.linalg.norm(d-u)),
        raw_negative_unique_pairs=int((raw<-c['feasibility_tolerance']).sum()),
        guarded_negative_unique_pairs=int((ad<-c['feasibility_tolerance']).sum()),
        candidate_pass=certified and retention is not None and retention>=c['retention_min'])
