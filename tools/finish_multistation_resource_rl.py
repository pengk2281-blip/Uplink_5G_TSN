"""Frozen validation selection and bounded, deduplicated full-source evaluation."""
import concurrent.futures
from datetime import datetime, timezone
from pathlib import Path
import time
import numpy as np
from tools import run_multistation_resource_rl as r


def main():
    r.verify_registration()
    v=r.load(r.ROOT/'validation.json');assert len(v)==4,'all four arms must finish selection'
    registration=r.load(r.ROOT/'registration.json')
    deadline=datetime.fromisoformat(registration['registered_utc'].replace('Z','+00:00')).timestamp()+registration['wall_budget_seconds']
    unique={}
    models=[(key,Path(info['model']),info['extra']) for key,info in v.items()]
    models.extend((f'{seed}_bc',r.ROOT/f'init_{seed}/bc.bin',False) for seed in (73,137))
    for label,model,extra in models:
        # A zero additive representation layer has exactly the same logits;
        # equality on both validation replays was independently verified.
        weights=np.fromfile(model,dtype='<f4',offset=16)
        queue=weights[r.H*r.R+r.H:r.H*r.R+r.H+r.H*r.Q]
        effective_extra=extra and bool(np.any(queue!=0))
        for radio in (1811,1812):
            key=(r.HASH(model),effective_extra,radio)
            if key not in unique:unique[key]=dict(label=f'full_{label}_{radio}',seed=radio,model=str(model),extra=effective_extra,roles=[])
            unique[key]['roles'].append(label)
    plan=dict(selection_sha256=r.HASH(r.ROOT/'validation.json'),created_utc=datetime.now(timezone.utc).isoformat(),
              deadline_utc=datetime.fromtimestamp(deadline,timezone.utc).isoformat(),parallel_workers=4,
              source_end=68524.474273201,jobs=list(unique.values()),
              audit_sha256=r.HASH(Path(__file__).with_name('audit_multistation_resource_rl.py')))
    p=r.ROOT/'full_plan.json'
    if p.exists():
        old=r.load(p)
        assert old['selection_sha256']==plan['selection_sha256'] and old['jobs']==plan['jobs']
    else:r.save(p,plan)
    completed=[];failures=[]
    def one(job):
        remaining=deadline-time.time()
        if remaining<=0:raise TimeoutError('registered total wall budget exhausted')
        out,m=r.run(job['label'],job['seed'],0,plan['source_end'],model=Path(job['model']),
                    extra=job['extra'],log=False,limit=remaining)
        return dict(**m,out=str(out),roles=job['roles'])
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        pending={pool.submit(one,j):j for j in plan['jobs']}
        while pending:
            done,_=concurrent.futures.wait(pending,timeout=25,return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                job=pending.pop(future)
                try:completed.append(future.result())
                except Exception as exc:failures.append(dict(job=job,error=repr(exc)))
                r.save(r.ROOT/'full_jobs.json',completed)
                r.save(r.ROOT/'full_errors.json',failures)
            print(f'full-source evaluation: {len(completed)}/{len(plan["jobs"])} complete, {len(failures)} failed, {len(pending)} running or queued',flush=True)
    r.save(r.ROOT/'full_completion.json',dict(completed=len(completed),expected=len(plan['jobs']),failures=failures,
           finished_utc=datetime.now(timezone.utc).isoformat(),inside_registered_budget=time.time()<=deadline))
    if failures:raise RuntimeError(failures)


if __name__=='__main__':main()
