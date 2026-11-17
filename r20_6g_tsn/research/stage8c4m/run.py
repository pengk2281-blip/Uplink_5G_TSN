from concurrent.futures import ProcessPoolExecutor,as_completed
from .common import *
from .runtime import run

def worker(task):
    s,t,k=task;row=run(s,t,k)
    name=f"runs/{s['id']}_{k}_{t}.json";write(name,row)
    return dict(scenario=s['id'],CRN=t,controller=k,metrics=row['metrics'],
        decisions=len(row['audit']),multi=sum(x['legal']>1 for x in row['audit']),
        elapsed_ns=row['elapsed_ns'],O_ns=row['O_ns'],path=name)

def main():
    e=read(OUT/'entry.json')
    if sha(PROTOCOL)!=e['protocol_sha'] or sha(OUT/'grid.json')!=e['grid_sha'] or changes(): raise ValueError('freeze drift')
    tasks=[(s,t,k) for s in read(OUT/'grid.json') for t in e['CRN'] for k in e['controllers']]
    rows=[];pending=[]
    for s,t,k in tasks:
        dest=OUT/f"runs/{s['id']}_{k}_{t}.json"
        if dest.exists():
            r=read(dest);rows.append({a:r[a] for a in ('scenario','CRN','controller','metrics','elapsed_ns','O_ns')})
        else: pending.append((s,t,k))
    with ProcessPoolExecutor(max_workers=8) as pool:
        fs=[pool.submit(worker,q) for q in pending]
        for i,f in enumerate(as_completed(fs),1):
            r=f.result();rows.append(r)
            print(i,'/',len(fs),r['scenario'],r['controller'],r['CRN'],r['metrics']['on_time_ratio'],flush=True)
    write('run_summary.json',dict(rows=sorted(rows,key=lambda r:(r['scenario'],r['CRN'],r['controller'])),
        replays=len(rows),policy_updates=0,held_out_access=False))
if __name__=='__main__':main()
