"""Identity-level endpoint audit for flow-risk PPO; no actor-training dependence."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

import numpy as np
import torch

from tools import run_multistation_flow_risk as study
from tools import audit_multistation_resource_rl as audit

ROOT,BOX=study.ROOT,study.BOX
audit.ROOT,audit.BOX=ROOT,BOX
load,save=study.load,study.save
CUTOFF=21599
END=21600
CACHE={}


def clipped_ends(out):
    a=audit.ends(out)
    return a[a['born']<END*1e9]


def clipped_area(out,lo=0,hi=CUTOFF):
    a=audit.binary(out,'widths.bin',audit.WIRE)
    cut=a['batch'].astype(np.int64)*5000000
    use=(cut>=lo*1e9)&(cut<hi*1e9)
    return int(a['width'][use].astype(np.int64).sum()*12)


def validation_compare(role,radio,out):
    if radio not in CACHE:
        original,common=study.references(radio)
        a,b=[clipped_ends(p) for p in (original,common)]
        for k in ('id','born','due','flow'):assert np.array_equal(a[k],b[k])
        assert int((a['due']-a['born']).max())<=500000000
        CACHE[radio]=(a,b,clipped_area(common),clipped_area(common,18000))
    a,b,base_area,base_hold_area=CACHE[radio]
    c=clipped_ends(out)
    for k in ('id','born','due','flow'):assert np.array_equal(a[k],c[k]),(role,k)
    original,common,new=map(audit.timely,(a,b,c));protected=original|common
    summary={};flowrows=[];pairrows=[]
    for name,lo in [('prefix',.5),('heldout_time',18000)]:
        m=(a['born']>=lo*1e9)&(a['due']<CUTOFF*1e9)
        row=dict(generated=int(m.sum()),timely=int((m&new).sum()),
            common_timely=int((m&common).sum()),displaced=int((m&protected&~new).sum()),
            rescued=int((m&~common&new).sum()),unsent=int((m&(c['end']<0)).sum()),pair_displaced=0,pair_rescued=0,pairs=0,both=0)
        for flow in range(50):
            f=m&(a['flow']==flow)
            flowrows.append(dict(role=role,radio=radio,phase=name,flow=flow,generated=int(f.sum()),
                timely=int((f&new).sum()),common_timely=int((f&common).sum()),displaced=int((f&protected&~new).sum())))
        for gw in range(9):
            i=np.flatnonzero(a['flow']==3*gw);j=np.flatnonzero(a['flow']==3*gw+1)
            assert len(i)==len(j) and (abs(a['born'][i]-a['born'][j])<=100).all()
            use=(np.maximum(a['born'][i],a['born'][j])>=lo*1e9)&(np.maximum(a['due'][i],a['due'][j])<CUTOFF*1e9)
            oldpair=(original[i]&original[j])|(common[i]&common[j]);newpair=new[i]&new[j]
            counts=dict(pairs=int(use.sum()),both=int((use&newpair).sum()),pair_displaced=int((use&oldpair&~newpair).sum()),
                pair_rescued=int((use&~(common[i]&common[j])&newpair).sum()))
            for k,v in counts.items():row[k]+=v
            pairrows.append(dict(role=role,radio=radio,phase=name,gateway=gw,**counts))
        summary[name]=row
    summary['area']=clipped_area(out);summary['common_area']=base_area
    summary['heldout_area']=clipped_area(out,18000);summary['common_heldout_area']=base_hold_area
    return summary,flowrows,pairrows


def select():
    study.verify();report={};flows=[];pairs=[]
    for seed in (73,137):
        for arm in study.ARMS:
            key=f'{seed}_{arm}';cases={}
            for u in study.CHECKPOINTS:
                score=[0,0,0,u];matched={}
                for m in load(ROOT/key/f'u{u:02d}_evaluation.json'):
                    s,f,p=validation_compare(f'{key}_u{u}',m['seed'],Path(m['out']))
                    score[0]+=s['prefix']['displaced'];score[1]+=s['prefix']['pair_displaced'];score[2]+=s['area']
                    matched[str(m['seed'])]=s;flows+=f;pairs+=p
                cases[str(u)]=dict(score=score,seeds=matched)
            chosen=min(cases,key=lambda u:cases[u]['score'])
            report[key]=dict(selected_update=int(chosen),model=str(ROOT/key/f'u{int(chosen):02d}.bin'),checkpoints=cases)
    save(ROOT/'validation.json',report);audit.csvsave('validation_flows.csv',flows);audit.csvsave('validation_pairs.csv',pairs)
    CACHE.clear()
    print('selection',{k:v['selected_update'] for k,v in report.items()},flush=True)


def full():
    study.verify();selected=load(ROOT/'validation.json')
    existing={(x['model_sha256'],x['seed']):x for x in load(study.PREV/'full_jobs.json') if x.get('model_sha256')}
    roles=[(k,Path(v['model'])) for k,v in selected.items()]+[(f'{s}_bc',ROOT/f'init_{s}/bc.bin') for s in (73,137)]
    unique={}
    for role,path in roles:
        for radio in (1811,1812):
            key=(study.HASH(path),radio)
            if key not in unique:unique[key]=dict(label=f'full_{role}_{radio}',seed=radio,model=str(path),roles=[])
            unique[key]['roles'].append(role)
    save(ROOT/'full_plan.json',dict(jobs=list(unique.values()),selected_before_full=True,validation_sha256=study.HASH(ROOT/'validation.json')))
    def invoke(job):
        study.verify();key=(study.HASH(Path(job['model'])),job['seed'])
        if key in existing:
            m=existing[key]
            return {**m,'label':job['label'],'roles':job['roles'],'reused_from':m['label']}
        remaining=load(ROOT/'registration.json')['registered_epoch']+7200-time.time()
        out,m=study.b.run(job['label'],job['seed'],0,study.FULL_END,model=Path(job['model']),extra=True,log=False,limit=max(1,remaining))
        return {**m,'out':str(out),'roles':job['roles'],'reused_from':None}
    jobs=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for m in pool.map(invoke,unique.values()):jobs.append(m);save(ROOT/'full_jobs.json',jobs)
    report={};flows=[];pairs=[];changes=[];paths={}
    for m in jobs:
        radio=m['seed'];out=Path(m['out']);original,common=study.references(radio)
        s,f,p,c=audit.compare(m['label'],radio,common,out,details=True)
        protection=study.old.union_protection(audit,original,common,out)
        report[m['label']]=dict(primary=s,union_protection=protection,roles=m['roles'],reused_from=m['reused_from'])
        flows+=f;pairs+=p;changes+=c
        for role in m['roles']:paths[(role,radio)]=out
    learning={}
    for seed in (73,137):
        for radio in (1811,1812):
            for arm in study.ARMS:
                key=f'{seed}_{arm}_vs_bc_{radio}'
                s,_,_,c=audit.compare(key,radio,paths[(f'{seed}_bc',radio)],paths[(f'{seed}_{arm}',radio)],details=True)
                learning[key]=s;changes+=c
            key=f'{seed}_rectify_vs_aggregate_{radio}'
            s,_,_,c=audit.compare(key,radio,paths[(f'{seed}_aggregate',radio)],paths[(f'{seed}_flow_rectify',radio)],details=True)
            learning[key]=s;changes+=c
    save(ROOT/'full_summary.json',report);save(ROOT/'learning_pairs.json',learning)
    audit.csvsave('full_flows.csv',flows);audit.csvsave('full_pairs.csv',pairs);audit.csvsave('changed_messages.csv',changes)
    save(ROOT/'full_completion.json',dict(complete=True,expected=len(unique),completed=len(jobs),new_runs=sum(m['reused_from'] is None for m in jobs),reused_runs=sum(m['reused_from'] is not None for m in jobs)))


def training():
    rows=[];costs={};modes={}
    for seed in (73,137):
        for arm in study.ARMS:
            key=f'{seed}_{arm}';logs=load(ROOT/key/'training.json');assert len(logs)==16
            modecounts={};flowcounts={}
            for l in logs:
                mode=l['actor']['mode'];modecounts[mode]=modecounts.get(mode,0)+1
                if mode=='risk':
                    f=str(l['actor']['flow']);flowcounts[f]=flowcounts.get(f,0)+1
                for m in l['runs']:
                    a=audit.ends(Path(m['out']));normal=(a['born']>=max(.5,m['start'])*1e9)&(a['born']<m['end']*1e9)
                    bad=normal&~audit.timely(a);protected=normal&study.protected_for(a,m['seed'])
                    generated=np.bincount(a['flow'][protected],minlength=50)
                    missed=np.bincount(a['flow'][protected&bad],minlength=50)
                    np.testing.assert_array_equal(generated,m['flow_generated']);np.testing.assert_array_equal(missed,m['flow_misses'])
                    assert int(bad.sum())==m['counts']['deadline_misses']
                    rows.append(dict(group=key,update=l['update'],radio=m['seed'],all_misses=int(bad.sum()),protected_misses=int(missed.sum()),probability_error=m['probability_max_error']))
            costs[key]=dict(decisions=sum(x['decisions'] for x in logs),critic_records_seen=sum(x['critic']['records_seen'] for x in logs),actor_records_seen=sum(x['actor']['records_seen'] for x in logs),
                training_replay_seconds=sum(m['seconds'] for x in logs for m in x['runs']),training_misses=sum(x['all_misses'] for x in logs),protected_training_misses=sum(x['protected_misses'] for x in logs))
            modes[key]=dict(update_modes=modecounts,corrected_flows=flowcounts)
    study.verify();save(ROOT/'costs.json',costs);save(ROOT/'update_modes.json',modes);audit.csvsave('training_label_audit.csv',rows)
    save(ROOT/'audit.json',dict(complete=True,episodes=len(rows),deadline_labels_verified=len(rows),frozen_verified=True,
        probability_max_error=max(x['probability_error'] for x in rows),data_role='previously examined development source, not independent confirmation',
        guarantee='empirical flow correction, not a hard safety or identity-level delivery guarantee'))


if __name__=='__main__':
    torch.set_num_threads(2)
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['select','full','training']);a=p.parse_args();globals()[a.stage]()
