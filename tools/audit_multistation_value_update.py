"""Endpoint and cost audit, isolated from the new critic training objective."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import numpy as np
import torch
from tools import run_multistation_value_update as study
from tools import audit_multistation_resource_rl as audit

ROOT,BOX=study.ROOT,study.BOX
audit.ROOT,audit.BOX=ROOT,BOX
save,load=study.save,study.load

def old_validation(radio,kind):
    return study.PREV_BOX/'runs'/f'validation_{kind}_{radio}'/str(radio)/'output'

def select():
    study.verify();report={};flows=[];pairs=[]
    for seed in (73,137):
        for arm in study.ARMS:
            key=f'{seed}_{arm}';folder=ROOT/key;cases={}
            for u in study.CHECKPOINTS:
                rows=load(folder/f'u{u:02d}_evaluation.json');score=[0,0,0,u];matched={}
                for m in rows:
                    radio=m['seed'];out=Path(m['out']);common=old_validation(radio,'common');original=old_validation(radio,'original')
                    s,f,p,_=audit.compare(f'{key}_u{u}',radio,common,out,3600,4200)
                    protection=study.old.union_protection(audit,original,common,out)
                    score[0]+=protection['displaced'];score[1]+=protection['pair_displaced'];score[2]+=s['resource_levels']['candidate']['window_area']
                    matched[str(radio)]=dict(common=s,union_protection=protection);flows+=f;pairs+=p
                cases[str(u)]=dict(score=score,seeds=matched)
            chosen=min(cases,key=lambda u:cases[u]['score'])
            report[key]=dict(selected_update=int(chosen),model=str(folder/f'u{int(chosen):02d}.bin'),extra=True,checkpoints=cases)
    save(ROOT/'validation.json',report);audit.csvsave('validation_flows.csv',flows);audit.csvsave('validation_pairs.csv',pairs)
    print('selection', {k:x['selected_update'] for k,x in report.items()},flush=True)

def full():
    study.verify();selected=load(ROOT/'validation.json');oldjobs=load(study.PREV_ROOT/'full_jobs.json')
    common={m['seed']:m for m in oldjobs if m['roles']==['common_reference']}
    oldmodels={(m['model_sha256'],m['seed']):m for m in oldjobs if m.get('model_sha256')}
    roles=[(k,Path(v['model']),True) for k,v in selected.items()]
    roles +=[(f'{seed}_bc',ROOT/f'init_{seed}/bc.bin',False) for seed in (73,137)]
    unique={}
    for role,path,extra in roles:
        h=study.HASH(path)
        for radio in (1811,1812):
            k=(h,radio)
            if k not in unique:unique[k]=dict(label=f'full_{role}_{radio}',seed=radio,model=str(path),extra=extra,roles=[])
            unique[k]['roles'].append(role)
    save(ROOT/'full_plan.json',dict(jobs=list(unique.values()),selected_before_full=True,
        validation_sha256=study.HASH(ROOT/'validation.json'),baseline_source=str(study.PREV_ROOT)))
    results=[]
    def invoke(job):
        study.verify();key=(study.HASH(Path(job['model'])),job['seed'])
        if key in oldmodels:
            m=oldmodels[key]
            # Existing deduplicated models are frozen BC, with zero history layer.
            weights=np.fromfile(job['model'],dtype='<f4',offset=16)
            q=weights[study.old.H*study.old.R+study.old.H:study.old.H*study.old.R+study.old.H+study.old.H*study.old.Q]
            assert m.get('extra',False)==job['extra'] or not np.any(q)
            return {**m,'label':job['label'],'roles':job['roles'],'reused_from':m['label']}
        remaining=load(ROOT/'registration.json')['registered_epoch']+7200-time.time()
        out,m=study.b.run(job['label'],job['seed'],0,68524.474273201,model=Path(job['model']),extra=job['extra'],log=False,limit=max(1,remaining))
        return dict(**m,out=str(out),roles=job['roles'],reused_from=None)
    with ThreadPoolExecutor(max_workers=2) as pool:
        for result in pool.map(invoke,unique.values()):results.append(result);save(ROOT/'full_jobs.json',results)
    report={};flows=[];pairs=[];changes=[];learning={};paths={}
    for m in results:
        radio=m['seed'];out=Path(m['out']);ref=Path(common[radio]['out']);original=study.b.prior.ROOT/str(radio)/'continuous'
        s,f,p,c=audit.compare(m['label'],radio,ref,out,details=True)
        protection=study.old.union_protection(audit,original,ref,out)
        report[m['label']]=dict(primary=s,union_protection=protection,roles=m['roles'],reused_from=m['reused_from'])
        flows+=f;pairs+=p;changes+=c
        for role in m['roles']:paths[(role,radio)]=out
    for seed in (73,137):
        for radio in (1811,1812):
            for arm in study.ARMS:
                key=f'{seed}_{arm}_{radio}';s,_,_,_=audit.compare(key,radio,paths[(f'{seed}_bc',radio)],paths[(f'{seed}_{arm}',radio)])
                learning[key]=s
            s,_,_,c=audit.compare(f'{seed}_first_vs_late_{radio}',radio,paths[(f'{seed}_critic_late',radio)],paths[(f'{seed}_critic_first',radio)],details=True)
            learning[f'{seed}_first_vs_late_{radio}']=s;changes+=c
    save(ROOT/'full_summary.json',report);save(ROOT/'learning_pairs.json',learning)
    audit.csvsave('full_flows.csv',flows);audit.csvsave('full_pairs.csv',pairs);audit.csvsave('changed_messages.csv',changes)
    save(ROOT/'full_completion.json',dict(expected=len(unique),completed=len(results),new_runs=sum(m['reused_from'] is None for m in results),
        reused_runs=sum(m['reused_from'] is not None for m in results),complete=True))

def audit_training():
    rows=[];fits={};cost={};total=0;new=0
    demos=[study.b.records(study.PREV_BOX/'runs'/f'demo_{r}'/str(r)/'output')[0] for r in (1811,1812)]
    demo={k:torch.cat([x[k] for x in demos]) for k in demos[0]};del demos
    for seed in (73,137):
        for arm in study.ARMS:
            key=f'{seed}_{arm}';logs=load(ROOT/key/'training.json');assert len(logs)==32
            fitrows=[]
            for u in study.CHECKPOINTS:
                net=study.old.Net(True);path=ROOT/(f'init_{seed}/bc.pt' if not u else f'{key}/u{u:02d}.pt')
                net.load_state_dict(torch.load(path,weights_only=True));fitrows.append(dict(update=u,**study.old.fit_report(net,demo)))
            fits[key]=fitrows
            for log in logs:
                for m in log['runs']:
                    x=audit.ends(Path(m['out']));use=x['born']>=max(.5,m['start'])*1e9
                    expected=int((use&~audit.timely(x)).sum());assert expected==m['counts']['deadline_misses'],m['label']
                    rows.append(dict(arm=key,update=log['update'],radio=m['seed'],recorded=expected,reused=m['reused'],probability_error=m['probability_max_error']))
                    total+=1;new+=not m['reused']
            cost[key]=dict(decisions=sum(l['decisions'] for l in logs),critic_records_seen=sum(l['critic']['records_seen'] for l in logs),
                actor_records_seen=sum(l['actor']['records_seen'] for l in logs),rollout_seconds=sum(m['seconds'] for l in logs for m in l['runs'] if not m['reused']),
                note='costs differ with actions; same source/episode and fitting allowances, not equal actual wireless use')
    audit.csvsave('training_label_audit.csv',rows);save(ROOT/'checkpoint_fit.json',fits)
    save(ROOT/'costs.json',cost);study.verify()
    save(ROOT/'audit.json',dict(complete=True,total_episodes=total,new_episodes=new,reused_episodes=total-new,
        frozen_verified=True,deadline_labels_checked=len(rows),probability_max_error=max(x['probability_error'] for x in rows),
        information='same causal observations; evaluator outcomes only used as training labels',
        data_role='previously examined development source, no independent confirmation'))

if __name__=='__main__':
    torch.set_num_threads(2)
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['select','full','audit_training']);a=p.parse_args();globals()[a.stage]()
