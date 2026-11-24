"""Identity-level outcome and real-cost audit, separate from learner updates."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
import numpy as np

from tools import run_multistation_risk_replay as study
from tools import audit_multistation_flow_risk as validation

ROOT,BOX=study.ROOT,study.BOX
audit=study.endpoint
audit.ROOT,audit.BOX=ROOT,BOX
load,save=study.load,study.save


def select():
    study.verify();report={};flows=[];pairs=[]
    for seed in study.SEEDS:
        for arm in study.ARMS:
            key=f'{seed}_{arm}';cases={}
            for u in study.CHECKPOINTS:
                score=[0,0,0,u];matched={}
                for m in load(ROOT/key/f'u{u:02d}_evaluation.json'):
                    s,f,p=validation.validation_compare(f'{key}_u{u}',m['seed'],Path(m['out']))
                    score[0]+=s['prefix']['displaced'];score[1]+=s['prefix']['pair_displaced'];score[2]+=s['area']
                    matched[str(m['seed'])]=s;flows+=f;pairs+=p
                cases[str(u)]=dict(score=score,seeds=matched)
            chosen=min(cases,key=lambda u:cases[u]['score'])
            report[key]=dict(selected_update=int(chosen),model=str(ROOT/key/f'u{int(chosen):02d}.bin'),checkpoints=cases)
    save(ROOT/'validation.json',report);audit.csvsave('validation_flows.csv',flows);audit.csvsave('validation_pairs.csv',pairs)
    validation.CACHE.clear();print('selection',{k:v['selected_update'] for k,v in report.items()},flush=True)


def full():
    study.verify();selected=load(ROOT/'validation.json');existing={}
    for folder in (study.old.ROOT,study.prev.PREV,study.PREV):
        for x in load(folder/'full_jobs.json'):
            if x.get('model_sha256'):existing[(x['model_sha256'],x['seed'])]=x
    roles=[(k,Path(v['model'])) for k,v in selected.items()]+[(f'{s}_bc',ROOT/f'init_{s}/bc.bin') for s in study.SEEDS]
    unique={}
    for role,path in roles:
        for radio in study.RADIOS:
            k=(study.HASH(path),radio)
            if k not in unique:unique[k]=dict(label=f'full_{role}_{radio}',radio=radio,model=str(path),roles=[])
            unique[k]['roles'].append(role)
    save(ROOT/'full_plan.json',dict(jobs=list(unique.values()),selected_before_full=True,selection_hash=study.HASH(ROOT/'validation.json')))
    def invoke(job):
        study.verify();k=(study.HASH(Path(job['model'])),job['radio'])
        if k in existing:return {**existing[k],'label':job['label'],'roles':job['roles'],'reused_from':existing[k]['label']}
        out,m=study.run(job['label'],job['radio'],study.FULL_END,Path(job['model']))
        return {**m,'roles':job['roles'],'reused_from':None}
    jobs=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for m in pool.map(invoke,unique.values()):jobs.append(m);save(ROOT/'full_jobs.json',jobs)
    report={};flows=[];pairs=[];changes=[];paths={}
    for m in jobs:
        radio=m['seed'];out=Path(m['out']);original,common=study.prev.references(radio)
        s,f,p,c=audit.compare(m['label'],radio,common,out,details=True)
        protection=study.old.union_protection(audit,original,common,out)
        assert s['normal']['generated']==3786330
        report[m['label']]=dict(primary=s,union_protection=protection,roles=m['roles'],reused_from=m['reused_from'])
        flows+=f;pairs+=p;changes+=c
        for role in m['roles']:paths[(role,radio)]=out
    learning={}
    for seed in study.SEEDS:
        for radio in study.RADIOS:
            for ref,new,name in [('ppo_calendar','ppo_risk','coverage'),('ppo_risk','replay_ac','method'),('bc','replay_ac','learning')]:
                key=f'{seed}_{name}_{radio}'
                s,_,_,c=audit.compare(key,radio,paths[(f'{seed}_{ref}',radio)],paths[(f'{seed}_{new}',radio)],details=True)
                learning[key]=s;changes+=c
    save(ROOT/'full_summary.json',report);save(ROOT/'learning_pairs.json',learning)
    audit.csvsave('full_flows.csv',flows);audit.csvsave('full_pairs.csv',pairs);audit.csvsave('changed_messages.csv',changes)
    save(ROOT/'full_completion.json',dict(complete=True,expected=len(unique),completed=len(jobs),new_runs=sum(m['reused_from'] is None for m in jobs)))


def training():
    rows=[];costs={};coverage={};prob=[];realization={}
    selections=load(ROOT/'validation.json');jobs=load(ROOT/'full_jobs.json')
    for seed in study.SEEDS:
        for arm in study.ARMS:
            key=f'{seed}_{arm}';logs=load(ROOT/key/'training.json');assert len(logs)==4
            unique=set();flowids={};risks=0;replayed=0
            for l in logs:
                for m in l['runs']:
                    a=audit.ends(Path(m['out']));normal=(a['born']>=max(.5,m['window_start'])*1e9)&(a['born']<m['window_end']*1e9)
                    protected=normal&study.prev.protected_for(a,m['seed']);bad=protected&~audit.timely(a)
                    counts=np.bincount(a['flow'][protected],minlength=50);misses=np.bincount(a['flow'][bad],minlength=50)
                    np.testing.assert_array_equal(counts,m['flow_generated']);np.testing.assert_array_equal(misses,m['flow_misses'])
                    for z in a[bad]:unique.add(int(z['id']));flowids.setdefault(str(int(z['flow'])),set()).add(int(z['id']))
                    rows.append(dict(group=key,update=l['update'],radio=m['seed'],protected_misses=int(misses.sum()),decisions=m['logged_decisions']))
                    prob.append(m['probability_max_error'])
                risks+=l['learning']['objective']['mode']=='risk'
                replayed+=l['learning']['actor'].get('old_episode_blocks',0)
            physical={m['out']:m for l in logs for m in l['runs']}
            costs[key]=dict(decisions=sum(l['decisions'] for l in logs),critic_records_seen=sum(l['learning']['critic']['records_seen'] for l in logs),
                actor_records_seen=sum(l['learning']['actor']['records_seen'] for l in logs),simulator_seconds=sum(m['seconds'] for m in physical.values()),
                simulator_prefix_decisions=sum(m['counts']['decisions'] for m in physical.values())-sum(l['decisions'] for l in logs),
                training_protected_misses=sum(l['protected_misses'] for l in logs))
            coverage[key]=dict(unique_failed_message_ids=sorted(unique),unique_failures=len(unique),flows={k:len(v) for k,v in flowids.items()},risk_updates=risks,old_actor_blocks=replayed)
            selected=selections[key]['selected_update']
            trained={x['id'] for l in logs[:selected] for m in l['runs'] for x in m['failed_ids']}
            realization[key]={}
            for radio in study.RADIOS:
                out=Path(next(j['out'] for j in jobs if key in j['roles'] and j['seed']==radio))
                a=audit.ends(out);ids=a['id'];ix=np.searchsorted(ids,sorted(trained));ok=audit.timely(a)
                normal=(a['born']>=.5e9);failed=normal&study.prev.protected_for(a,radio)&~ok
                realization[key][str(radio)]=dict(selected_update=selected,trained_risk_ids=len(trained),
                    trained_risks_timely=int(ok[ix].sum()),trained_risks_still_late=[int(x) for x in ids[ix[~ok[ix]]]],
                    full_displaced=int(failed.sum()),displaced_not_seen_in_selected_training=[int(x) for x in ids[failed] if int(x) not in trained])
    study.verify(True);save(ROOT/'costs.json',costs);save(ROOT/'risk_coverage.json',coverage);save(ROOT/'risk_realization.json',realization);audit.csvsave('training_label_audit.csv',rows)
    save(ROOT/'audit.json',dict(complete=True,episodes=len(rows),deadline_labels_verified=len(rows),frozen_verified=True,
        max_probability_error=max(prob),logging_transparency=load(ROOT/'logging_transparency.json')['passed'],
        no_independent_confirmation=True,all_protection_thresholds_unchanged=True))


def closeout():
    report=load(ROOT/'full_summary.json');byrole={}
    for row in report.values():
        for role in row['roles']:byrole.setdefault(role,[]).append(row)
    judgments={}
    for arm in study.ARMS:
        rows=[x for seed in study.SEEDS for x in byrole[f'{seed}_{arm}']]
        protected=all(x['union_protection']['displaced']==0 and x['union_protection']['pair_displaced']==0 and x['primary']['normal']['unsent']==0 for x in rows)
        saved=[-x['primary']['resource_delta']['PUSCH_PRB_symbols_granted'] for x in rows]
        rate=float(np.mean(saved)/(study.FULL_END/60)/1272)
        judgments[arm]=dict(protection_passed=protected,all_area_positive=all(x>0 for x in saved),mean_full_grants_saved_per_minute=rate,
            expansion_passed=protected and all(x>0 for x in saved) and rate>=1)
    elapsed=time.time()-load(ROOT/'registration.json')['registered_epoch']
    save(ROOT/'closeout.json',dict(complete=True,elapsed_seconds=elapsed,within_budget=elapsed<=10800,arms=judgments,
        stop='No automatic extra training; expansion only if registered protection and resource conditions passed.'))
    print('closeout',judgments,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['select','full','training','closeout']);a=p.parse_args();globals()[a.stage]()
