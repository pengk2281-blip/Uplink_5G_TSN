"""Independent endpoint, pair, width and checkpoint audit for the RL diagnostic."""
import argparse
import csv
import gzip
from pathlib import Path
from collections import Counter
import numpy as np
from tools import run_multistation_resource_rl as run
from tools.verify_vibration_grant_area import WIRE

ROOT,BOX=run.ROOT,run.BOX

def csvsave(name,rows):
    if not rows:return
    with (ROOT/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def binary(folder,name,dtype):
    p=folder/name
    if p.exists():return np.fromfile(p,dtype=dtype)
    with gzip.open(str(p)+'.gz','rb') as f:return np.frombuffer(f.read(),dtype=dtype)

def ends(folder):
    a=binary(folder,'receipts.bin',run.END);a=a[np.argsort(a['id'])]
    assert (np.diff(a['id'])>0).all(),'duplicate/missing identities'
    assert ((a['end']>a['born'])|(a['end']==-1)).all()
    return a

def timely(a):return (a['end']>=0)&(a['end']<=a['due'])&((a['flow']<48)|(a['end']<a['due']))

def compare(label,seed,reference,candidate,start=0,end=68524.474273201,details=False):
    a,b=ends(reference),ends(candidate)
    for k in ('id','born','due','flow'):assert np.array_equal(a[k],b[k]),(label,k)
    old,new=timely(a),timely(b)
    phases={'normal':a['born']>=500000000,'window':a['born']>=max(.5,start)*1e9,'after_training':a['born']>=4200e9,'startup':a['born']<500000000}
    summary={};flowrows=[];changed=[];pairrows=[]
    for phase,m in phases.items():
        summary[phase]=dict(generated=int(m.sum()),ref_timely=int((old&m).sum()),timely=int((new&m).sum()),
            rescued=int((m&~old&new).sum()),displaced=int((m&old&~new).sum()),unsent=int((m&(b['end']<0)).sum()))
        for f in range(50):
            use=m&(a['flow']==f)
            flowrows.append(dict(label=label,seed=seed,phase=phase,flow=f,generated=int(use.sum()),ref_timely=int((use&old).sum()),
                timely=int((use&new).sum()),rescued=int((use&~old&new).sum()),displaced=int((use&old&~new).sum())))
    for gw in range(9):
        i=np.flatnonzero(a['flow']==3*gw);j=np.flatnonzero(a['flow']==3*gw+1)
        assert len(i)==len(j) and (abs(a['born'][i]-a['born'][j])<=100).all()
        born=np.maximum(a['born'][i],a['born'][j]);x,y=old[i]&old[j],new[i]&new[j]
        for phase,lower in [('normal',.5),('window',max(.5,start)),('after_training',4200),('startup',0)]:
            m=born>=lower*1e9
            if phase=='startup':m=born<.5e9
            counts=dict(pairs=int(m.sum()),ref_both=int((x&m).sum()),both=int((y&m).sum()),pair_rescued=int((m&~x&y).sum()),pair_displaced=int((m&x&~y).sum()))
            for k,v in counts.items():summary[phase][k]=summary[phase].get(k,0)+v
            pairrows.append(dict(label=label,seed=seed,phase=phase,gateway=gw,**counts))
    if details:
        for i in np.flatnonzero(old!=new):changed.append(dict(label=label,seed=seed,id=int(a['id'][i]),flow=int(a['flow'][i]),born=int(a['born'][i]),due=int(a['due'][i]),
            reference_end=int(a['end'][i]),candidate_end=int(b['end'][i]),outcome='rescued' if new[i] else 'displaced'))
    resources={}
    for name,folder in [('reference',reference),('candidate',candidate)]:
        if (folder/'costs.json').exists():c=run.load(folder/'costs.json')
        else:c=run.row(folder/'costs.csv')
        if (folder/'radio_costs.csv').exists():c={**c,**run.row(folder/'radio_costs.csv')}
        g=binary(folder,'widths.bin',WIRE)
        assert int(g['width'].astype(np.int64).sum()*12)==c['PUSCH_PRB_symbols_granted']
        assert len(g)==c['grants'] and int(g['used'].astype(np.int64).sum())==c['used_IP_B']
        assert ((g['width']>=1)&(g['width']<=106)&(g['used']<=g['cap'])).all()
        cost={k:int(c[k]) for k in ('grants','empty_grants','positive_SR','PUSCH_PRB_symbols_granted','used_IP_B','CCE_charged','BSR_B_in_TB',
            'PUCCH_SR_PRB_symbols_reserved','PUSCH_PRB_symbols_available','CCE_available','srs_PRB_symbols','probes')}
        if (folder/'wave_stats.csv').exists():cost['wave_feedback_B']=run.row(folder/'wave_stats.csv')['positive_extra_reports']*5
        grant_time=g['batch'].astype(np.int64)*5000000
        cost['window_area']=int(g['width'][grant_time>=start*1e9].astype(np.int64).sum()*12)
        cost['after_training_area']=int(g['width'][grant_time>=4200e9].astype(np.int64).sum()*12)
        cost['empty_area']=int(g['width'][g['used']==0].astype(np.int64).sum()*12)
        nonempty=g['used']>0
        cost['nonempty_excess_area']=int(((g['width'][nonempty].astype(np.int64)-g['minimum'][nonempty])*12).sum())
        cost['nonempty_minimum_area']=int(g['minimum'].astype(np.int64).sum()*12)
        assert cost['empty_area']+cost['nonempty_excess_area']+cost['nonempty_minimum_area']==cost['PUSCH_PRB_symbols_granted']
        resources[name]=cost
    delta={k:resources['candidate'][k]-resources['reference'][k] for k in resources['reference'] if k in resources['candidate']}
    summary['resource_delta']=delta
    summary['area_saved_pct']=-100*delta['PUSCH_PRB_symbols_granted']/resources['reference']['PUSCH_PRB_symbols_granted']
    summary['window_area_saved_pct']=-100*delta['window_area']/max(1,resources['reference']['window_area'])
    summary['protections_met']=summary['normal']['displaced']==summary['normal']['pair_displaced']==summary['normal']['unsent']==0
    summary['resource_levels']=resources
    return summary,flowrows,pairrows,changed

def select():
    report={};flows=[];pairs=[]
    for seed in (73,137):
        for arm in ('raw','history'):
            key=f'{seed}_{arm}';folder=ROOT/key;cases={}
            for u in (0,8,16,32):
                p=folder/f'u{u:02d}_evaluation.json'
                if not p.exists():continue
                results=run.load(p);score=[0,0,0,u];matched={}
                for m in results:
                    radio=m['seed'];ref=BOX/'runs'/f'validation_reference_{radio}'/str(radio)/'output'
                    s,f,pr,_=compare(f'{key}_u{u:02d}',radio,ref,Path(m['out']),3600,4200)
                    matched[str(radio)]=s;flows+=f;pairs+=pr
                    score[0]+=s['normal']['displaced'];score[1]+=s['normal']['pair_displaced'];score[2]+=s['resource_levels']['candidate']['window_area']
                cases[str(u)]=dict(score=score,seeds=matched)
            if len(cases)!=4:continue
            chosen=min(cases,key=lambda u:cases[u]['score']);report[key]=dict(selected_update=int(chosen),model=str(folder/f'u{int(chosen):02d}.bin'),extra=arm=='history',checkpoints=cases)
    run.save(ROOT/'validation.json',report);csvsave('validation_flows.csv',flows);csvsave('validation_pairs.csv',pairs)
    print({k:dict(update=v['selected_update'],score=v['checkpoints'][str(v['selected_update'])]['score']) for k,v in report.items()},flush=True)

def full():
    jobs=run.load(ROOT/'full_jobs.json');summ={};flows=[];pairs=[];changes=[]
    completion=run.load(ROOT/'full_completion.json')
    assert not completion['failures'] and completion['completed']==completion['expected']==len(jobs)
    for job in jobs:
        folder=Path(job['out']);ref=run.prior.ROOT/str(job['seed'])/'continuous'
        s,f,p,c=compare(job['label'],job['seed'],ref,folder,0,details=True)
        timing=np.genfromtxt(folder/'rl_timing.csv',delimiter=',',names=True,dtype=None,encoding='utf-8')
        total=timing['count'].sum();cdf=np.cumsum(timing['count'])
        quantiles={str(q):int(timing['microseconds'][min(np.searchsorted(cdf,q*total),len(cdf)-1)]) for q in (.5,.95,.99,.999)}
        endpoints=ends(folder)
        equality=int(((endpoints['flow']>=48)&(endpoints['end']==endpoints['due'])).sum())
        assert len(endpoints)==3786395 and s['normal']['generated']==3786330
        summ[job['label']]=dict(**s,seconds=job['seconds'],counts=job['counts'],roles=job['roles'],
            decision_time_us=quantiles,wave_deadline_equalities=equality);flows+=f;pairs+=p;changes+=c
    run.save(ROOT/'full_summary.json',summ);csvsave('full_flows.csv',flows);csvsave('full_pairs.csv',pairs);csvsave('changed_messages.csv',changes)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['select','full']);a=p.parse_args()
    select() if a.stage=='select' else full()
