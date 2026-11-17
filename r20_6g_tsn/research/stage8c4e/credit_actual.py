from collections import defaultdict
from fractions import Fraction as F
from math import ceil
from rl_training.stage8c4_runtime import torch
from r20_6g_tsn.research.stage8c4_analysis.run import load
from r20_6g_tsn.research.stage8c4.common import simulate,metrics
from .replay import extract,U_between
from .common import *

def main():
    torch.set_num_threads(1);actor,critic=load('A5',7);labels=defaultdict(list);basevals={};steps={};proven=[];replays=0
    for s in read(DEV):
        old=read(OLD/f'eval/7/{s["id"]}_A5.json');rows=old['decisions']
        horizon=ceil(max(p['generation_tick']+p['deadline_duration_ticks'] for p in s['packets'])/3840)*3840
        for index,row in enumerate(rows):
            ob,ct,o=restore(row);legal=[a for a,k in zip(o.action_ids,o.legal_mask) if k]
            if len(legal)<2:continue
            prefix={r['tick']:r['action'] for r in rows[:index]};forks={};zs={}
            for action in legal:
                sim,records,_=simulate(s,actor,critic,greedy=True,forced={**prefix,ct.tick:action});replays+=1
                actual=next(r for r in records if r['context'].tick==ct.tick)
                if canonical(actual['obs'])!=canonical(ob):raise ValueError('A5 credit root mismatch')
                result=extract(sim,ct.tick,horizon,horizon);forks[action]=result
                zz={}
                for fid in sim.observer.contracts:
                    c=sim.observer.contracts[fid]
                    for right in range(3840,horizon+1,3840):
                        pp=[p for p in sim.packets.values() if p.flow_id==fid and right-3840<p.deadline_tick<=right]
                        zz[(fid,right)]=F(sum(not p.on_time for p in pp))-c.epsilon*len(pp)
                zs[action]=zz
                if action==row['action']:
                    mm=metrics(sim)
                    if (mm['on_time']!=old['metrics']['on_time'] or
                        [(f['M'],f['U_ticks']) for f in mm['flows']]!=[(f['M'],f['U_ticks']) for f in old['metrics']['flows']]):
                        raise ValueError('A5 original-action complete replay mismatch')
            for fid in forks[row['action']]['unavailable_segments']:
                c=next(v.contract for v in ob.flows if v.contract.flow_id==fid)
                for right in range(3840,horizon+1,3840):
                    settlement=sum(r['tick']<right+3840 for r in rows)-1
                    if right<=ct.tick:continue
                    for ch in ('Z','Y'):
                        if ch=='Y' and not c.has_time:continue
                        vals={a:zs[a][(fid,right)] if ch=='Z' else F(U_between(result['unavailable_segments'][fid],right-3840,right))-c.eta_time*3840 for a,result in forks.items()}
                        key=(s['id'],fid,right,ch);bv=vals[row['action']]
                        if key in basevals and basevals[key]!=bv:raise ValueError('baseline genealogy inconsistent')
                        basevals[key]=bv;steps[key]=settlement
                        if bv>0 and max(vals.values())>min(vals.values()):
                            labels[key].append(dict(step=index,tick=ct.tick,leverage=max(vals.values())-min(vals.values())))
        print('Actual frozen A5 credit genealogy',s['id'],flush=True)
    for (trace,fid,right,ch),anc in labels.items():
        anc=sorted(anc,key=lambda r:r['tick']);settlement=steps[(trace,fid,right,ch)]
        proven.append(dict(trace=trace,flow=fid,channel=ch,measurement=right,release=right+3840,
            settlement_step=settlement,ancestors=anc,
            first_delay_ticks=right+3840-anc[0]['tick'],last_delay_ticks=right+3840-anc[-1]['tick'],
            first_delay_steps=settlement-anc[0]['step'],last_delay_steps=settlement-anc[-1]['step']))
    summary=[]
    for ch in ('Z','Y'):
        rr=[r for r in proven if r['channel']==ch]
        summary.append(dict(channel=ch,sensitive_positive_intervals=len(rr),
            total_tested_positive_intervals=sum(v>0 for k,v in basevals.items() if k[-1]==ch),
            delays={k:stats(r[k] for r in rr) for k in ('first_delay_ticks','last_delay_ticks','first_delay_steps','last_delay_steps')},
            last_GAE_mass=stats(.855**r['last_delay_steps'] for r in rr)))
    write('credit_actual_A5.json',dict(summary=summary,rows=proven,executor_replays=replays,policy_updates=0,
        baseline='Frozen A5 seed7 greedy eval, original executor tape, same policy after intervention',
        scope='True action-sensitive ancestors among tested multi roots of an existing evaluation; excludes new policy training and original stochastic training attribution.'))

if __name__=='__main__':main()
