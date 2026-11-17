"""Bounded load/phase controls and hidden channel regimes, registered before replay."""
from copy import deepcopy
from fractions import Fraction as F
from ..stage8c4j.grid import scenario, H
from ...structured_rl.contracts import make_contract

E = (0,H//3,2*H//3,H)
CHANNELS = {'nominal':('1/10',)*3,'low-high-low':('1/20','1/5','1/20'),
            'high-low-high':('1/5','1/20','1/5')}
PARENTS = ((1,1,'aligned0','continuous'),(0,3,'aligned0','480'),
           (0,3,'class-separated','640'),(1,3,'class-separated','480'))

def probability(regimes,tick):
    # Privileged executor/current-regime oracle only, never C0/C2.
    return F(next((r['p'] for r in reversed(regimes) if tick>=r['start']),regimes[0]['p']))

def wrap(s,label,ps):
    s=deepcopy(s); old=s['id']; s['id']='4m-'+old[3:]+'-'+label
    for p in s['packets']: p['packet_id']=p['packet_id'].replace(old,s['id'],1)
    s['regimes']=[dict(start=E[j],end=E[j+1],p=ps[j]) for j in range(3)]
    s['factor']=label; s['parent']=old
    s['scope']='4M research nonstationary diagnostic; not V3 or certification'
    return s

def traffic(kind):
    s=wrap(scenario(1 if kind=='load' else 0,3,'class-separated' if kind=='load' else 'aligned0','continuous'),
           'traffic-'+kind, CHANNELS['nominal'])
    pp=[]
    for c in s['contracts']:
        fid=c['flow_id'];v=make_contract(fid,c['contract']);index=0
        for j,(left,right) in enumerate(zip(E,E[1:])):
            if kind=='load' and ((fid=='B1' and j!=1) or (fid=='B2' and j!=2)): continue
            if kind=='session' and ((fid=='B1' and j==1) or (fid=='B2' and j!=1)): continue
            phase=(0,30720,61440)[int(fid[1:])] if kind=='phase' and j==1 else (
                (30720,0,92160)[int(fid[1:])] if kind=='phase' and j==2 else (
                30720 if v.traffic_class=='B' and kind=='load' else 0))
            for g in range(phase,H,v.period):
                if left<=g<right:
                    pp.append(dict(packet_id=f"{s['id']}/{fid}/{index}",generation_tick=g,
                        deadline_duration_ticks=v.deadline,payload_bytes=v.payload,flow_id=fid,ue_id=fid));index+=1
    s['packets']=sorted(pp,key=lambda p:(p['generation_tick'],p['packet_id']))
    s['packet_counts']={c['flow_id']:sum(p['flow_id']==c['flow_id'] for p in pp) for c in s['contracts']}
    s['sessions']={'definition':'explicit private generation list; controllers see generated packets only'}
    return s

def build():
    ss=[wrap(scenario(*parent),label,ps) for parent in PARENTS for label,ps in CHANNELS.items()]
    ss += [traffic(k) for k in ('load','session','phase')]
    assert len(ss)==15 and len({s['id'] for s in ss})==15
    return ss
