from fractions import Fraction as F
from pathlib import Path
import gzip
import json
from ..mainline_native_guidance_adapter_v1.common import ROOT,BASE,read,sha,verify,write_at,save_at,deadline,seal

OUT=BASE/'artifacts/mainline_stored_risk_diagnostic_v1'
PLAN=BASE/'configs/mainline_stored_risk_diagnostic_v1.json'
PROTO=BASE/'docs/MAINLINE_STORED_RISK_DIAGNOSTIC_V1_PROTOCOL.md'
SOURCE=BASE/'artifacts/mainline_native_guidance_compiled_trial_v1'
BOUND=BASE/'artifacts/mainline_boundary_attribution_v1'
OLD=BASE/'artifacts/stage8c4n'
KEYS=('dx','dp','dm','dt','dw','x','p','mask','t','w','idx','ids','second','adv','targetv','action','oldlogp')

def cells():
    c=read(PLAN)
    return [f'{v}_seed{s}_cp{cp}' for cp in c['checkpoints'] for v in c['variants'] for s in c['seeds']]

def rows(path):
    with gzip.open(path,'rt',encoding='utf-8') as f:return [json.loads(line) for line in f]

def layout(meta,baseline):
    active=[];witness=[];expected=[];high=[];entry=[];reg=[];bad=[]
    for i,m in enumerate(meta):
        legal=[j for j,ok in enumerate(m['mask']) if ok];g={j:F(m['guidance'][j]) for j in legal};top=max(g.values())
        rr={j:top-g[j] for j in legal}
        a=min(legal,key=lambda j:(-float(baseline[i,j]),m['deadlines'].get(m['actions'][j],10**30),m['actions'][j]))
        if rr[a]>0:entry.append(i)
        if len(set(rr.values()))==1:continue
        k=len(active);active.append(i);q=a
        witness.extend((i,k,q,j) for j in legal if rr[j]>rr[a])
        reg.append([float(rr.get(j,0)) for j in range(9)]);bad.append([float(rr.get(j,0)>F(1,20)) for j in range(9)])
        if m['critical']:
            expected.append((i,k))
            if len(set(int(rr[j]>F(1,20)) for j in legal))>1:high.append((i,k))
    return dict(active=active,witness=witness,expected=expected,high=high,entry=entry,reg=reg,bad=bad)

def classify_risk(proxy_ideal,proxy_binary,stored_ideal,stored_binary):
    if stored_ideal=='CERTIFIED_INCREASE' or stored_binary:return 'GENUINE_STORED_RISK_INCREASE'
    if stored_ideal=='UNRESOLVED_REJECT' or proxy_ideal=='UNRESOLVED_REJECT':return 'UNRESOLVED'
    if proxy_ideal=='CERTIFIED_INCREASE' or proxy_binary:return 'PROXY_EVALUATION_DOMAIN_DIFFERENCE'
    return 'FLOAT_REDUCTION_FALSE_NEGATIVE'
