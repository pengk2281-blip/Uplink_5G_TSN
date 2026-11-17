from fractions import Fraction as F
from types import SimpleNamespace
import numpy as np
import torch
from .common import BASE,ROOT,read
from ..g8_online_lineage_admission_v1.model import Policy,Value,pack,fingerprint
from ..stage8c4.common import canonical
from ..mainline_behavior_repair_trial_v1.transaction import digest

def metadata(features,mask,guidance,actions,deadlines,H,h_mask,critical,config,index):
    g=list(map(F,guidance));legal=[j for j,ok in enumerate(mask) if ok];best=max(g[j] for j in legal)
    target=min(legal,key=lambda j:(-g[j],deadlines.get(actions[j],10**30),actions[j]))
    gap=sorted((g[j] for j in legal),reverse=True)
    region='critical' if critical else 'high-confidence' if len(gap)>1 and gap[0]-gap[1]>F(1,20) else 'free'
    m=dict(features=features,mask=list(mask),guidance=guidance,actions=list(actions),deadlines=deadlines,H=H,h_mask=list(h_mask),
        critical=critical,target=target,weight=1. if region!='free' else .1,region=region,
        last=any(n>0 and sk==0 for n,sk in H[:-1]),retry=not any(n>0 and sk==0 for n,sk in H[:-1]) and any(n==2 and sk<2 for n,sk in H[:-1]),
        config=config,record_index=index,global_index=index)
    m['input_hash']=digest({k:m[k] for k in ('features','mask','target','weight')});return m

def pool():
    result=[]
    for r in read(BASE/'artifacts/g8_public_relation_coverage_v3/rows.json'):
        result.append(metadata(r['features'],r['mask'],r['guidance'],[p['packet_id'] for p in r['context']['candidates']]+['idle'],
            {p['packet_id']:p['deadline_tick'] for p in r['context']['candidates']},r['H'],r['h_mask'],
            any(n>0 and (sk==0 or n==2 and sk<2) for n,sk in r['H'][:-1]) or r['dominance'] is not None or sum(r['mask'])==1,
            'g8-v3',len(result)))
    for r in read(BASE/'artifacts/g8_online_public_capture_v1/teacher_development_rows.json'):
        s=r['safety'];ff=r['inputs']['relation_priority']
        result.append(metadata(ff['features'],ff['mask'],r['guidance'],s['actions'],
            {p['packet_id']:p['deadline_tick'] for p in r['context']['candidates']},s['H'],s['h_mask'],s['critical'],r['scenario'],len(result)))
    assert len(result)==7008
    return result

def learner():
    l=SimpleNamespace(policy=Policy(),value=Value(),config=read(BASE/'configs/stage8c4n.json'),variant='B4',generation=0,
        rng=torch.Generator().manual_seed(42+840400),action_rng=torch.Generator().manual_seed(42+840501))
    path=BASE/'artifacts/g8_online_lineage_admission_v1/initial_diagnostic_parameters_and_gradients.npz'
    with np.load(path,allow_pickle=False) as h:
        for name,module in (('policy',l.policy),('value',l.value)):
            module.load_state_dict({k:torch.tensor(h['initial_'+name+'_'+k]) for k in module.state_dict()})
    l.opt=torch.optim.Adam(l.policy.parameters(),lr=.001,eps=1e-8);l.vopt=torch.optim.Adam(l.value.parameters(),lr=.001,eps=1e-8)
    return l

def first_batch(l,meta):
    base=BASE/'artifacts/g8_online_lineage_admission_v1';cell='relation_priority_paired_peer_burst'
    t=read(base/'trajectories'/f'{cell}.json');s=read(base/'batches'/f'{cell}.json')
    assert fingerprint(l.policy)==s['policy_hash'] and fingerprint(l.value)==s['value_hash']
    for row in t['records']:
        p=torch.tensor(row['mask'],dtype=torch.float64);p/=p.sum()
        assert int(torch.multinomial(p,1,generator=l.action_rng))==row['action_index']
    own=[m for m in meta if m['config']=='paired_peer_burst'];assert len(own)==32
    x,p,mask=pack(t['records']);dx,dp,dm=pack(meta)
    b=dict(x=x,p=p,mask=mask,action=torch.tensor(s['actions']),oldlogp=torch.tensor(s['oldlogp'],dtype=torch.float64),
        adv=torch.tensor(s['advantage'],dtype=torch.float64),targetv=torch.tensor(s['target_value'],dtype=torch.float64),
        t=torch.tensor([m['target'] for m in own]),w=torch.tensor([m['weight'] for m in own],dtype=torch.float64),
        dx=dx,dp=dp,dm=dm,dt=torch.tensor([m['target'] for m in meta]),dw=torch.tensor([m['weight'] for m in meta],dtype=torch.float64),
        idx=torch.arange(16),ids=torch.randint(len(meta),(16,),generator=l.rng),lam=1.,
        rollout_theta=torch.cat([v.detach().flatten() for v in l.policy.parameters()]),
        rollout_value=torch.cat([v.detach().flatten() for v in l.value.parameters()]),
        rollout_generation=0,rollout_policy_hash=s['policy_hash'],rollout_value_hash=s['value_hash'])
    return b,[m['global_index'] for m in own]
