from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import numpy as np
import torch

from ..g8_three_arm_mvp_v1.core import BASE,ROOT,read,write,sha,parameter_hash
from ..g8_public_contract_rule_v1.run import rational

PRE=BASE/'artifacts/g8_terminal_feedback_preflight_v1'
OUT=BASE/'artifacts/g8_terminal_feedback_v1'
EVAL=BASE/'artifacts/g8_terminal_feedback_evaluation_v1'
REVIEW=BASE/'artifacts/g8_terminal_feedback_review_v1'
DELIVERY=BASE/'artifacts/g8_terminal_feedback_delivery_v1'
PARENT=BASE/'artifacts/g8_actual_continuation_delivery_v1'
SOURCE=BASE/'artifacts/g8_actual_continuation_v1'
PROTO=BASE/'docs/G8_TERMINAL_FEEDBACK_V1_PROTOCOL.md'
SEEDS=(42,43,44)
ARMS=('SV','RL','F')
UPDATES=200
SCALE=1<<20
KEYS=('on_time_ratio','average_excess','worst_flow_miss','time_excess','satisfied_ratio','business_J')
COST_KEYS=('time_excess','average_excess','worst_flow_miss','on_time_ratio','satisfied_ratio')
SIGNS=(1,1,1,-1,-1)


def features(row):
    tick=row['tick'];R=30720
    assert row['observation']['tick']==row['context']['tick']==tick
    assert all(q['generation']<=tick for q in row['history'])
    fs={v['contract']['flow_id']:v for v in row['observation']['flows']}
    assert set(fs)=={'A0','A1','B0','B1'}
    legal=[a for a,ok in zip(row['actions'],row['legal']) if ok]
    baseline=row['action']
    assert len(legal)==2 and baseline in legal
    alternative=next(a for a in legal if a!=baseline)
    x=[tick/(64*R),(tick%R)/R,row['observation']['cqf_phase_ticks']/R,
       row['context']['local_queue_packets']/10,len(row['observation']['packets'])/100]
    for fid in sorted(fs):
        v=fs[fid];c=v['contract']
        assert v['watermark']<=tick
        first=v['first_missed_deadline']
        stamps=sorted(q['generation'] for q in row['history'] if q['flow_id']==fid)
        x += [v['N']/64,v['M']/16,float(F(v['Z']))/8,
              0 if v['Y'] is None else float(F(v['Y']))/(8*R),v['U']/(64*R),
              (v['M']/v['N'] if v['N'] else 0)-float(F(c['epsilon'])),
              0 if first is None else (tick-first)/R,(tick-v['watermark'])/R,
              v['pending_intervals']/10,len(stamps)/100,
              (tick-stamps[-1])/R if stamps else 0,
              (stamps[-1]-stamps[-2])/R if len(stamps)>1 else 0]
    candidates={q['packet_id']:q for q in row['context']['candidates']}
    vectors=[]
    for action in (baseline,alternative):
        q=candidates[action];v=fs[q['flow_id']]
        pos=row['actions'].index(action)
        vv=[float(F(z)) for z in row['vectors'][pos]]
        assert len(vv)==5
        vv[3]/=100
        vectors.append(vv)
        n,slack=row['H'][pos]
        x += [(q['deadline_tick']-tick)/R,(q['ready_tick']-tick)/R,q['attempt_count']/2,
              n/4,slack/4,int(v['Y'] is not None),float(F(v['Z']))/8,
              0 if v['Y'] is None else float(F(v['Y']))/(8*R)] + vv
    x += [a-b for a,b in zip(vectors[1],vectors[0])]
    result=np.asarray(x,dtype=np.float64)
    assert np.isfinite(result).all()
    return np.clip(result,-20,20),alternative


class Policy(torch.nn.Module):
    def __init__(self,dimension,seed):
        super().__init__()
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.net=torch.nn.Sequential(torch.nn.Linear(dimension,32),torch.nn.Tanh(),
                                         torch.nn.Linear(32,16),torch.nn.Tanh(),torch.nn.Linear(16,1)).double()
        with torch.no_grad():
            self.net[-1].weight.zero_();self.net[-1].bias.zero_()

    def forward(self,x):return self.net(x).squeeze(-1)-3.


def weights_from_logits(logits):
    p=torch.sigmoid(logits)
    keep=1-p
    return torch.stack((p[...,0],keep[...,0]*p[...,1],keep[...,0]*keep[...,1]*p[...,2],
                        keep[...,0]*keep[...,1]*keep[...,2]),dim=-1)


def coins(seed,index,slot):
    return int.from_bytes(sha256(f'G8-terminal-feedback-v1|{seed}|{index}|{slot}'.encode()).digest()[:8],'big')>>(64-20)


def probability_units(model,x,mean,std):
    value=torch.tensor((np.asarray(x)-mean)/std,dtype=torch.float64)
    with torch.no_grad():p=float(torch.sigmoid(model(value)))
    return max(0,min(SCALE,round(p*SCALE)))


def fractions(units):
    assert len(units)==3
    keep=F(1);out=[]
    for unit in units:
        p=F(unit,SCALE)
        out.append(keep*p);keep*=1-p
    out.append(keep)
    assert sum(out)==1
    return out


def bundle(path):
    obj=torch.load(path,map_location='cpu',weights_only=False)
    p=Policy(obj['dimension'],obj['seed'])
    p.load_state_dict(obj['policy'])
    p.eval()
    return dict(policy=p,mean=np.asarray(obj['mean']),std=np.asarray(obj['std']),
                seed=obj['seed'],fold=obj['fold'],arm=obj['arm'],path=str(path))


def normalizer(payload):
    x=np.asarray([r['features'] for r in payload['records']],dtype=np.float64)
    mean=x.reshape(-1,x.shape[-1]).mean(0)
    std=x.reshape(-1,x.shape[-1]).std(0)
    std[std<1e-8]=1.
    return mean,std


def expected(record,units):
    ww=fractions(units)
    return {k:sum(w*F(v[k]) for w,v in zip(ww,record['values'])) for k in KEYS}


def chosen(seed,index,units):
    return next((slot for slot,u in enumerate(units) if coins(seed,index,slot)<u),3)


def checkpoint_path(arm,seed,fold):return OUT/'weights'/f'{arm}_seed{seed}_fold{fold}.pt'


def train_file(fold):return PRE/f'train_fold{fold}.json'


def eval_file(fold):return PRE/f'evaluate_fold{fold}.json'
