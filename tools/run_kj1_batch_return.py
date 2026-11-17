"""Learn finite-episode returns of two complete industrial grant plans."""
from collections import Counter
import argparse
import gzip
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch import nn
from tools.run_kj1_industrial_aux_ppo import old, p
from r20_6g_tsn.research.kj1_industrial_rules_v1 import two_batch_plan

ART = old.ART.parent / 'kj1_batch_return_v1_20261114'
TRAIN = tuple(range(6100,6132))
EVAL = tuple(range(7100,7116))


def design(state, menu, original):
    raw, queues, _ = p.observation(state,menu)
    used = {a//2 for a in original}
    choices = [(float(queues[a,1]-queues[ref,1]), -(a%2), -a, ref)
               for ref in original for a in menu if ref%2==a%2 and a//2 not in used]
    if not choices:
        return None
    _,_,neg,ref = max(choices)
    alt = tuple(-neg if a==ref else a for a in original)
    now = queues[:24,0].reshape(12,2)
    next0 = queues[:24:2,3]
    next1 = next0-queues[:24:2,4]
    features = [raw[:24].reshape(12,-1), now, next0[:,None], next1[:,None]]
    debts = []
    for plan in (original,alt):
        assignments = np.zeros((12,2),np.float32)
        for a in plan:
            assignments[a//2,a%2]=1.
        features.append(assignments)
        remaining = [u for u in range(12) if u+12 in state.pending and not assignments[u].any()]
        # Match distinct residual UEs, including an unused position as a legal option.
        opt = max((float(next0[i] if i>=0 else 0)+float(next1[j] if j>=0 else 0)
                   for i in [-1,*remaining] for j in [-1,*remaining] if i!=j or i<0),default=0.)
        demand = float(next0[remaining].sum())
        early_only = float((next0[remaining]-next1[remaining]).sum())
        overdue = float((now[remaining,0]-next0[remaining]).sum())
        debts.append([demand,early_only,opt,demand-opt,overdue,len(remaining),len(state.inflight_at_start)])
    q = np.array([*debts[0],*debts[1],*(np.subtract(debts[1],debts[0]))],dtype=np.float32)
    return original,alt,np.concatenate(features,axis=1),q


class Estimate(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.encode=nn.Linear(width,32)
        self.debt=nn.Linear(21,32,bias=False)
        nn.init.zeros_(self.debt.weight)
        self.head=nn.Sequential(nn.Linear(96,32),nn.Tanh(),nn.Linear(32,6))
        nn.init.constant_(self.head[-1].bias,-4.)

    def forward(self,x,q):
        h=torch.tanh(self.encode(x)+self.debt(q)[:,None,:])
        context=torch.cat([h.mean(1),h.amax(1)],dim=1)
        rows=torch.cat([h,context[:,None,:].expand(-1,12,-1)],dim=2)
        return nn.functional.softplus(self.head(rows)).reshape(-1,12,3,2)


class Controller:
    def __init__(self, *, record=False, force=None, classifier=None):
        self.record,self.force,self.classifier=record,force,classifier
        self.batch=-1
        self.examples={}
        self.selected=[]

    def choose(self,state):
        menu={p.action_id(g):g for g in state.legal_actions()}
        if not menu:
            return None
        b=state.tick//p.air.CYCLE
        if self.batch!=b:
            self.batch=b
            self.plan=tuple(map(p.action_id,two_batch_plan(state,service_ties=True)))
            if self.force and self.force[0]==b:
                self.plan=self.force[1]
            elif self.record or self.classifier:
                pair=design(state,menu,self.plan)
                if pair is not None:
                    if self.record:
                        self.examples[b]=pair
                    if self.classifier:
                        net,vq=self.classifier
                        _,alt,x,q=pair
                        with torch.no_grad():
                            score=net(torch.from_numpy(x[None]),torch.from_numpy((q if vq else q*0)[None])).sum((1,2))[0]
                        if score[0]>score[1]:
                            self.plan=alt
                            self.selected.append(b)
        return next((menu[a] for a in self.plan if a in menu),None)


def physical(msgs,ctrl):
    ep=p.Episode(p.PROFILE,msgs,ctrl,p.CLOCK)
    while not ep.complete:
        ep.step()
    j=ep.result()
    good={m for m,(_,ok) in j.items() if ok and not m.periodic}
    status=[sum(ok for m,(_,ok) in j.items() if m.ue==u) for u in range(12)]
    res=ep.runtime.resource
    n=len(ep.grant_log)
    assert status==[100]*12 and n*4==res['dci_cce'] and n*180==res['dg_reserved_prb_symbols']
    assert (n-res['empty_dg'])*180==res['dg_actual_prb_symbols']
    return ep,j,good,dict(timely=len(good),events=sum(not m.periodic for m in j),
                          status=status,resource=dict(res),grants=n)


def changes(before,after,j1,j2):
    return [[m.ue,m.seq,m.born,m.due,j1[m][0],j2[m][0]] for m in sorted(after-before)]


def collect(seeds,path,start):
    samples=[]
    base_data={}
    with gzip.open(path,'wt',encoding='utf8') as file:
        for seed in seeds:
            msgs=p.source(seed)
            ctrl=Controller(record=True)
            ep,j,good,metrics=physical(msgs,ctrl)
            base_data[seed]=(j,good,metrics)
            batches=list(ctrl.examples)
            indices=np.linspace(0,len(batches)-1,min(12,len(batches)),dtype=int)
            for ix in indices:
                old.check_time(start)
                b=batches[ix]
                original,alt,x,q=ctrl.examples[b]
                branch,aj,agood,_=physical(msgs,Controller(force=(b,alt)))
                cutoff=b*p.air.CYCLE+p.air.CONTROL
                assert [g for g in branch.grant_log if g[0]<cutoff]==[g for g in ep.grant_log if g[0]<cutoff]
                actual=tuple(2*(ue-12)+int(it[0]%p.air.CYCLE==4500*p.air.US) for t,ue,_,it,_,_ in branch.grant_log if t==cutoff)
                assert actual==alt
                gained=changes(good,agood,j,aj)
                lost=changes(agood,good,j,aj)
                y=np.zeros((12,3,2),np.float32)
                for sign,events in enumerate((gained,lost)):
                    for ue,seq,born,due,_,_ in events:
                        first=min(m.seq for m in msgs if m.ue==ue and m.due>b*5000)
                        assert seq>=first
                        y[ue-12,min(seq-first,2),sign]+=1
                assert y.sum()==len(gained)+len(lost)
                samples.append((seed,b,x,q,y))
                file.write(json.dumps(dict(seed=seed,batch=b,original=original,alternative=alt,
                                           saved=gained,lost=lost,queue=q.tolist()))+'\n')
            if seed%8==7:
                print('Paired',seed,round(time.monotonic()-start),flush=True)
    return samples,base_data


def pack(data):
    return [torch.from_numpy(np.stack([r[i] for r in data])) for i in (2,3,4)]


def fit(data,out):
    x,q,y=pack(data)
    models={}
    for rep in old.REPLICAS:
        for vq in (False,True):
            torch.manual_seed(rep)
            rng=torch.Generator().manual_seed(rep+1)
            net=Estimate(x.shape[-1])
            opt=torch.optim.Adam(net.parameters(),lr=.001)
            qs=q if vq else q*0
            for _ in range(80):
                for ix in torch.randperm(len(y),generator=rng).split(48):
                    pred=net(x[ix],qs[ix])
                    delta=pred-y[ix]
                    totals=delta.sum((1,2))
                    loss=delta.square().mean()+totals.square().mean()+(totals[:,0]-totals[:,1]).square().mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
            name=f'{rep}_'+('vq' if vq else 'raw')
            torch.save(net.state_dict(),out/f'{name}.pt')
            models[name]=(net.eval(),vq)
    return models


def evaluate(data,base,models,out,start):
    x,q,y=pack(data)
    totals=y.sum((1,2))
    truth=(totals[:,0]-totals[:,1]).numpy()
    scores={}
    for name,(net,vq) in models.items():
        with torch.no_grad():
            predictions=net(x,q if vq else q*0)
        scores[name]=predictions.numpy()
    np.savez_compressed(out/'pair_predictions.npz',**scores,target=y.numpy(),seed=[r[0] for r in data],batch=[r[1] for r in data])
    single={}
    for name,pred in scores.items():
        n=pred.sum((1,2))
        choice=n[:,0]>n[:,1]
        pos=truth>0
        single[name]=dict(yes=int(choice.sum()),tp=int(sum(choice&pos)),fp=int(sum(choice&~pos)),
                          fn=int(sum(~choice&pos)),tn=int(sum(~choice&~pos)),true_positive_count=int(pos.sum()),
                          ba=float((choice[pos].mean()+(~choice[~pos]).mean())/2),net=int(truth[choice].sum()),
                          saved=int(totals[choice,0].sum()),lost=int(totals[choice,1].sum()))
    records={}
    for seed in EVAL:
        msgs=p.source(seed)
        j,good,metrics=base[seed]
        records[seed]={'rule':metrics}
        for name,classifier in models.items():
            old.check_time(start)
            ctrl=Controller(classifier=classifier)
            _,aj,agood,m=physical(msgs,ctrl)
            records[seed][name]=dict(**m,selected=ctrl.selected,saved=changes(good,agood,j,aj),lost=changes(agood,good,j,aj))
    draws=np.random.default_rng(3401).integers(0,len(EVAL),(10000,len(EVAL)))
    intervals={}
    for other in ('raw','rule'):
        ds=[np.mean([r[f'{rep}_vq']['timely']-r['rule' if other=='rule' else f'{rep}_raw']['timely'] for rep in old.REPLICAS]) for r in records.values()]
        intervals[other]=np.quantile(np.array(ds)[draws].mean(1),[.025,.975]).tolist()
    old.write_json(out/'results.json',dict(single=single,all_switch_net=int(truth.sum()),
                                          positive=int(sum(truth>0)),negative=int(sum(truth<0)),zero=int(sum(truth==0)),
                                          records=records,intervals=intervals))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ART)
    out=parser.parse_args().out
    out.mkdir(parents=True,exist_ok=True)
    if (out/'run.json').exists():
        raise ValueError('use a fresh output directory')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    start=time.monotonic()
    run=dict(status='training',protocol=old.sha(ART/'PROTOCOL.md'),code=old.sha(Path(__file__)),
             train=TRAIN,evaluation=EVAL,initializations=old.REPLICAS)
    old.write_json(out/'run.json',run)
    train,_=collect(TRAIN,out/'training_pairs.jsonl.gz',start)
    models=fit(train,out)
    run.update(status='frozen',weights={f.name:old.sha(f) for f in out.glob('*.pt')},training_pairs=len(train))
    old.write_json(out/'run.json',run)
    data,base=collect(EVAL,out/'evaluation_pairs.jsonl.gz',start)
    evaluate(data,base,models,out,start)
    run.update(status='complete',seconds=time.monotonic()-start,evaluation_pairs=len(data))
    old.write_json(out/'run.json',run)


if __name__=='__main__':
    main()
