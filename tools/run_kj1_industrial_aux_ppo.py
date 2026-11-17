"""Paired auxiliary outcome prediction on the industrial freeze_500 contract."""
import argparse
from collections import Counter
from contextlib import ExitStack
import copy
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
from tools import run_kj1_industrial_autonomous_ppo as old
from r20_6g_tsn.research import kj1_industrial_autonomous_ppo_v1 as p
from r20_6g_tsn.research.kj1_industrial_rules_v1 import two_batch_plan

ART = old.ART.parent / "kj1_industrial_aux_ppo_v1_20261114"
EVAL = tuple(range(5000, 5012))
PROTOCOL = "7cf6509d907f7748147599767b59e1a4f55823fd36ccca41e02e82bc7e5c8a6a"


class Net(p.GrantNet):
    def __init__(self):
        super().__init__()
        self.outcome = nn.Linear(40, 3)

    def predict(self, raw, action):
        selected = raw[torch.arange(len(raw)), action]
        return self.outcome(torch.tanh(self.raw(selected)))


def labels(ep, journal, rows):
    actual = {(m.ue, slot): 1 + int(journal[m][1]) for m, slot in ep.runtime.sent.items() if not m.periodic}
    targets = [(-1 if d.action == p.STOP else actual.get((12+d.action//2, 2*d.batch+d.action%2), 0))
               for d in rows]
    n = Counter(targets)
    assert n[0] == ep.runtime.resource['empty_dg'] and n[1]+n[2] == len(actual)
    assert n[2] == sum(ok for m, (_,ok) in journal.items() if not m.periodic)
    return targets


def optimize(model, optimizer, rows, targets, weights, rng, *, advantages=None, returns=None, queues=False):
    x,q,m,a = p.packed(rows,queues)
    y = torch.tensor(targets)
    oldlog = torch.tensor([d.logp for d in rows],dtype=torch.float32)
    train_ppo = advantages is not None
    controllable = m.sum(1)>1
    if train_ppo:
        advantages = (advantages-advantages[controllable].mean())/(advantages[controllable].std(unbiased=False)+1e-8)
        with torch.no_grad():
            logits,_ = model(x,q,m)
            err = (logits.log_softmax(1).gather(1,a[:,None]).flatten()-oldlog).abs().max()
            assert err < 3e-5
    for _ in range(4 if train_ppo else 20):
        for ix in torch.randperm(len(rows), generator=rng).split(256):
            logits, values = model(x[ix],q[ix],m[ix])
            if train_ppo:
                logs = logits.log_softmax(1)
                ratio = (logs.gather(1,a[ix,None]).flatten()-oldlog[ix]).exp()
                surrogate = torch.minimum(ratio*advantages[ix],ratio.clamp(.8,1.2)*advantages[ix])
                loss = .5*(values-returns[ix]).square().mean()
                control = controllable[ix]
                if control.any():
                    entropy = -(logs.exp()*logs).sum(1)
                    loss = loss-surrogate[control].mean()-.005*entropy[control].mean()
            else:
                loss = nn.functional.cross_entropy(logits,a[ix])
            issued = ix[y[ix]>=0]
            if len(issued):
                loss = loss + .5*nn.functional.cross_entropy(model.predict(x[issued],a[issued]),y[issued],weight=weights)
            optimizer.zero_grad()
            loss.backward()
            if train_ppo:
                nn.utils.clip_grad_norm_(model.parameters(),.5)
            optimizer.step()


def fit(out,start):
    demos, targets = [], []
    for seed in old.DEMOS:
        c = p.Controller()
        ep,j = p.rollout(p.source(seed),c)
        for row,y in zip(c.decisions,labels(ep,j,c.decisions)):
            if row.mask.sum()>1:
                demos.append(row)
                targets.append(y)
    counts = [targets.count(i) for i in range(3)]
    weights = torch.tensor(counts,dtype=torch.float32).rsqrt()
    log = {'demo_class_counts': counts, 'weights':weights.tolist(),'updates':{}}
    for rep in old.REPLICAS:
        torch.manual_seed(rep)
        bc = Net()
        optimize(bc,torch.optim.Adam(bc.parameters(),lr=.002),demos,targets,weights,torch.Generator().manual_seed(rep))
        assert not bc.queues.weight.count_nonzero()
        torch.save(bc.state_dict(),out/f'bc_{rep}.pt')
        for name in ('no_vq','vq'):
            model = copy.deepcopy(bc)
            optim = torch.optim.Adam(model.parameters(),lr=.0003)
            rng = torch.Generator().manual_seed(rep+1)
            history = []
            for k in range(0,len(old.TRAIN),2):
                rows,ys,credits = [],[],[]
                for seed in old.TRAIN[k:k+2]:
                    old.check_time(start)
                    c = p.Controller(model,queues=name=='vq',stochastic=True,seed=seed,replica=rep)
                    ep,j = p.rollout(p.source(seed),c)
                    rows.extend(c.decisions)
                    ys.extend(labels(ep,j,c.decisions))
                    credits.append(p.credit(c.decisions,j))
                adv,ret = (torch.tensor(np.concatenate(v),dtype=torch.float32) for v in zip(*credits))
                optimize(model,optim,rows,ys,weights,rng,advantages=adv,returns=ret,queues=name=='vq')
                history.append([ys.count(i) for i in range(3)])
            assert bool(model.queues.weight.count_nonzero()) == (name=='vq')
            torch.save(model.state_dict(),out/f'{name}_{rep}.pt')
            log['updates'][f'{rep}/{name}']=history
            print('Trained',rep,name,flush=True)
    old.write_json(out/'training.json',log)


class EvalController(p.Controller):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.teacher_first={}

    def choose(self,state):
        b = state.tick//p.air.CYCLE
        if b != self.batch:
            plan = two_batch_plan(state,service_ties=True)
            self.teacher_first[b] = p.action_id(plan[0]) if plan else p.STOP
        return super().choose(state)


def trace(messages,ctrl):
    ep,j = p.rollout(messages,ctrl)
    replay = old.capture(ep,j,ctrl)
    metrics = replay['metrics']
    y = labels(ep,j,ctrl.decisions)
    counts = Counter()
    batches = replay['histories']
    for row,target in zip(ctrl.decisions,y):
        a,b = row.action,row.batch
        if row.micro==0:
            teacher = ctrl.teacher_first[b]
            counts['first_ue_diff'] += a//2 != teacher//2
        if target<0 or row.queues[a,0]>0:
            continue
        chosen = {i//2 for i,_,_ in batches[b] if i!=p.STOP}
        if any(i%2==a%2 and i//2 not in chosen and row.mask[i] and row.queues[i,0]==1 for i in range(p.STOP)):
            counts['miss_with_alternative']+=1
            counts['empty_with_alternative']+=target==0
    metrics['terminal_errors']=dict(counts)
    if isinstance(ctrl.model,Net):
        x,_,_,actions=p.packed(ctrl.decisions,False)
        with torch.no_grad():
            predictions=ctrl.model.predict(x,actions).argmax(1).numpy()
        idx=np.array(y)>=0
        metrics['confusion']=np.bincount(3*np.array(y)[idx]+predictions[idx],minlength=9).reshape(3,3).tolist()
    return replay


def evaluate(out,start):
    models={}
    for rep in old.REPLICAS:
        models[rep]={'old_bc':old.load_models(old.ART,rep)['bc']}
        for name in ('bc','no_vq','vq'):
            net=Net()
            net.load_state_dict(torch.load(out/f'{name}_{rep}.pt',weights_only=True))
            models[rep][name]=net.eval()
    records,pairs,trials={},{},{}
    with ExitStack() as stack:
        raw=stack.enter_context(gzip.open(out/'heldout_traces.jsonl.gz','wt',encoding='utf8'))
        header='seed replica other intervention_batch intervention_micro sign ue seq born_us due_us other_slot vq_slot other_radio_ns vq_radio_ns other_exit_ns vq_exit_ns'
        diffs=old.csv_sink(stack,out/'event_differences.csv',header)
        local=old.csv_sink(stack,out/'intervention_events.csv',header)
        changes=old.csv_sink(stack,out/'grant_differences.csv','seed replica other batch freeze_us type other_order vq_order removed added')
        flips=old.csv_sink(stack,out/'same_state_changes.csv','seed replica batch micro freeze_us vq masked previous_event_inflight tested saved lost')
        for seed in EVAL:
            messages=p.source(seed)
            rule=trace(messages,EvalController())
            old.export(raw,seed,0,'rule',rule)
            records[seed]={'rule':rule['metrics']}
            for rep in old.REPLICAS:
                arms={'rule':rule}
                records[seed][rep]={}
                for name in ('old_bc','bc','no_vq','vq','masked'):
                    net=models[rep]['vq' if name=='masked' else name]
                    ctrl=EvalController(net,queues=name=='vq',inspect=name=='vq')
                    arm=trace(messages,ctrl)
                    arms[name]=arm
                    old.export(raw,seed,rep,name,arm)
                    records[seed][rep][name]=arm['metrics']
                vq=arms['vq']
                key=f'{seed}/{rep}'
                pairs[key]={}
                trials[key]=[]
                for name in ('old_bc','bc','rule','no_vq','masked'):
                    s,l=old.event_diffs(vq,arms[name],[seed,rep,name,'',''],diffs)
                    pairs[key][name]=dict(saved=s,lost=l,**old.batch_diffs(vq,arms[name],[seed,rep,name],changes))
                for i,((b,k),(a,alt,_,_)) in enumerate(vq['direct'].items()):
                    old.check_time(start)
                    s=l=''
                    if i<8:
                        branch=old.trace(messages,p.Controller(models[rep]['vq'],queues=True,override=(b,k,alt)))
                        old.check_prefix(vq,branch,b,k,alt)
                        s,l=old.event_diffs(vq,branch,[seed,rep,'one_action',b,k],local)
                        trials[key].append(dict(batch=b,micro=k,saved=s,lost=l,branch_resource=branch['metrics']['resource'],
                                                branch_status=branch['metrics']['status']))
                    flips.writerow([seed,rep,b,k,b*5000,a,alt,vq['cutoffs'][b][1],int(i<8),s,l])
            print('Settled',seed,flush=True)
    old.check_time(start)
    results=dict(by_source=records,pairs=pairs,single_interventions=trials)
    draws=np.random.default_rng(3401).integers(0,len(EVAL),(10000,len(EVAL)))
    summaries={}
    for left,right in [('bc','old_bc'),('vq','rule'),('vq','bc'),('vq','no_vq'),('vq','masked')]:
        delta=[]
        for rec in records.values():
            delta.append([rec[r][left]['timely']-(rec['rule'] if right=='rule' else rec[r][right])['timely'] for r in old.REPLICAS])
        means=np.mean(delta,axis=1)
        summaries[f'{left}-{right}']=dict(net=np.sum(delta,axis=0).tolist(),mean=means.mean(),
                                           ci=np.quantile(means[draws].mean(1),[.025,.975]).tolist())
    results['summary']=summaries
    old.write_json(out/'results.json',results)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ART)
    out=parser.parse_args().out
    out.mkdir(parents=True,exist_ok=True)
    if (out/'run.json').exists():
        raise ValueError('choose a fresh output directory')
    assert old.sha(ART/'PROTOCOL.md')==PROTOCOL
    assert not set(EVAL).intersection(old.DEMOS+old.TRAIN+old.EVAL)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    start=time.monotonic()
    run=dict(status='training',protocol=PROTOCOL,code=old.sha(Path(__file__)),evaluation=EVAL,
             demonstration=old.DEMOS,training=old.TRAIN,replicas=old.REPLICAS,torch=torch.__version__)
    old.write_json(out/'run.json',run)
    fit(out,start)
    run.update(status='frozen',weights={f.name:old.sha(f) for f in out.glob('*.pt')})
    old.write_json(out/'run.json',run)
    evaluate(out,start)
    run.update(status='complete',seconds=time.monotonic()-start)
    old.write_json(out/'run.json',run)


if __name__=='__main__':
    main()
