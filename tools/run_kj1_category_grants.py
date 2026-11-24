"""Paired industrial H10 policies with a flat or conditional categorical actor."""
from collections import Counter
import copy
import gzip
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn

from tools import run_kj1_window_contract_ppo as base
from tools import run_kj1_window_value_scale as scaled
from tools import review_kj1_srs_contention as look

policy = base.policy
OUT = base.OUT.with_name('industrial_category_grant_20261117')
HELD = range(781900,781924)
ARMS = ('flat_no','flat_vq','split_no','split_vq')
# Keys are physical actions, including STOP, in their existing fixed-width format.
KEYS = ([(0,u,pos) for u in policy.FLEX for pos in range(2)] +
        [(1+retry,u,pos) for u in policy.air.EVENT_UES for retry in range(2) for pos in range(2)] +
        [(3,-1,-1)])
INDEX = {key:i for i,key in enumerate(KEYS)}
GROUPS = np.array([key[0] for key in KEYS])


def grant_key(grant):
    if grant is None:
        return (3,-1,-1)
    category = 0 if grant.ue in policy.FLEX else 1+int(grant.retry)
    return (category,grant.ue,grant.slot%2)


def group_logmass(scores):
    events = scores[:,8:56].reshape(-1,12,4)
    return torch.stack((scores[:,:8].logsumexp(1),events[:,:,:2].logsumexp((1,2)),
                        events[:,:,2:].logsumexp((1,2)),scores[:,56]),dim=1)


class Actor(nn.Module):
    def __init__(self, replica, split):
        super().__init__()
        self.scale = 128
        self.split = split
        self.leaves = scaled.start_net(replica,self.scale)
        self.reference = copy.deepcopy(self.leaves).requires_grad_(False)
        self.categories = nn.Linear(80,4)
        nn.init.zeros_(self.categories.weight)
        nn.init.zeros_(self.categories.bias)
        self.register_buffer('groups',torch.tensor(GROUPS))

    def forward(self, raw, queues, mask):
        leaf = self.leaves
        h = torch.tanh(leaf.raw(raw)+leaf.queues(queues))
        stations = h[:,:-1]
        pooled = torch.cat((stations.mean(1),stations.amax(1)),dim=-1)
        rows = torch.cat((h,pooled[:,None,:].expand(-1,h.size(1),-1)),dim=-1)
        scores = leaf.actor(rows).squeeze(-1).masked_fill(~mask,-1e9)
        category = self.categories(pooled)
        if self.split:
            # Frozen BC specifies only the initial category mass. The trainable
            # category head and within-class candidate scores can override it.
            with torch.no_grad():
                prior,_ = self.reference(raw,torch.zeros_like(queues),mask)
            category = category + (group_logmass(prior)-group_logmass(scores))
        joint = (scores+category[:,self.groups]).masked_fill(~mask,-1e9)
        return joint, leaf.critic(pooled).squeeze(-1)*self.scale


def choose_index(probabilities, options, uniform):
    weights = probabilities[options]
    cdf = weights.cumsum()
    i = int(np.searchsorted(cdf,uniform*cdf[-1],side='right'))
    return int(options[min(i,len(options)-1)])


def decode(logs, mask, split, uniform=None):
    legal = np.flatnonzero(mask)
    if len(legal)==1:
        return int(legal[0])
    if uniform is None and not split:
        return int(legal[logs[legal].argmax()])
    prob = np.zeros_like(logs,dtype=np.float64)
    prob[legal] = np.exp(logs[legal].astype(np.float64)-logs[legal].max())
    mass = np.bincount(GROUPS[legal],prob[legal],minlength=4)
    classes = np.flatnonzero(mass>0)
    if uniform is None:
        c = int(mass.argmax())
        members = legal[GROUPS[legal]==c]
        return int(members[logs[members].argmax()])
    if not split:
        # Use the same quantile coupling across arms, in category then leaf order.
        ordered = legal[np.argsort(GROUPS[legal],kind='stable')]
        return choose_index(prob,ordered,uniform)
    c = choose_index(mass,classes,uniform)
    inner = np.clip((uniform*mass.sum()-mass[:c].sum())/mass[c],0,1)
    return choose_index(prob,legal[GROUPS[legal]==c],inner)


class Controller:
    def __init__(self, model, vq, draw=None, joint=False):
        self.model,self.vq,self.draw,self.joint = model,vq,draw,joint
        self.collect = draw is not None
        self.context = None
        self.decisions,self.picks = [],[]
        self.stats = Counter()

    def choose(self,state):
        batch = state.tick//base.AIR.CYCLE
        if self.context is None or batch!=self.context.batch:
            self.context = policy.BatchHistory(state)
            self.micro = 0
        else:
            self.micro += 1
        menu,physical_size = self.context.menu(state)
        # Reconstruct the tree independently from UE, retry flag and slot.
        tree = {grant_key(g):g for g in menu.values()}
        assert len(tree)==len(menu) and all(menu[INDEX[k]] is g for k,g in tree.items())
        logp=value=0.
        if self.collect or len(menu)>1:
            raw,q,mask = policy.encode(state,self.context,menu)
            with torch.inference_mode():
                scores,values=self.model(torch.from_numpy(raw[None]),
                    torch.from_numpy((q if self.vq else np.zeros_like(q))[None]),torch.from_numpy(mask[None]))
                logs=scores[0].log_softmax(0).numpy()
                value=float(values[0])
            uniform=None
            if self.collect:
                key=f'{self.draw}/{batch}/{self.micro}'.encode()
                uniform=int.from_bytes(hashlib.sha256(key).digest()[:8],'big')/2**64
            chosen=decode(logs,mask,self.model.split and not self.joint,uniform)
            logp=float(logs[chosen])
            if self.collect:
                self.decisions.append(policy.ppo.Decision(batch,self.micro,raw,q,mask,chosen,logp,value,None))
        else:
            chosen=next(iter(menu))
        if not self.collect:
            self.picks.append((batch,self.micro,chosen,physical_size,len(menu),None))
        return tree[KEYS[chosen]]


class StationaryPrior:
    """Both learners and the rule have the original public per-round radio prior."""
    def at(self,cutoff):
        return {},dict.fromkeys(policy.air.EVENT_UES,1.-float(base.EVENT_RATE))


def short_lookahead(src):
    ctrl=look.Controller(StationaryPrior(),'look')
    ep=policy.dyn.Episode(base.PROFILE,src[0],ctrl,src[1],src[2])
    while not ep.complete:
        ep.step()
    return ep,ep.result()


def preflight():
    assert len(INDEX)==len(KEYS)==policy.STOP+1
    assert [np.sum(GROUPS==c) for c in range(4)]==[8,24,24,1]
    result=base.tests()
    ids, menus, states=set(),set(),0
    largest_error=0.
    class VerifyMenus(policy.Controller):
        def choose(self,state):
            chosen=super().choose(state)
            menu,_=self.context.menu(state)
            tree={grant_key(g):g for g in menu.values()}
            assert {INDEX[path]:g for path,g in tree.items()}==menu
            assert tree[grant_key(chosen)]==chosen
            return chosen
    for lag in base.CLOCKS:
        ctrl=VerifyMenus(collect=True)
        base.rollout(base.inputs(761001,lag),ctrl)
        for d in ctrl.decisions:
            allowed=np.flatnonzero(d.mask)
            assert {INDEX[KEYS[a]] for a in allowed}==set(allowed)
            ids.update(allowed.tolist())
            menus.add(tuple(allowed))
        for replica in base.REPLICAS:
            flat,split=Actor(replica,False),Actor(replica,True)
            for offset in range(0,len(ctrl.decisions),96):
                chunk=ctrl.decisions[offset:offset+96]
                x,q,m,_=policy.ppo.packed(chunk,True)
                with torch.no_grad():
                    p=flat(x,torch.zeros_like(q),m)[0].softmax(1)
                    for queues in (q,torch.zeros_like(q)):
                        joint=split(x,queues,m)[0]
                        largest_error=max(largest_error,float((joint.softmax(1)-p).abs().max()))
                    for row,mask in zip(joint.numpy(),m.numpy()):
                        for u in (0.,.183,.503,.914):
                            assert decode(row,mask,True,u)==decode(row,mask,False,u)
            states+=len(ctrl.decisions)
    assert largest_error<2e-6
    return dict(**result,all_labels=len(KEYS),fixture_seen_labels=len(ids),fixture_menus=len(menus),
                replica_decisions=states,max_initial_physical_probability_error=largest_error)


def checkpoint(rep,arm,node):
    return OUT/f'{arm}_{rep}_{node}.pt'


def train():
    for rep in base.REPLICAS:
        expected=json.loads((base.OUT/'run.json').read_text('utf8'))['frozen_weights'][f'bc_{rep}.pt']
        assert base.checksum(base.OUT/f'bc_{rep}.pt')==expected
        for arm in ARMS:
            record=OUT/f'train_{rep}_{arm}.json'
            if record.exists():
                data=json.loads(record.read_text('utf8'))
                assert all(base.checksum(OUT/k)==v for k,v in data['weights'].items())
                continue
            start=time.monotonic()
            torch.manual_seed(rep)
            model=Actor(rep,arm.startswith('split'))
            vq=arm.endswith('_vq')
            optimizer=torch.optim.Adam((p for p in model.parameters() if p.requires_grad),lr=.0003)
            rng=torch.Generator().manual_seed(rep+1)
            updates=[]
            for off in range(0,len(base.TRAIN),4):
                episodes=[]
                for i in range(off,off+4):
                    seed=base.TRAIN[i]
                    ctrl=Controller(model,vq,f'{rep}/{seed}')
                    ep,journal=base.rollout(base.inputs(seed,base.CLOCKS[i%2]),ctrl)
                    base.verify_contract(receipt_rows(ep,journal))
                    episodes.append((ctrl.decisions,journal))
                updates.append(scaled.update_scaled(model,optimizer,episodes,vq,rng))
                if off+4 in (32,64):
                    torch.save(model.state_dict(),checkpoint(rep,arm,off+4))
            assert bool(torch.count_nonzero(model.leaves.queues.weight))==vq
            weights={p.name:base.checksum(p) for p in [checkpoint(rep,arm,n) for n in (32,64)]}
            base.save(record,dict(updates=updates,weights=weights,bc_sha256=expected,
                                  seconds=time.monotonic()-start,trainable=sum(p.numel() for p in model.parameters() if p.requires_grad)))
            print('frozen',rep,arm,flush=True)


def receipt_rows(ep,journal):
    return [[m.ue,m.seq,m.born,m.due,end,int(ok)] for m,(end,ok) in sorted(journal.items())]


def evaluate():
    models={}
    for rep in base.REPLICAS:
        for arm in ARMS:
            for n in (32,64):
                model=Actor(rep,arm.startswith('split'))
                model.load_state_dict(torch.load(checkpoint(rep,arm,n),weights_only=True))
                models[rep,arm,n,False]=model.eval()
                if n==64 and model.split:
                    models[rep,arm,n,True]=model
        for arm in ('flat_bc','split_bc'):
            models[rep,arm,0,False]=Actor(rep,arm.startswith('split')).eval()
    for seed in HELD:
        path=OUT/f'held_{seed}.jsonl.gz'
        if path.exists():
            with gzip.open(path,'rt') as stream:
                cached=[json.loads(line) for line in stream]
            assert len(cached)==2*(1+len(models))
            continue
        temp=path.with_suffix('.partial')
        with gzip.open(temp,'wt',encoding='utf8',compresslevel=2) as stream:
            for lag in base.CLOCKS:
                src=base.inputs(seed,lag)
                for key,model in [(None,None),*models.items()]:
                    if key is None:
                        rep,arm,n,joint=0,'look',0,False
                        ep,journal=short_lookahead(src)
                    else:
                        rep,arm,n,joint=key
                        ep,journal=base.rollout(src,Controller(model,arm.endswith('_vq'),joint=joint))
                    rows=receipt_rows(ep,journal)
                    flows=base.verify_contract(rows)
                    events=[row for row in rows if row[0]>=12]
                    rec=dict(seed=seed,lag=lag,rep=rep,arm=arm,node=n,joint=joint,flows=flows,
                             events=events,cost=dict(ep.runtime.resource),grants=len(ep.grant_log))
                    stream.write(json.dumps(rec,separators=(',',':'))+'\n')
        temp.replace(path)
        if (seed-HELD.start+1)%6==0:
            print('held sources settled',seed-HELD.start+1,flush=True)


def main():
    scaled.setup()
    start=time.monotonic()
    hashes={str(p.relative_to(base.ROOT)):base.checksum(p) for p in
        [Path(__file__),Path(policy.__file__),Path(base.__file__),Path(scaled.__file__),
         Path(look.__file__),OUT/'PROTOCOL.md']}
    stamp=OUT/'preflight.json'
    if stamp.exists():
        assert json.loads(stamp.read_text('utf8'))['hashes']==hashes
    else:
        base.save(stamp,dict(hashes=hashes,tests=preflight(),pid=os.getpid()))
    print('equivalence verified; PID',os.getpid(),flush=True)
    train()
    evaluate()
    base.save(OUT/'completion.json',dict(elapsed_seconds=time.monotonic()-start,hashes=hashes,
        held_sha256={p.name:base.checksum(p) for p in sorted(OUT.glob('held_*.jsonl.gz'))}))


if __name__=='__main__':
    main()
