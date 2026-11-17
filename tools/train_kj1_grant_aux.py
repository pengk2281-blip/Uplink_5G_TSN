"""On-policy action-conditioned auxiliary return for industrial H10 PPO."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from tools import run_kj1_window_value_scale as scales

base, policy, ppo = scales.base, scales.policy, scales.ppo
OUT = scales.OUT.with_name('industrial_grant_aux_v1_20261116')
NEW = range(763900, 763924)
ARMS = ('no', 'vq')


def read(path):
    return json.loads(path.read_text('utf8'))


class AuxiliaryNet(scales.GrantNet):
    def __init__(self):
        super().__init__(128)
        self.relative = torch.nn.Linear(40, 1, bias=False)
        torch.nn.init.zeros_(self.relative.weight)

    def heads(self, raw, queues, mask):
        hidden = torch.tanh(self.raw(raw) + self.queues(queues))
        stations = hidden[:, :-1, :]
        pool = torch.cat((stations.mean(1), stations.amax(1)), dim=-1)
        rows = torch.cat((hidden, pool[:, None, :].expand(-1, hidden.size(1), -1)), dim=-1)
        candidates = self.actor[1](self.actor[0](rows))
        logits = self.actor[2](candidates).squeeze(-1).masked_fill(~mask, -1e9)
        return logits, self.critic(pool).squeeze(-1)*self.scale, self.relative(candidates).squeeze(-1)


def basename(rep, arm):
    return OUT/f'{arm}_{rep}'


def auxiliary_targets(episodes):
    returns = np.stack([scales.actual_returns(journal)[1] for _,journal in episodes])
    assert returns.shape == (4, 205)
    residual = returns - (returns.sum(axis=0,keepdims=True)-returns)/3
    assert np.allclose(residual.sum(axis=0),0)
    targets, counts = [], Counter()
    for values,(rows,_) in zip(residual,episodes):
        last = {d.batch: d.micro for d in rows if d.action != policy.STOP}
        for d in rows:
            targets.append(values[d.batch])
            if d.mask.sum()<=1:
                continue
            if d.action == policy.STOP:
                counts['stop'] += 1
                continue
            section = 'last' if d.micro == last[d.batch] else 'earlier'
            counts[section] += 1
            if 8 <= d.action < policy.STOP:
                mode = 'retry' if (d.action-8)%4>=2 else 'fresh'
                counts[section+'_'+mode] += 1
    return torch.tensor(targets,dtype=torch.float32), max(1.,float(np.sqrt(np.mean(residual**2)))), counts


def update(model, optimizer, episodes, use_queues, rng, units):
    rows = [row for records,_ in episodes for row in records]
    pairs = [ppo.credit(records,journal) for records,journal in episodes]
    adv,targets = (torch.from_numpy(np.concatenate(p).astype(np.float32)) for p in zip(*pairs))
    raw,queues,mask,actions = ppo.packed(rows,use_queues)
    old = torch.tensor([d.logp for d in rows],dtype=torch.float32)
    control = mask.sum(1)>1
    adv = (adv-adv[control].mean())/(adv[control].std(unbiased=False)+1e-8)
    outcome, rms, counts = auxiliary_targets(episodes)
    units = rms if units is None else units
    outcome /= units
    with torch.no_grad():
        first, first_value = model(raw,queues,mask)
        check,value,_ = model.heads(raw,queues,mask)
        assert torch.equal(first,check) and torch.equal(first_value,value)
        old_probs = first.softmax(1)
        replay_error = float((first.log_softmax(1).gather(1,actions[:,None]).squeeze(1)-old).abs().max())
        assert replay_error < 3e-5
    losses=[]
    for _ in range(4):
        for ix in torch.randperm(len(rows),generator=rng).tensor_split(8):
            logits,values,q_values = model.heads(raw[ix],queues[ix],mask[ix])
            logs=logits.log_softmax(1)
            ratio=(logs.gather(1,actions[ix,None]).squeeze(1)-old[ix]).exp()
            active=control[ix]
            loss=.5*((values-targets[ix])/128).square().mean()
            if active.any():
                clipped=torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix])
                entropy=-(logs.exp()*logs).sum(1)
                selected=q_values.gather(1,actions[ix,None]).squeeze(1)
                relative=selected-(old_probs[ix]*q_values).sum(1)
                aux=.5*(relative[active]-outcome[ix][active]).square().mean()
                loss=loss-clipped[active].mean()-.005*entropy[active].mean()+aux
                losses.append(float(aux.detach()))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),.5)
            optimizer.step()
    return units,dict(aux_loss=float(np.mean(losses)), rms=rms, controllable=int(control.sum()),
                      sampling=counts, replay_error=replay_error)


def train(job):
    rep,arm,deadline=job
    init=scales.start_net(rep,128)
    model=AuxiliaryNet()
    missing=model.load_state_dict(init.state_dict(),strict=False)
    assert missing.missing_keys==['relative.weight'] and not missing.unexpected_keys
    opt=torch.optim.Adam(model.parameters(),lr=.0003)
    rng=torch.Generator().manual_seed(rep+1)
    units=None
    log=[]
    prior=read(scales.OUT/f'train_{rep}_{"no_vq" if arm=="no" else "vq"}_s128.json')
    started=time.monotonic()
    for off in range(0,64,4):
        episodes, traces=[],[]
        for i in range(off,off+4):
            scales.budget(deadline)
            seed,lag=base.TRAIN[i],base.CLOCKS[i%2]
            ctrl=policy.Controller(model,vq=arm=='vq',draw=f'{rep}/{seed}',collect=True)
            ep,journal=base.rollout(base.inputs(seed,lag),ctrl)
            base.verify_contract(base.capture(ep,journal,ctrl)['messages'])
            episodes.append((ctrl.decisions,journal))
            traces.append([seed,lag,len(ep.grant_log),sum(ok for m,(_,ok) in journal.items() if not m.periodic)])
        if off==0:
            assert traces==prior[0]['episodes']
        units,metrics=update(model,opt,episodes,arm=='vq',rng,units)
        log.append(dict(update=off//4+1,episodes=traces,**metrics))
    assert bool(torch.count_nonzero(model.queues.weight))==(arm=='vq')
    assert float(model.relative.weight.norm().detach())>0
    stem=basename(rep,arm)
    torch.save(model.state_dict(),stem.with_suffix('.pt'))
    net=scales.GrantNet(128)
    net.load_state_dict({k:v for k,v in model.state_dict().items() if not k.startswith('relative.')})
    x,q,m,_=ppo.packed(episodes[-1][0],arm=='vq')
    with torch.no_grad():
        assert all(torch.equal(a,b) for a,b in zip(model(x,q,m),net(x,q,m)))
    torch.save(net.state_dict(),OUT/(stem.name+'_deploy.pt'))
    base.save(stem.with_suffix('.json'),dict(rep=rep,arm=arm,aux_units=units,steps=512,
              seconds=time.monotonic()-started,records=log,aux_params=model.relative.weight.numel()))
    return rep,arm,units


def main():
    start=time.time()
    reg=OUT/'training.json'
    if reg.exists():
        raise FileExistsError(reg)
    original,scaled=read(base.OUT/'run.json'),read(scales.OUT/'run.json')
    assert original['status']==scaled['status']=='complete' and scaled['scale']==128
    hashes={}
    for manifest in (original,scaled):
        for p,digest in manifest['code'].items():
            assert base.checksum(base.ROOT/p)==digest
            hashes[p]=digest
    for rep in base.REPLICAS:
        for arm in ARMS:
            p=scales.name(rep,'no_vq' if arm=='no' else 'vq',128,16)
            assert base.checksum(p)==scaled['weights'][p.name]
            hashes[str(p.relative_to(base.ROOT))]=base.checksum(p)
        p=base.OUT/f'bc_{rep}.pt'
        assert base.checksum(p)==original['frozen_weights'][p.name]
        hashes[str(p.relative_to(base.ROOT))]=base.checksum(p)
    used = set(base.DEMO) | set(base.TRAIN) | set(base.HELD) | set(scales.NEW) | set(scales.DEV)
    used.update(range(761500,761512))
    assert not set(NEW) & used
    for p in (Path(__file__).resolve(),OUT/'PROTOCOL.md'):
        hashes[str(p.relative_to(base.ROOT))]=base.checksum(p)
    record=dict(status='running',start=start,pid=os.getpid(),inputs=hashes,arms=[])
    base.save(reg,record)
    try:
        with ProcessPoolExecutor(max_workers=4,initializer=scales.setup) as pool:
            for rec in pool.map(train,[(r,a,start+35*60) for r in base.REPLICAS for a in ARMS]):
                record['arms'].append(rec)
        for rep in base.REPLICAS:
            assert len({u for r,a,u in record['arms'] if r==rep})==1
        record.update(status='complete',frozen={p.name:base.checksum(p) for p in OUT.glob('*.pt')},
                      logs={basename(r,a).with_suffix('.json').name:base.checksum(basename(r,a).with_suffix('.json'))
                            for r in base.REPLICAS for a in ARMS})
    except Exception as exc:
        record.update(status='failed',error=repr(exc))
        raise
    finally:
        record['seconds']=time.time()-start
        base.save(reg,record)
    print(record['status'],record['arms'],flush=True)


if __name__=='__main__':
    main()
