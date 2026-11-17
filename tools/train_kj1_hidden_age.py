"""Quota PPO with a shared bank of public-history conditional whole-layout labels."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np
import torch

from tools import kj1_conditional_age_training as age

trial, base, policy, ppo, OUT = age.trial, age.base, age.policy, age.trial.ppo, age.OUT


def load_layout(group, enabled):
    if group.get("absent"):
        return None
    path = OUT / f"steps_{group['group']}.npz"
    assert base.checksum(path) == group["steps"]
    with np.load(path) as data:
        raw, queues, mask, actions = [
            torch.from_numpy(np.concatenate((data[key+"0"], data[key+"1"])))
            for key in ("x", "q", "m", "a")]
    assert len(actions)==8 and mask[torch.arange(8),actions].all()
    return raw, queues if enabled else torch.zeros_like(queues), mask, actions


def margin(model, layout):
    raw, queues, mask, actions = layout
    logits, _ = model(raw, queues, mask)
    selected = logits.log_softmax(1).gather(1, actions[:,None]).squeeze(1)
    return selected[4:].sum()-selected[:4].sum()


def update(model, optimizer, episodes, enabled, generator, layout, gap):
    rows = [r for ep,_ in episodes for r in ep]
    credits = [ppo.credit(ep,journal) for ep,journal in episodes]
    adv, target = (torch.from_numpy(np.concatenate(v).astype(np.float32)) for v in zip(*credits))
    raw, queues, mask, act = ppo.packed(rows, enabled)
    control = mask.sum(1)>1
    adv = (adv-adv[control].mean())/(adv[control].std(unbiased=False)+1e-8)
    old_log = torch.tensor([r.logp for r in rows], dtype=torch.float32)
    with torch.no_grad():
        scores,_ = model(raw,queues,mask)
        replay_error = float((scores.log_softmax(1).gather(1,act[:,None]).squeeze(1)-old_log).abs().max())
    assert replay_error<3e-5
    steps = visits = 0
    for _ in range(4):
        for part, ix in enumerate(torch.randperm(len(rows),generator=generator).tensor_split(8)):
            logits, values = model(raw[ix],queues[ix],mask[ix])
            logs = logits.log_softmax(1)
            ratio = (logs.gather(1,act[ix,None]).squeeze(1)-old_log[ix]).exp()
            keep = control[ix]
            loss = .5*((values-target[ix])/128).square().mean()
            if keep.any():
                clipped = torch.minimum(ratio*adv[ix],ratio.clamp(.8,1.2)*adv[ix])
                entropy = -(logs.exp()*logs).sum(1)
                loss = loss-clipped[keep].mean()-.005*entropy[keep].mean()
            if part==0 and layout is not None and gap:
                loss = loss+8*abs(gap)*torch.nn.functional.softplus(-np.sign(gap)*margin(model,layout))
                visits += 1
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),.5)
            optimizer.step()
            steps += 1
    assert steps==32 and visits==4*bool(layout is not None and gap)
    return dict(steps=steps,visits=visits,replay_error=replay_error)


def train(job):
    rep, arm, due = job
    groups = age.read(OUT/"labels.json")["groups"]
    enabled = arm=="vq"
    model = trial.weights(rep,"bc")
    optimizer = torch.optim.Adam(model.parameters(),lr=.0003)
    generator = torch.Generator().manual_seed(rep+1)
    layouts = [load_layout(g,enabled) for g in groups]
    def margins():
        with torch.no_grad():
            return [float(margin(model,l)) if l is not None else None for l in layouts]
    before = margins()
    log = []
    for k,(group,layout) in enumerate(zip(groups,layouts)):
        receipts, episodes = [], []
        for i in range(k*4,k*4+4):
            trial.paired.scales.budget(due)
            seed,lag = base.TRAIN[i],base.CLOCKS[i%2]
            ctrl = trial.Actor(model,vq=enabled,draw=f"{rep}/{seed}",collect=True)
            block,journal,met,_ = trial.execute(seed,lag,ctrl)
            episodes.append((ctrl.decisions,journal))
            receipts.append([seed,lag,met["on"],met["flex"],met["actual"],met["locked"],
                             met["grants"],trial.trace_hash(block["decisions"])])
        record = update(model,optimizer,episodes,enabled,generator,layout,group.get("gap",0))
        log.append(dict(group=k,episodes=receipts,**record))
    assert bool(torch.count_nonzero(model.queues.weight))==enabled
    assert sum(r["steps"] for r in log)==512
    assert [ep[0] for r in log for ep in r["episodes"]]==list(base.TRAIN)
    path = OUT/f"{arm}_{rep}.pt"
    torch.save(model.state_dict(),path)
    log_path = OUT/f"train_{arm}_{rep}.json"
    base.save(log_path,dict(updates=log,bc_margin=before,trained_margin=margins()))
    return dict(rep=rep,arm=arm,model=base.checksum(path),log=base.checksum(log_path),
                start=base.checksum(trial.OUT/f"bc_{rep}.pt"))


def main():
    reg = OUT/"training.json"
    if reg.exists():
        raise FileExistsError(reg)
    labels = age.read(OUT/"labels.json")
    assert labels["status"]=="complete" and labels["protocol"]==base.checksum(OUT/"PROTOCOL.md")
    assert labels["code"]==base.checksum(Path(age.__file__))
    assert [g["group"] for g in labels["groups"]]==list(range(16))
    for g in labels["groups"]:
        if not g.get("absent"):
            assert g["prefix"]==base.checksum(OUT/f"prefix_{g['group']}.json")
            assert len(g["samples"])==4 and g["gap"]==np.mean([s["diff"] for s in g["samples"]])
    prior = age.read(trial.OUT/"training.json")
    assert prior["status"]=="complete"
    for rep in trial.REPS:
        assert base.checksum(trial.OUT/f"bc_{rep}.pt")==prior["files"][f"bc_{rep}.pt"]
    start = time.time()
    state = dict(status="running",labels=base.checksum(OUT/"labels.json"),protocol=labels["protocol"],
                 code=base.checksum(Path(__file__)),demo=prior["demo"]["file"],arms=[])
    base.save(reg,state)
    try:
        with ProcessPoolExecutor(max_workers=4,initializer=age.setup) as pool:
            for row in pool.map(train,[(r,a,start+1080) for r in trial.REPS for a in trial.ARMS]):
                state["arms"].append(row)
                base.save(reg,state)
        for rep in trial.REPS:
            left,right=(age.read(OUT/f"train_{a}_{rep}.json") for a in trial.ARMS)
            assert left["bc_margin"]==right["bc_margin"]
            assert left["updates"][0]["episodes"]==right["updates"][0]["episodes"]
        state["status"]="complete"
    except Exception as exc:
        state.update(status="failed",error=repr(exc))
        raise
    finally:
        state["seconds"]=time.time()-start
        base.save(reg,state)


if __name__=="__main__":
    main()
