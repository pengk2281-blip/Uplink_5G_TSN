from copy import deepcopy
import numpy as np
import torch
from ..g8_rl_exploratory_learning_v2.common import Networks,parameter_hash
from ..g8_rl_unified_acceptance_v1.core import proposal_gate
from .common import OUT,write,sha,plain

def tensor(value,dtype=torch.float64):return torch.tensor(value,dtype=dtype)

def phi(mean):
    active=np.asarray(mean[1:])>1e-8;c=np.zeros(5)
    if active.any():c[1:]=active.astype(float)/active.sum()
    else:c[0]=1
    return c.tolist()

class Learner:
    def __init__(self,method,arm,seed):
        self.method=method;self.arm=arm;self.seed=seed;self.id=f'{method}_{arm}_seed{seed}'
        self.nets=Networks(seed)
        self.actor_optimizer=torch.optim.Adam(self.nets.actor.parameters(),lr=.003,eps=1e-8)
        self.critic_optimizer=torch.optim.Adam(self.nets.critic.parameters(),lr=.003,eps=1e-8)
        self.initial_actor=parameter_hash(self.nets.actor);self.initial_critic=parameter_hash(self.nets.critic)
        self.logs=[];self.episodes=0;self.previous_mean=None;self.previous_receipts=[];self.commitment=None
    def prepare_batch(self,execution_count):
        assert self.commitment is None and self.episodes%8==0
        coeff=None if self.method=='O' else ([1.,0.,0.,0.,0.] if self.previous_mean is None else phi(self.previous_mean))
        self.commitment=dict(update=len(self.logs)+1,episode=self.episodes+1,
            coefficients=coeff,previous_completed_update=len(self.logs),prior_report_hashes=list(self.previous_receipts),
            before_next_execution=execution_count+1,actor_hash=parameter_hash(self.nets.actor))
        write(OUT/'commitments'/self.id/f'{len(self.logs)+1:02d}.json',self.commitment)
    def update(self,batch,budget):
        assert len(batch)==8 and self.commitment is not None
        assert self.commitment['actor_hash']==parameter_hash(self.nets.actor)
        returns=tensor(np.asarray([b['costs'] for b in batch]));mean=returns.mean(0)
        active=mean[1:]>1e-8
        if self.method=='O':
            coeff=torch.zeros(5,dtype=torch.float64)
            if active.any():coeff[1:]=active.double()/active.sum()
            else:coeff[0]=1
        else:coeff=tensor(self.commitment['coefficients'])
        probabilities=[];loss=torch.tensor(0.,dtype=torch.float64);states=[]
        for i,b in enumerate(batch):
            for r in b['learning']:
                p=self.nets.probabilities(tensor(r['x']),tensor(r['mask'],torch.bool));probabilities.append(p.detach())
                assert torch.allclose(p.detach(),tensor(r['behavior_probabilities']),atol=1e-14,rtol=1e-12)
                baseline=tensor(r['critic_before_batch_update']);advantage=((returns[i]-baseline)*coeff).sum().detach()
                loss=loss+advantage*p[r['chosen']].log()/96;states.append(tensor(r['state']))
        before=parameter_hash(self.nets.actor);old=[p.detach().clone() for p in self.nets.actor.parameters()]
        optimizer_before=deepcopy(self.actor_optimizer.state_dict())
        self.actor_optimizer.zero_grad();loss.backward()
        grad=float(torch.nn.utils.clip_grad_norm_(self.nets.actor.parameters(),1.))
        assert np.isfinite(grad) and torch.isfinite(loss)
        budget.optimizer('RL_actor');self.actor_optimizer.step();proposal=[p.detach().clone() for p in self.nets.actor.parameters()]
        accepted=False;fraction=0.;candidates=[]
        for alpha in (1.,.5,.25,.125):
            budget.check()
            with torch.no_grad():
                for p,a,b in zip(self.nets.actor.parameters(),old,proposal):p.copy_(a+alpha*(b-a))
                diffs=[];kls=[];at=0
                for b in batch:
                    newlog=oldlog=0.
                    for r in b['learning']:
                        p=self.nets.probabilities(tensor(r['x']),tensor(r['mask'],torch.bool));q=probabilities[at];at+=1
                        newlog+=p[r['chosen']].log();oldlog+=r['behavior_logp']
                        kls.append((q*(q.clamp_min(1e-300).log()-p.clamp_min(1e-300).log())).sum())
                    diffs.append(newlog-oldlog)
                ratios=torch.stack(diffs).exp();proxy=(ratios[:,None]*returns).mean(0);kl=float(torch.stack(kls).mean())
                assert torch.isfinite(proxy).all() and np.isfinite(kl)
                if self.method=='O':
                    if active.any():ok=float(proxy[1:].clamp_min(0).max())<=float(mean[1:].clamp_min(0).max())+1e-8
                    else:ok=float(proxy[1:].max())<=1e-8 and float(proxy[0])<=float(mean[0])+1e-8
                    decision=dict(proposal_passed=bool(ok and kl<=.01),mode='REPAIR' if active.any() else 'TIME')
                else:decision=proposal_gate(mean.tolist(),proxy.tolist(),kl)
                candidates.append(dict(alpha=alpha,proxy=proxy.tolist(),KL=kl,decision=decision))
                if decision['proposal_passed']:accepted=True;fraction=alpha;break
        if not accepted:
            with torch.no_grad():
                for p,a in zip(self.nets.actor.parameters(),old):p.copy_(a)
            self.actor_optimizer.load_state_dict(optimizer_before)
        target=returns.repeat_interleave(12,0);prediction=self.nets.critic(torch.stack(states))
        closs=(prediction-target).square().mean()
        self.critic_optimizer.zero_grad();closs.backward()
        cgrad=float(torch.nn.utils.clip_grad_norm_(self.nets.critic.parameters(),1.))
        assert np.isfinite(cgrad) and torch.isfinite(closs)
        budget.optimizer('RL_critic');self.critic_optimizer.step()
        self.logs.append(dict(update=len(self.logs)+1,ending_episode=self.episodes,method=self.method,
            loss=float(loss.detach()),actor_gradient_norm=grad,critic_gradient_norm=cgrad,critic_mse=float(closs.detach()),
            restoration=bool(active.any()),coefficients=coeff.tolist(),mean_cost_delta_pp=mean.tolist(),
            accepted=accepted,step_fraction=fraction,candidates=candidates,
            actor_before=before,actor_after=parameter_hash(self.nets.actor),commitment=self.commitment,
            direct_time_nonzero_episodes=sum(abs(b['costs'][0])>1e-8 and float(coeff[0])!=0 for b in batch),
            public_terminal_receipts=[b['receipt'] for b in batch]))
        if not accepted:assert before==parameter_hash(self.nets.actor)
        self.previous_mean=mean.tolist();self.previous_receipts=[b['receipt'] for b in batch];self.commitment=None
    def save(self,label):
        p=OUT/'weights'/f'{self.id}_{label}.pt';p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('xb') as stream:
            torch.save(dict(id=self.id,method=self.method,arm=self.arm,seed=self.seed,episodes=self.episodes,
                actor=self.nets.actor.state_dict(),critic=self.nets.critic.state_dict(),
                generator=self.nets.generator.get_state(),actor_optimizer=self.actor_optimizer.state_dict(),
                critic_optimizer=self.critic_optimizer.state_dict(),logs=self.logs,
                actor_hash=parameter_hash(self.nets.actor),initial_actor=self.initial_actor),stream)
        return dict(id=self.id,method=self.method,arm=self.arm,seed=self.seed,path=p.as_posix(),sha256=sha(p),
            actor_hash=parameter_hash(self.nets.actor),episodes=self.episodes)

def load_networks(record):
    assert sha(record['path'])==record['sha256']
    saved=torch.load(record['path'],map_location='cpu',weights_only=False);nets=Networks(saved['seed'])
    nets.actor.load_state_dict(saved['actor']);nets.critic.load_state_dict(saved['critic'])
    nets.generator.set_state(saved['generator']);assert parameter_hash(nets.actor)==record['actor_hash']
    return nets

def train_bc(seed,demos,budget):
    assert len(demos)==384
    nets=Networks(seed);optimizer=torch.optim.Adam(nets.actor.parameters(),lr=.003,eps=1e-8)
    maximum=max(len(r['mask']) for r in demos)
    x=torch.zeros((384,maximum,50),dtype=torch.float64);mask=torch.zeros((384,maximum),dtype=torch.bool)
    targets=torch.tensor([r['chosen'] for r in demos],dtype=torch.int64)
    for i,r in enumerate(demos):
        n=len(r['mask']);x[i,:n]=tensor(r['x']);mask[i,:n]=tensor(r['mask'],torch.bool)
        assert mask[i,targets[i]]
    def log_probs(indices):
        xx=x[indices];logits=nets.actor(xx).squeeze(-1)+.1*xx[:,:,34]
        return torch.log_softmax(logits.masked_fill(~mask[indices],-torch.inf),dim=-1)
    def quality():
        with torch.no_grad():
            lp=log_probs(torch.arange(384));ce=float(-lp[torch.arange(384),targets].mean())
            multi=mask.sum(1)>1;correct=lp.argmax(1)==targets
            return dict(cross_entropy=ce,multi_H_rows=int(multi.sum()),
                multi_H_top1=None if not multi.any() else float(correct[multi].double().mean()),
                forced_rows=int((~multi).sum()),all_top1=float(correct.double().mean()))
    initial=quality();rng=torch.Generator().manual_seed(seed+2026101601);losses=[]
    for epoch in range(64):
        order=torch.randperm(384,generator=rng)
        for start in range(0,384,96):
            indices=order[start:start+96];lp=log_probs(indices)
            loss=-lp[torch.arange(len(indices)),targets[indices]].mean()
            optimizer.zero_grad();loss.backward();norm=float(torch.nn.utils.clip_grad_norm_(nets.actor.parameters(),1.))
            assert torch.isfinite(loss) and np.isfinite(norm)
            budget.optimizer('BC_actor');optimizer.step();losses.append(float(loss.detach()))
    assert len(losses)==256;final=quality();name=f'BC_VQ_seed{seed}'
    p=OUT/'weights'/f'{name}_final256.pt';p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as stream:
        torch.save(dict(seed=seed,actor=nets.actor.state_dict(),critic=nets.critic.state_dict(),
            generator=nets.generator.get_state(),actor_hash=parameter_hash(nets.actor),optimizer=optimizer.state_dict()),stream)
    quality_record=dict(seed=seed,initial=initial,final=final,updates=256,unique_labels=384,
        row_exposures=24576,losses=losses,fit_hint_passed=final['multi_H_top1'] is not None and final['multi_H_top1']>=.95)
    write(OUT/'BC'/f'seed{seed}.json',quality_record)
    return dict(id=name,method='BC',arm='VQ',seed=seed,path=p.as_posix(),sha256=sha(p),
        actor_hash=parameter_hash(nets.actor),updates=256,quality=quality_record)
