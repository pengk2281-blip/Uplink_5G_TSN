from copy import deepcopy
import numpy as np
import torch
from .common import Networks,OUT,parameter_hash


def tensor(value,dtype=torch.float64):return torch.tensor(value,dtype=dtype)


class Learner:
    def __init__(self,seed,arm):
        self.seed=seed;self.arm=arm;self.nets=Networks(seed)
        self.actor_optimizer=torch.optim.Adam(self.nets.actor.parameters(),lr=.003,eps=1e-8)
        self.critic_optimizer=torch.optim.Adam(self.nets.critic.parameters(),lr=.003,eps=1e-8)
        self.initial_actor=parameter_hash(self.nets.actor);self.initial_critic=parameter_hash(self.nets.critic)
        self.logs=[];self.episodes=0

    def update(self,batch):
        assert len(batch)==8
        returns=tensor(np.asarray([b['costs'] for b in batch]));mean=returns.mean(0)
        active=mean[1:]>1e-8;coeff=torch.zeros(5,dtype=torch.float64)
        if active.any():coeff[1:]=active.double()/active.sum()
        else:coeff[0]=1
        entries=[r for b in batch for r in b['learning']]
        probabilities=[];loss=torch.tensor(0.,dtype=torch.float64);states=[]
        for i,b in enumerate(batch):
            for r in b['learning']:
                p=self.nets.probabilities(tensor(r['x']),tensor(r['mask'],torch.bool));probabilities.append(p.detach())
                assert torch.allclose(p.detach(),tensor(r['behavior_probabilities']),atol=1e-14,rtol=1e-12)
                baseline=tensor(r['critic_before_batch_update'])
                advantage=((returns[i]-baseline)*coeff).sum().detach()
                loss=loss+advantage*p[r['chosen']].log()/96
                states.append(tensor(r['state']))
        before=parameter_hash(self.nets.actor);old=[p.detach().clone() for p in self.nets.actor.parameters()]
        optimizer_before=deepcopy(self.actor_optimizer.state_dict())
        self.actor_optimizer.zero_grad();loss.backward()
        grad=float(torch.nn.utils.clip_grad_norm_(self.nets.actor.parameters(),1.))
        assert np.isfinite(grad) and torch.isfinite(loss)
        self.actor_optimizer.step();proposal=[p.detach().clone() for p in self.nets.actor.parameters()]
        accepted=False;fraction=0.;last_proxy=mean;last_kl=0.
        for alpha in (1.,.5,.25,.125):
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
                if active.any():ok=float(proxy[1:].clamp_min(0).max())<=float(mean[1:].clamp_min(0).max())+1e-8
                else:ok=float(proxy[1:].max())<=1e-8 and float(proxy[0])<=float(mean[0])+1e-8
                last_proxy=proxy;last_kl=kl
                if ok and kl<=.01:
                    accepted=True;fraction=alpha;break
        if not accepted:
            with torch.no_grad():
                for p,a in zip(self.nets.actor.parameters(),old):p.copy_(a)
            self.actor_optimizer.load_state_dict(optimizer_before)
        target=returns.repeat_interleave(12,0);prediction=self.nets.critic(torch.stack(states))
        closs=(prediction-target).square().mean()
        self.critic_optimizer.zero_grad();closs.backward()
        cgrad=float(torch.nn.utils.clip_grad_norm_(self.nets.critic.parameters(),1.))
        assert np.isfinite(cgrad) and torch.isfinite(closs)
        self.critic_optimizer.step()
        self.logs.append(dict(update=len(self.logs)+1,ending_episode=self.episodes,loss=float(loss.detach()),
            actor_gradient_norm=grad,critic_gradient_norm=cgrad,critic_mse=float(closs.detach()),
            restoration=bool(active.any()),coefficients=coeff.tolist(),mean_cost_delta_pp=mean.tolist(),
            accepted=accepted,step_fraction=fraction,proxy_cost_delta_pp=last_proxy.tolist(),sampled_state_KL=last_kl,
            actor_before=before,actor_after=parameter_hash(self.nets.actor),actor_changed=before!=parameter_hash(self.nets.actor)))

    def save(self,label):
        path=OUT/'weights'/f'{self.arm}_seed{self.seed}_{label}.pt';path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('xb') as stream:
            torch.save(dict(seed=self.seed,arm=self.arm,episodes=self.episodes,actor=self.nets.actor.state_dict(),
                critic=self.nets.critic.state_dict(),actor_optimizer=self.actor_optimizer.state_dict(),
                critic_optimizer=self.critic_optimizer.state_dict(),generator=self.nets.generator.get_state(),
                initial_actor=self.initial_actor,initial_critic=self.initial_critic,logs=self.logs),stream)
        return path


def load_networks(path):
    saved=torch.load(path,map_location='cpu',weights_only=False);nets=Networks(saved['seed'])
    nets.actor.load_state_dict(saved['actor']);nets.critic.load_state_dict(saved['critic'])
    nets.generator.set_state(saved['generator']);return nets,saved


def algebra_checks():
    nets=Networks(42);x=torch.zeros((2,50),dtype=torch.float64);x[0,34]=1;x[1,0]=1
    mask=torch.ones(2,dtype=torch.bool);p=nets.probabilities(x,mask)
    assert int(p.argmax())==0
    c=torch.tensor([-.3,.7],dtype=torch.float64);params=tuple(nets.actor.parameters())
    direct=torch.autograd.grad((p*c).sum(),params,retain_graph=True)
    score=torch.autograd.grad((p.detach()*c*p.log()).sum(),params)
    error=max(float((a-b).abs().max()) for a,b in zip(direct,score))
    assert error<1e-12 and sum(float(g.square().sum()) for g in direct)>0
    return dict(gradient_expectation_identity_max_error=error,initial_greedy_recent=True,
                parameter_count=sum(q.numel() for m in (nets.actor,nets.critic) for q in m.parameters()))
