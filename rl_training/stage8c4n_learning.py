"""Small shared candidate policy, teacher-regularized PPO and reward-free controls.

Only numerical public features enter these modules. No O or executor handle.
"""
from pathlib import Path
import hashlib
import torch
from torch import nn
from .stage8c4_runtime import gae

def phash(module):
    h=hashlib.sha256()
    for k,v in module.state_dict().items(): h.update(k.encode()); h.update(v.detach().numpy().tobytes())
    return h.hexdigest()

def pack(rows):
    n=len(rows); x=torch.zeros((n,9,27),dtype=torch.float64)
    present=torch.zeros((n,9),dtype=torch.bool); mask=present.clone()
    for j,r in enumerate(rows):
        k=len(r['features']); x[j,:k]=torch.tensor(r['features'],dtype=torch.float64)
        present[j,:k]=True; mask[j,:k]=torch.tensor(r['mask'])
    return x,present,mask

class Policy(nn.Module):
    def __init__(self,seed):
        super().__init__()
        with torch.random.fork_rng():
            torch.manual_seed(seed)
            self.net=nn.Sequential(nn.Linear(54,32),nn.Tanh(),nn.Linear(32,16),nn.Tanh(),nn.Linear(16,1)).double()
            nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self,x,present,mask):
        pool=(x*present.unsqueeze(-1)).sum(1)/present.sum(1).unsqueeze(-1)
        z=torch.cat((x,pool.unsqueeze(1).expand(-1,x.shape[1],-1)),dim=-1)
        return self.net(z).squeeze(-1).masked_fill(~mask,-torch.inf)

class Value(nn.Module):
    def __init__(self,seed):
        super().__init__()
        with torch.random.fork_rng():
            torch.manual_seed(seed+1000)
            self.net=nn.Sequential(nn.Linear(27,32),nn.Tanh(),nn.Linear(32,16),nn.Tanh(),nn.Linear(16,1)).double()
            nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self,x,present):
        return self.net((x*present.unsqueeze(-1)).sum(1)/present.sum(1).unsqueeze(-1)).squeeze(-1)

def labels(sim,records):
    steps=sim.transitions.transitions
    assert len(steps)==len(records) and steps[-1]['terminal']
    flowids=sorted(sim.observer.contracts); fi={f:j for j,f in enumerate(flowids)}
    time=torch.tensor([sim.observer.contracts[f].has_time for f in flowids])
    r=torch.tensor([s['on_time_reward'] for s in steps],dtype=torch.float64)
    z=torch.zeros((len(steps),len(flowids)),dtype=torch.float64); y=z.clone(); seen=set()
    for j,(s,row) in enumerate(zip(steps,records)):
        assert s['action_tick']==row['ctx'].tick
        for c in s['vector_costs']:
            assert s['action_tick']<=c['release_tick']<=s['end_tick']
            key=c['flow_id'],c['release_tick']; assert key not in seen; seen.add(key)
            i=fi[c['flow_id']]; z[j,i]+=float(c['average_channel'])
            if c['time_channel_mask']: y[j,i]+=float(c['time_normalized'])
            else: assert c['time_normalized'] is None
    assert len(seen)+len(sim.transitions.prelude)==len(sim.observer.cost_ledger)
    assert int(r.sum())==sum(p.on_time for p in sim.packets.values())
    assert not y[:,~time].any()
    return r,z,y,time

def ce(logits,targets,weights):
    return (nn.functional.cross_entropy(logits,targets,reduction='none')*weights).mean()

class Learner:
    def __init__(self,variant,seed,config):
        self.variant=variant; self.seed=seed; self.config=config
        self.policy=Policy(seed); self.value=Value(seed)
        self.opt=torch.optim.Adam(self.policy.parameters(),lr=config['learning_rate'],eps=config['adam_eps'])
        self.vopt=torch.optim.Adam(self.value.parameters(),lr=config['learning_rate'],eps=config['adam_eps'])
        self.rng=torch.Generator().manual_seed(seed+840400)
        self.action_rng=torch.Generator().manual_seed(seed+840401)
        self.optimizer_steps=0; self.teacher_exposures=0

    def update(self,records,sim,demos,episode):
        c=self.config; n=len(records); variant=self.variant
        x,p,m=pack(records)
        isrl=variant not in ('B5','B6')
        guide=variant in ('B3','B4','B6')
        full=variant in ('B4','B5','B6')
        if full:
            dx,dp,dm=pack(demos); dt=torch.tensor([r['target'] for r in demos]); dw=torch.tensor([r['weight'] for r in demos],dtype=torch.float64)
        lam=c['guide_schedule']['start']+(c['guide_schedule']['end']-c['guide_schedule']['start'])*episode/(c['episodes']-1)
        if guide:
            t=torch.tensor([r['target'] for r in records]); w=torch.tensor([r['weight'] for r in records],dtype=torch.float64)
        if isrl:
            r,z,y,time=labels(sim,records)
            signal=r-c['reward_average_cost_weight']*z.mean(1)
            if time.any(): signal-=c['reward_time_cost_weight']*y[:,time].mean(1)
            with torch.no_grad(): oldv=self.value(x,p)
            adv,targetv=gae(signal,oldv,c['gamma'],c['gae_lambda'])
            adv=(adv-adv.mean())/max(float(adv.std(unbiased=False)),1e-8)
            oldlogp=torch.tensor([r['logp'] for r in records],dtype=torch.float64)
            action=torch.tensor([r['action_index'] for r in records])
        before=phash(self.policy); logs=[];maxgn=0.
        for _ in range(c['epochs']):
            order=torch.randperm(n,generator=self.rng)
            for start in range(0,n,c['minibatch']):
                idx=order[start:start+c['minibatch']];k=len(idx)
                if full:demoids=torch.randint(len(demos),(k,),generator=self.rng)
                if variant=='B5':
                    second=torch.randint(len(demos),(k,),generator=self.rng)
                    loss=.5*(ce(self.policy(dx[demoids],dp[demoids],dm[demoids]),dt[demoids],dw[demoids])+
                             ce(self.policy(dx[second],dp[second],dm[second]),dt[second],dw[second]))
                    pol=torch.tensor(0.);guideloss=loss; vloss=torch.tensor(0.)
                    self.teacher_exposures+=2*k
                else:
                    logits=self.policy(x[idx],p[idx],m[idx])
                    dist=torch.distributions.Categorical(logits=logits)
                    pol=logits[torch.isfinite(logits)].sum()*0
                    vloss=pol
                    if isrl:
                        ratio=(dist.log_prob(action[idx])-oldlogp[idx]).exp()
                        clipped=ratio.clamp(1-c['clip'],1+c['clip'])
                        pol=-torch.minimum(ratio*adv[idx],clipped*adv[idx]).mean()-c['entropy']*dist.entropy().mean()
                        vloss=c['value_coef']*(self.value(x[idx],p[idx])-targetv[idx]).square().mean()
                    guideloss=pol*0
                    if guide:
                        guideloss=ce(logits,t[idx],w[idx]); self.teacher_exposures+=k
                        if full:
                            guideloss=.5*(guideloss+ce(self.policy(dx[demoids],dp[demoids],dm[demoids]),dt[demoids],dw[demoids]))
                            self.teacher_exposures+=k
                    loss=pol+(lam*guideloss if isrl else guideloss)
                if not torch.isfinite(loss):raise FloatingPointError('nonfinite policy loss')
                self.opt.zero_grad(); loss.backward()
                assert all(q.grad is None or torch.isfinite(q.grad).all() for q in self.policy.parameters())
                gn=float(torch.nn.utils.clip_grad_norm_(self.policy.parameters(),c['max_grad_norm'])); maxgn=max(maxgn,gn)
                self.opt.step(); self.optimizer_steps+=1
                if isrl:
                    self.vopt.zero_grad(); vloss.backward()
                    assert all(q.grad is None or torch.isfinite(q.grad).all() for q in self.value.parameters())
                    torch.nn.utils.clip_grad_norm_(self.value.parameters(),c['max_grad_norm']); self.vopt.step()
                logs.append([float(pol.detach()),float(guideloss.detach()),float(vloss.detach())])
        after=phash(self.policy)
        assert before!=after, 'no actual policy update'
        return dict(lambda_guide=lam,policy_hash_before=before,policy_hash_after=after,
                    losses_mean=torch.tensor(logs).mean(0).tolist(),max_unclipped_gradient_norm=maxgn,
                    optimizer_steps=self.optimizer_steps,teacher_exposures=self.teacher_exposures,
                    reward_used=isrl,teacher_loss_used=guide or variant=='B5')

    def save(self,path):
        path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():raise FileExistsError(path)
        torch.save(dict(schema='STAGE8C4N-development-only',variant=self.variant,seed=self.seed,
            config=self.config,policy=self.policy.state_dict(),value=self.value.state_dict(),
            optimizer=self.opt.state_dict(),value_optimizer=self.vopt.state_dict(),
            rng=self.rng.get_state(),action_rng=self.action_rng.get_state(),
            optimizer_steps=self.optimizer_steps,teacher_exposures=self.teacher_exposures,
            policy_hash=phash(self.policy)),path)
        return hashlib.sha256(path.read_bytes()).hexdigest()

    @classmethod
    def load(cls,path):
        d=torch.load(path,map_location='cpu',weights_only=False)
        assert d['schema']=='STAGE8C4N-development-only'
        z=cls(d['variant'],d['seed'],d['config']);z.policy.load_state_dict(d['policy']);z.value.load_state_dict(d['value'])
        z.opt.load_state_dict(d['optimizer']);z.vopt.load_state_dict(d['value_optimizer'])
        z.rng.set_state(d['rng']);z.action_rng.set_state(d['action_rng'])
        z.optimizer_steps=d['optimizer_steps'];z.teacher_exposures=d['teacher_exposures']
        assert phash(z.policy)==d['policy_hash']
        return z
