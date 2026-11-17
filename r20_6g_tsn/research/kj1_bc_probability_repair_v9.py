"""One registered common physical-policy repair; no data access on import.

Linear counted logits with L2-regularized uniform-tie cross-entropy replace the
overconfident nonlinear physical head. All31 public features and every logical
candidate remain. Gate/root/critic are frozen. This is a scientific policy
change, not an equivalent engineering optimization or a full RL result.
"""
import copy,math
from collections import Counter
import torch
from torch import nn
from r20_6g_tsn.research.kj1_td_joint_learner_v1 import content_digest,unpack31,Counted31Distribution

FORMAT='KJ1_LINEAR_L2_UNIFORM_TIE_PHYSICAL_BC_V9'


def fixed_digest(model):
    return content_digest((model.root_actor.state_dict(),model.gate_actor.state_dict(),model.critic.state_dict()))


def make_model(source):
    model=copy.deepcopy(source);model.requires_grad_(False)
    # A common bias cancels out of every within-menu softmax, so it is omitted.
    with torch.random.fork_rng():model.grant_actor=nn.Linear(31,1,bias=False)
    with torch.no_grad():model.grant_actor.weight.zero_()
    model.grant_actor.requires_grad_(True)
    return model


class Fitter:
    def __init__(self,source,samples,*,identity,config,guard):
        if not identity or len(samples)!=192 or any(s['source'].get('role')!='TRAIN' or
                s['source'].get('split','').startswith('heldout') for s in samples):
            raise ValueError('registered192 fit TRAIN labels required')
        if config['C']!=1.0:raise ValueError('unregistered regularization choice')
        self.identity=identity;self.config=copy.deepcopy(config);self.guard=guard
        self.source_digest=content_digest(source.state_dict());self.model=make_model(source)
        self.fixed_digest=fixed_digest(self.model);self.dataset_digest=content_digest(tuple(samples))
        self.denominator=len(samples);self.records=[]
        for sample in samples:
            head='root' if sample['mode']=='MAINTENANCE' else 'child'
            if sample[head+'_payload'] is None:continue
            features,counts,inverse=unpack31(sample[head+'_payload'])
            if bool(features[:,28:31].ne(0).any()):raise ValueError('common VQ mask required')
            target_counts=Counter(inverse[i] for i in sample[head+'_targets'])
            groups=list(target_counts);total=sum(target_counts.values())
            weights=torch.tensor([target_counts[g]/total for g in groups],dtype=torch.float64)
            self.records.append(dict(features=features,counts=counts,inverse=tuple(inverse),groups=groups,
                target_weights=weights,targets=sample[head+'_targets'],identity=sample['identity']))
        self.parameters=tuple(self.model.grant_actor.parameters())
        self.optimizer=torch.optim.LBFGS(self.parameters,**config['lbfgs'])
        self.calls=self.closures=self.internal_iterations=0;self.logs=[];self.inflight=False

    def terms(self):
        losses=[]
        for record in self.records:
            self.guard()
            logits=self.model.grant_actor(record['features']).squeeze(-1).double()
            logZ=torch.logsumexp(logits+record['counts'].double().log(),0)
            # Uniform over accepted LOGICAL actions, not over compressed groups.
            losses.append(logZ-(record['target_weights']*logits[record['groups']]).sum())
        ce=torch.stack(losses).sum()/self.denominator
        penalty=self.model.grant_actor.weight.double().square().sum()/(2*self.config['C']*self.denominator)
        return ce,penalty

    def loss(self):
        ce,penalty=self.terms();return ce+penalty

    def objective_check(self):
        """Exact uniform-start/analytic-gradient check; no optimizer step."""
        assert not bool(self.model.grant_actor.weight.ne(0).any())
        self.optimizer.zero_grad(set_to_none=True);loss=self.loss();loss.backward()
        expected=torch.zeros(31,dtype=torch.float64);expected_loss=0.
        for r in self.records:
            expected_loss+=math.log(int(r['counts'].sum()))
            expected+=(r['features'].double()*r['counts'].double()[:,None]).sum(0)/r['counts'].sum()
            expected-=(r['features'][r['groups']].double()*r['target_weights'][:,None]).sum(0)
        expected/=self.denominator;expected_loss/=self.denominator
        error=float((self.model.grant_actor.weight.grad.double().flatten()-expected).abs().max())
        assert abs(float(loss)-expected_loss)<1e-10 and error<1e-6
        assert bool(torch.isfinite(self.model.grant_actor.weight.grad).all())
        self.optimizer.zero_grad(set_to_none=True)
        return dict(passed=True,heads=len(self.records),uniform_initial_CE=expected_loss,
            analytic_gradient_max_error=error,logical_tie_weights_and_complete_multiplicity_verified=True,
            gradient_evaluations=1,optimizer_steps=0)

    @property
    def complete(self):return self.calls>=self.config['lbfgs_calls']

    def step(self):
        if self.complete:return None
        self.inflight=True
        def closure():
            self.guard()
            if self.closures>=self.config['max_lbfgs_closures']:raise TimeoutError('fixed solver work cap')
            self.closures+=1;self.optimizer.zero_grad(set_to_none=True)
            loss=self.loss()
            if not bool(torch.isfinite(loss)):raise FloatingPointError('nonfinite objective')
            loss.backward()
            if not bool(torch.isfinite(self.model.grant_actor.weight.grad).all()):raise FloatingPointError('nonfinite gradient')
            return loss
        self.optimizer.step(closure);self.calls+=1
        self.internal_iterations=self.optimizer.state[self.parameters[0]]['n_iter']
        with torch.no_grad():ce,penalty=self.terms()
        if not math.isfinite(float(ce+penalty)):raise FloatingPointError('poststep objective')
        if fixed_digest(self.model)!=self.fixed_digest:raise ValueError('fixed networks changed')
        self.logs.append(dict(call=self.calls,uniform_tie_CE=float(ce),L2_penalty=float(penalty),objective=float(ce+penalty),
            weight_norm=float(self.model.grant_actor.weight.norm()),closures=self.closures,internal_iterations=self.internal_iterations))
        self.inflight=False;return self.logs[-1]

    def snapshot(self):
        if self.inflight:raise ValueError('incomplete optimizer step')
        return copy.deepcopy(dict(format=FORMAT,identity=self.identity,config=self.config,source_digest=self.source_digest,
            fixed_digest=self.fixed_digest,dataset_digest=self.dataset_digest,model=self.model.state_dict(),
            optimizer=self.optimizer.state_dict(),calls=self.calls,closures=self.closures,
            internal_iterations=self.internal_iterations,logs=self.logs,inflight=False))

    def restore(self,state):
        for name,value in dict(format=FORMAT,identity=self.identity,config=self.config,source_digest=self.source_digest,
                fixed_digest=self.fixed_digest,dataset_digest=self.dataset_digest,inflight=False).items():
            if state.get(name)!=value:raise ValueError('checkpoint identity mismatch: '+name)
        self.model.load_state_dict(state['model']);self.optimizer.load_state_dict(copy.deepcopy(state['optimizer']))
        for key in ('calls','closures','internal_iterations','logs'):setattr(self,key,copy.deepcopy(state[key]))
        if fixed_digest(self.model)!=self.fixed_digest:raise ValueError('frozen networks differ')


def score(model,payload,targets,exact=None):
    features,counts,inverse=unpack31(payload)
    dist=Counted31Distribution(model.grant_view(),features,counts,need_value=False)
    best=dist.logits.max();choice=next(i for i,g in enumerate(inverse) if dist.logits[g]==best)
    tc=Counter(inverse[i] for i in targets)
    lp=torch.logsumexp(torch.stack([dist.individual_log_probs[g]+math.log(n) for g,n in tc.items()]),0) if tc else None
    return dict(logical_rows=len(inverse),target_count=len(targets),argmax=choice,hit=choice in targets,
      target_probability=math.exp(float(lp)) if tc else 0.,NLL=-float(lp) if tc else None,
      exact_teacher_probability=math.exp(float(dist.log_prob(exact,inverse))) if exact is not None else None)


def evaluate(model,splits,probes,guard):
    result={}
    with torch.no_grad():
        for name,samples in splits.items():
            rows=[];groups={}
            for sample in samples:
                guard();head='root' if sample['mode']=='MAINTENANCE' else 'child'
                if sample[head+'_payload'] is None:continue
                row=score(model,sample[head+'_payload'],sample[head+'_targets'],sample[head+'_index'])
                row.update(identity=sample['identity'],mode=sample['mode']);rows.append(row)
            for mode in ('FREE_FACTORIZED','MAINTENANCE','ALL'):
                subset=[r for r in rows if mode=='ALL' or r['mode']==mode]
                groups[mode]=dict(n=len(subset),hits=sum(r['hit'] for r in subset),
                    target_probability=sum(r['target_probability'] for r in subset)/len(subset) if subset else None,
                    NLL=sum(r['NLL'] for r in subset)/len(subset) if subset else None,
                    target_probability_below_one_millionth=sum(r['target_probability']<1e-6 for r in subset))
            result[name]=dict(groups=groups,rows=rows)
        actual=[]
        for probe in probes:
            guard()
            if probe['payload'] is None:row=dict(hit=bool(probe['root_hit']),target_probability=float(probe['root_hit']),selected_wait=True)
            else:row=score(model,probe['payload'],probe['targets']);row['selected_wait']=False
            row.update(identity=probe['identity'],tick=probe['tick'],mode=probe['mode'],root_hit=probe['root_hit']);actual.append(row)
        result['fixed_state_actual_authorization']=dict(n=len(actual),hits=sum(r['hit'] for r in actual),
            conditional_physical_target_probability=sum(r['target_probability'] for r in actual)/len(actual),rows=actual,
            scope='Previously saved actual root-selected child menus. No executed actions or full business evaluation.')
    return result
