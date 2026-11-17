"""Train-only pairwise physical ranking, then order-preserving scale fitting.

No teacher, target mask or mode lookup enters forward(). All31 causal features
and original counted action support are retained. Gate/root/critic stay fixed.
This changes the common BC policy, not the environment or a deployed RL claim.
"""
import copy,math
from collections import Counter
import numpy as np
import torch
from torch import nn
from scipy.optimize import minimize
from r20_6g_tsn.research.kj1_td_joint_learner_v1 import content_digest,unpack31
from r20_6g_tsn.research.kj1_bc_probability_repair_v9 import fixed_digest

FORMAT='KJ1_TRAIN_PAIRWISE_DIRECTION_POSITIVE_SCALE_V10'

class PhysicalScore(nn.Module):
    def __init__(self):
        super().__init__();self.weight=nn.Parameter(torch.zeros((1,31),dtype=torch.float64))
    def forward(self,features):
        # Preserve stored float32 features, accumulate small separating margins
        # in float64. This deliberate numeric change is tested at runtime.
        return features.to(torch.float64)@self.weight.T

def make_model(source):
    model=copy.deepcopy(source);model.requires_grad_(False);model.grant_actor=PhysicalScore();return model

def records_and_pairs(samples):
    if len(samples)!=192 or any(s['source'].get('role')!='TRAIN' or s['source'].get('split','').startswith('heldout') for s in samples):
        raise ValueError('only registered192 TRAIN fit labels')
    records=[];pairs=[]
    for s in samples:
        head='root' if s['mode']=='MAINTENANCE' else 'child'
        if s[head+'_payload'] is None:continue
        f,c,inv=unpack31(s[head+'_payload']);f=f.numpy().astype(np.float64);c=c.numpy()
        if np.any(f[:,28:31]!=0):raise ValueError('common neutral VQ fit required')
        tc=Counter(inv[i] for i in s[head+'_targets']);groups=sorted(tc)
        if any(int(c[g])!=tc[g] for g in tc):raise ValueError('target/nontarget alias')
        non=[g for g in range(len(f)) if g not in tc]
        for g in groups:
            for h in non:
                d=f[g]-f[h];scale=float(np.abs(d).max())
                if scale==0:raise ValueError('identical features with opposed label')
                d/=scale;d[d==0]=0;pairs.append(d)
        records.append(dict(features=f,counts=c,targets=groups,
            target_weights=np.array([tc[g]/sum(tc.values()) for g in groups]),identity=s['identity']))
    if len(records)!=128:raise ValueError('registered128 physical heads required')
    return records,np.asarray(pairs,dtype=np.float64)

def fit_direction(pairs,config,guard,callback=lambda row:None):
    """Convex maximum minimum normalized margin in an L2 unit ball.

    Only supplied fit inequalities enter this solve. All-data diagnostic
    witnesses are never read or imported. Exact duplicate inequalities may be
    removed inside optimization; no action is removed from inference menus.
    """
    X=np.unique(pairs,axis=0);dim=31;calls=Counter()
    def objective(v):
        guard();calls['objective']+=1;return -v[-1]
    def jac(v):
        guard();calls['gradient']+=1;return np.r_[np.zeros(dim),-1.]
    def linear(v):guard();return X@v[:dim]-v[-1]
    def linear_jac(v):guard();return np.c_[X,-np.ones(len(X))]
    def sphere(v):guard();return 1.-float(v[:dim]@v[:dim])
    def sphere_jac(v):guard();return np.r_[-2*v[:dim],0.]
    def cb(v):
        guard();calls['iterations']+=1;callback(dict(iteration=calls['iterations'],margin=float(v[-1]),norm=float(np.linalg.norm(v[:dim]))))
    result=minimize(objective,np.zeros(dim+1),jac=jac,method='SLSQP',bounds=[(None,None)]*dim+[(0,1)],
       constraints=[dict(type='ineq',fun=linear,jac=linear_jac),dict(type='ineq',fun=sphere,jac=sphere_jac)],
       callback=cb,options={'maxiter':config['direction_maxiter'],'ftol':config['direction_ftol'],'disp':False})
    raw=result.x[:dim];norm=float(np.linalg.norm(raw));minimum=float((pairs@raw).min())
    proof=dict(success=bool(result.success),status=int(result.status),message=str(result.message),
        iterations=int(result.nit),evaluations=dict(calls),original_pairs=len(pairs),unique_pairs=len(X),
        raw_norm=norm,solver_margin=float(result.x[-1]),verified_raw_minimum=minimum,
        solver_margin_residual=minimum-float(result.x[-1]),fit_only=True,diagnostic_witness_imported=False)
    if not (result.success and norm>0 and norm<=1+1e-7 and minimum>1e-7 and minimum-result.x[-1]>=-1e-8):
        raise ValueError('unverified separating fit direction: '+str(proof))
    direction=raw/norm;direction[direction==0]=0
    if np.any(direction[28:31]!=0):raise ValueError('unexpected neutral VQ coefficients')
    proof.update(normalized_minimum=float((pairs@direction).min()),direction=direction.tolist())
    return direction,proof

class ScaleFit:
    """Convex scalar fit with a reproducible full bracket state.

    Minimize (uniform-logical-tie CE sum + alpha^2/(2*C))/192.
    The positive scale cannot reverse ANY ordering of the learned direction.
    The upper bracket follows from objective(alpha)<=objective(0), not a sweep.
    """
    def __init__(self,source,samples,direction,proof,*,identity,config,guard):
        if not identity or config['C']!=1.0:raise ValueError('fixed identity/C required')
        self.identity=identity;self.config=copy.deepcopy(config);self.guard=guard
        self.source_digest=content_digest(source.state_dict());self.dataset_digest=content_digest(tuple(samples))
        self.model=make_model(source);self.fixed_digest=fixed_digest(self.model)
        self.direction=np.asarray(direction,dtype=np.float64).copy();self.proof=copy.deepcopy(proof)
        if self.direction.shape!=(31,) or not np.isfinite(self.direction).all() or abs(np.linalg.norm(self.direction)-1)>1e-12:
            raise ValueError('verified unit direction required')
        records,pairs=records_and_pairs(samples)
        if float((pairs@self.direction).min())<=1e-7:raise ValueError('direction does not preserve fit ranks')
        self.records=[dict(z=r['features']@self.direction,log_counts=np.log(r['counts'].astype(float)),
             target_mean=float(r['target_weights']@(r['features'][r['targets']]@self.direction))) for r in records]
        self.n=192;self.iteration=0;self.derivative_evaluations=0
        self.uniform_CE=sum(math.log(int(r['counts'].sum())) for r in records)/self.n
        self.lower=0.;self.upper=math.sqrt(2*self.config['C']*self.n*self.uniform_CE)
        lo=self.terms(0);hi=self.terms(self.upper)
        if not (lo[1]<0 and hi[1]>0):raise ValueError('no strictly positive calibrated scale bracket')
        self.initial_bracket=dict(lower=self.lower,upper=self.upper,derivative_lower=lo[1],derivative_upper=hi[1])
        self._set_model()
    def terms(self,alpha):
        self.guard();self.derivative_evaluations+=1;value=0.;gradient=0.
        for r in self.records:
            z=alpha*r['z']+r['log_counts'];largest=float(z.max());mass=np.exp(z-largest);normal=float(mass.sum());p=mass/normal
            value+=largest+math.log(normal)-alpha*r['target_mean']
            gradient+=float(p@r['z'])-r['target_mean']
        value=(value+alpha*alpha/(2*self.config['C']))/self.n
        gradient=(gradient+alpha/self.config['C'])/self.n
        if not math.isfinite(value+gradient):raise FloatingPointError('nonfinite scalar calibration')
        return value,gradient
    @property
    def alpha(self):return (self.lower+self.upper)/2
    @property
    def complete(self):return self.iteration>=self.config['scale_iterations']
    def _set_model(self):
        with torch.no_grad():self.model.grant_actor.weight.copy_(torch.from_numpy((self.alpha*self.direction)[None,:]))
    def step(self):
        if self.complete:raise ValueError('fixed scalar work already complete')
        self.guard();mid=self.alpha;value,derivative=self.terms(mid)
        if derivative<0:self.lower=mid
        else:self.upper=mid
        self.iteration+=1;self._set_model()
        return dict(iteration=self.iteration,alpha=self.alpha,width=self.upper-self.lower,objective_at_previous_midpoint=value)
    def snapshot(self):
        return copy.deepcopy(dict(format=FORMAT,identity=self.identity,config=self.config,source_digest=self.source_digest,
            dataset_digest=self.dataset_digest,fixed_digest=self.fixed_digest,direction=self.direction.tolist(),proof=self.proof,
            initial_bracket=self.initial_bracket,lower=self.lower,upper=self.upper,iteration=self.iteration,
            derivative_evaluations=self.derivative_evaluations,model=self.model.state_dict(),phase='RANK_COMPLETE_SCALE_BOUNDARY'))
    def restore(self,state):
        expected=dict(format=FORMAT,identity=self.identity,config=self.config,source_digest=self.source_digest,
            dataset_digest=self.dataset_digest,fixed_digest=self.fixed_digest,direction=self.direction.tolist(),proof=self.proof,
            initial_bracket=self.initial_bracket,phase='RANK_COMPLETE_SCALE_BOUNDARY')
        for k,v in expected.items():
            if state.get(k)!=v:raise ValueError('checkpoint mismatch: '+k)
        if not (0<=state['iteration']<=self.config['scale_iterations'] and 0<=state['lower']<=state['upper']<=self.initial_bracket['upper']):
            raise ValueError('invalid bracket state')
        for k in ('lower','upper','iteration','derivative_evaluations'):setattr(self,k,copy.deepcopy(state[k]))
        self.model.load_state_dict(state['model'])
        if fixed_digest(self.model)!=self.fixed_digest:raise ValueError('fixed heads changed')
        expected_weight=torch.from_numpy((self.alpha*self.direction)[None,:])
        if not torch.equal(self.model.grant_actor.weight.detach(),expected_weight):raise ValueError('bracket/model mismatch')
