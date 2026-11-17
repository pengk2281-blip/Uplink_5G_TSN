"""Independent action reduction, NumPy forward and autograd derivative review."""
from fractions import Fraction
from time import monotonic
import numpy as np
import torch
from ..mainline_full_coverage_trial_v1.common import RUN, read, write_at, deadline
from ..mainline_behavior_repair_trial_v1.common import BOUND


def evaluate(z,m):
    permitted=np.flatnonzero(m['mask']).tolist()
    g={j:Fraction(m['guidance'][j]) for j in permitted}
    best=max(g.values())
    good=[j for j in permitted if g[j]==best]
    bad=[j for j in permitted if g[j]!=best]
    def pick(domain):
        top=max(float(z[j]) for j in domain)
        tied=[j for j in domain if float(z[j])==top]
        return sorted(tied,key=lambda j:(m['deadlines'].get(m['actions'][j],10**30),m['actions'][j]))[0]
    a=pick(permitted);q=pick(good);b=pick(bad) if bad else None
    return best-g[a],q,b,good,bad, None if b is None else Fraction(float(z[q]))-Fraction(float(z[b]))


def numpy_forward(theta,x,present,mask):
    pool=np.sum(x*present[:,:,None],axis=1)/np.sum(present,axis=1)[:,None]
    inp=np.concatenate((x,np.broadcast_to(pool[:,None,:],x.shape)),axis=2)
    result=np.empty(mask.shape)
    for first in range(0,len(x),256):
        h=np.tanh(inp[first:first+256]@theta[:1728].reshape(32,54).T+theta[1728:1760])
        h=np.tanh(h@theta[1760:2272].reshape(16,32).T+theta[2272:2288])
        result[first:first+256]=h@theta[2288:2304]+theta[2304]
    result[~mask]=-np.inf
    return result


def grad_forward(theta,inp):
    a=torch.tanh(torch.nn.functional.linear(inp,theta[:1728].reshape(32,54),theta[1728:1760]))
    b=torch.tanh(torch.nn.functional.linear(a,theta[1760:2272].reshape(16,32),theta[2272:2288]))
    return torch.nn.functional.linear(b,theta[2288:2304][None,:],theta[2304:2305]).flatten()


def norm_safe(theta,new,delta):
    squares=[(Fraction(float(y))-Fraction(float(x)))**2 for x,y in zip(theta,new)]
    original=[Fraction(float(d))**2 for d in delta]
    return sum(original,Fraction())/400<=sum(squares,Fraction())<=sum(original,Fraction())


def numpy_loss(theta,teacher_logits,b,c):
    def logprob(z):
        shifted=z-np.max(z,axis=1)[:,None]
        return shifted-np.log(np.sum(np.exp(shifted),axis=1))[:,None]
    def ce(z,actions,weights):
        lp=logprob(z)
        return float(np.mean(-lp[np.arange(len(actions)),actions]*weights))
    d=b['ids'];sa=ce(teacher_logits[d],b['dt'][d],b['dw'][d])
    if c['variant']=='B5':
        s=b['second'];return .5*(sa+ce(teacher_logits[s],b['dt'][s],b['dw'][s]))
    i=b['idx'];z=numpy_forward(theta,b['x'][i],b['p'][i],b['mask'][i])
    own=ce(z,b['t'][i],b['w'][i])
    if c['variant']=='B6':return .5*(own+sa)
    lp=logprob(z);p=np.exp(lp);entropy=-np.sum(p*np.where(np.isfinite(lp),lp,0.),axis=1)
    ratio=np.exp(lp[np.arange(len(i)),b['action'][i]]-b['oldlogp'][i])
    adv=b['adv'][i];clipped=np.clip(ratio,1-c['clip'],1+c['clip'])
    return float(-np.mean(np.minimum(ratio*adv,clipped*adv))-c['entropy']*np.mean(entropy)+c['lam']*.5*(own+sa))


def main(cfg,meta):
    from .run import OUT
    start=monotonic();end=start+cfg['review_seconds'];analysis=read(OUT/'analysis.json')
    controls=read(OUT/'controls.json');assert controls['passed']
    reviewed=[];maxlogit=0.;maxderivative=0.;maxloss=0.;adrows=0;compared=0
    for r in analysis['cells']:
        deadline(end);cell=r['cell'];target=r['target'];i=target['global_index']
        with np.load(OUT/'arrays'/f'{cell}.npz',allow_pickle=False) as f:z={k:f[k] for k in f.files}
        with np.load(BOUND/'bundles'/f'{cell}.npz',allow_pickle=False) as f:
            bundle={k:f[k] for k in f.files}
            x,present,mask=(bundle[k] for k in ('dx','dp','dm'))
        old=z['logits_before'];t=z['theta_before']
        errors=[]
        for k,m in enumerate(meta):
            regret,q,b,good,bad,gap=evaluate(old[k],m)
            if regret>0:errors.append((gap,k,q,b,good,bad,regret))
        best=sorted(errors,key=lambda a:(-a[0],a[1]))[0]
        assert best[1:6]==(i,target['q'],target['b'],target['good'],target['bad'])
        assert str(best[0])==target['gap'] and str(best[6])==target['regret']
        pred=numpy_forward(t,x,present,mask)
        error=float(np.max(np.abs(pred[mask]-old[mask])))
        assert error<=cfg['source_logit_absolute_check'];maxlogit=max(maxlogit,error)
        vt=torch.from_numpy(t.copy()).requires_grad_(True);inp=torch.from_numpy(z['selected_inputs'])
        for j in target['bad']:
            logits=grad_forward(vt,inp)
            grad=torch.autograd.grad(logits[target['q']]-logits[j],vt)[0].detach().numpy()
            analytic=z['action_jacobian'][target['q']]-z['action_jacobian'][j]
            error=float(np.max(np.abs(grad-analytic)))
            assert error<=cfg['independent_derivative_absolute_check'];maxderivative=max(maxderivative,error);adrows+=1
        norm=float(np.sqrt(np.sum((z['action_jacobian'][target['q']]-z['action_jacobian'][target['b']])**2)))
        assert abs(norm-r['gradient_norm'])<=1e-14
        candidatepath=RUN/'proposals'/f'{cell}.npz'
        kinds=[]
        if candidatepath.exists():
            with np.load(candidatepath,allow_pickle=False) as f:candidate=f['logits_after']
            kinds.append(('parent_candidate',candidate))
        else:assert r['parent_candidate'] is None
        if r['probe']:
            candidate=z['logits_probe'];new=z['theta_probe']
            pred=numpy_forward(new,x,present,mask)
            error=float(np.max(np.abs(pred[mask]-candidate[mask])))
            assert error<=cfg['source_logit_absolute_check'];maxlogit=max(maxlogit,error)
            assert norm_safe(t,new,z['delta'])==r['probe']['original_norm_safe']
            direction=z['action_jacobian'][target['q']]-z['action_jacobian'][target['b']]
            expected=t+r['radius']*cfg['fixed_probe_normalized_length']*(direction/np.linalg.norm(direction))
            assert np.array_equal(new,expected)
            independently_old=numpy_loss(t,old,bundle,r['loss_config'])
            independently_new=numpy_loss(new,candidate,bundle,r['loss_config'])
            le=max(abs(independently_old-r['probe']['policy_loss_before']),abs(independently_new-r['probe']['policy_loss_after']))
            assert le<=cfg['source_logit_absolute_check'];maxloss=max(maxloss,le)
            kinds.append(('probe',candidate))
        else:assert norm==0
        for name,candidate in kinds:
            rr=r[name];counts={k:0 for k in rr['counts']}
            bg=[];ag=[];nearest=None
            for k,m in enumerate(meta):
                before=evaluate(old[k],m);after=evaluate(candidate[k],m)
                rb,ra=before[0],after[0]
                counts['regression']+=ra>rb;counts['remaining_errors']+=ra>0
                if rb>0:
                    counts['entry_errors']+=1;counts['corrected']+=ra==0
                    ga,gb=before[5],after[5];bg.append(float(ga));ag.append(float(gb))
                    counts['entry_gap_improved']+=gb>ga;counts['entry_gap_unchanged']+=gb==ga;counts['entry_gap_worsened']+=gb<ga
                    if ra>0 and (nearest is None or gb>Fraction(nearest['gap'])):
                        nearest=dict(global_index=k,gap=str(gb))
                compared+=1
            assert counts==rr['counts'] and nearest==rr['nearest_remaining_error']
            for field,vals in [('entry_gap_before',bg),('entry_gap_after',ag)]:
                ordered=sorted(vals);n=len(vals)
                med=ordered[n//2] if n%2 else (ordered[n//2-1]+ordered[n//2])/2
                assert rr[field]==dict(minimum=ordered[0],median=med,maximum=ordered[-1])
            exact=[Fraction(float(candidate[i,target['q']]))-Fraction(float(candidate[i,j])) for j in target['bad']]
            assert list(map(str,exact))==rr['target_margin']['exact_gaps']
            sat=min(exact)>=Fraction(r['margin']);assert sat==rr['target_margin']['satisfied']
            if sat:assert evaluate(candidate[i],meta[i])[0]==0
            if name=='probe':
                assert rr['policy_objective_safe']==(rr['policy_loss_after']<=rr['policy_loss_before'])
                necessary=rr['original_norm_safe'] and rr['policy_objective_safe'] and counts['regression']==0
                assert necessary==rr['necessary_checked_gates_passed']
        reviewed.append(dict(cell=cell,selected_target_independent=True,all2305_target_columns_checked=len(target['bad']),
                             source_and_probe_numpy_forward_checked=True,action_counts_checked=True))
    assert len(reviewed)==18 and analysis['counts']['solver_calls']==0
    assert all(r['probe']['full_certificate']!='SAFE_CORRECTION' for r in analysis['cells'] if r['probe'])
    write_at(OUT,'review.json',dict(passed=True,cells=reviewed,compared_stored_states=compared,
                                  autograd_target_rows=adrows,autograd_parameter_columns=2305,
                                  maximum_numpy_logit_error=maxlogit,maximum_target_derivative_error=maxderivative,
                                  maximum_numpy_original_policy_loss_error=maxloss,
                                  controls_passed=controls['count'],seconds=monotonic()-start,
                                  ideal_and_binary_risk_certificate='NOT_EXECUTED',joint_feasibility='UNKNOWN'))
