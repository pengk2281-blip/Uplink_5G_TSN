"""One actual native solve inside the unchanged worker context, synthetic data only."""
from time import monotonic
import numpy as np
import torch
from .common import *
from . import bridge
from ..mainline_constraint_representation_adapter_v1.fixtures import make
from ..mainline_constraint_representation_adapter_v1.checks import hooks
from ..mainline_behavior_repair_trial_v1 import worker as old
from ..mainline_behavior_repair_trial_v1.transaction import snapshot,clone,new_audit
from ..mainline_behavior_repair_trial_v1.math_core import flat,forward,policy_loss

def main():
    cfg=read(PLAN);entry=read(PREP/'entry.json');verify(entry['bindings'],entry['external'])
    f=cfg['native_fixture'];cell='B5_seed42_cp0';out=PREP/'native_context';end=monotonic()+settings()['cell_seconds']
    torch.set_num_threads(1);saved_hooks=hooks();rng=torch.random.get_rng_state().clone()
    l,b,meta,theta,delta,baseline,loss=make(f['variant'],f['head'],read(ROOT/cfg['learning_config']),f['states'])
    with torch.no_grad():
        at=0
        for p in l.policy.parameters():p.copy_(theta[at:at+p.numel()].reshape(p.shape));at+=p.numel()
    before=snapshot(l).fingerprint();shadow=clone(l);cnt=old.initial_counts()
    with bridge.worker_context(out,cell,entry,synthetic_only=True) as holder:
        old.phase(cell,'preparation',cnt)
        obj=old.Constructor(shadow,b,meta,theta,delta,baseline,loss,settings(),cnt,end)
        old.write('setup/'+cell+'.json',obj.describe());cnt['solver_calls']=1;old.phase(cell,'solver',cnt)
        result=obj.solve();old.phase(cell,'certificate',cnt);finite=None
        oldw=torch.tensor(baseline).softmax(-1).numpy();after=baseline.copy();stored=theta.clone();neww=oldw.copy()
        if result.success:
            cnt['final_parameter_proposals']+=1;candidate=theta+obj.radius*torch.tensor(result.x,dtype=torch.float64)
            with torch.no_grad():
                at=0
                for p in shadow.policy.parameters():p.copy_(candidate[at:at+p.numel()].reshape(p.shape));at+=p.numel()
                stored=flat(shadow.policy);after=forward(shadow.policy,stored,b['dx'],b['dp'],b['dm'],cnt).numpy()
                neww=torch.tensor(after).softmax(-1).numpy();after_loss=float(policy_loss(shadow,b,stored,cnt))
            finite=old.certificate(cell,baseline,after,oldw,neww,meta,[[] for _ in meta],obj.entry_errors,
                theta,stored,delta,loss,after_loss,None,None,end)
        audit=new_audit()
        assert old.publish(l,snapshot(shadow),certified=False,parent_hash=before,planned_rng_after=l.rng.get_state(),audit=audit) is False
        blocked=[]
        for name,fn in [('publish',lambda:old.publish(None,None,certified=True)),('update',lambda:l.update(None)),
            ('step',lambda:l.opt.step()),('save',lambda:torch.save(None,out/'forbidden.pt'))]:
            try:fn()
            except AssertionError:blocked.append(name)
            else:raise AssertionError('forbidden live action permitted')
        assert snapshot(l).fingerprint()==before
        record=dict(cell=cell,status=finite['status'] if finite else 'SOLVER_NO_CERTIFIED_CANDIDATE',
            solver=dict(success=bool(result.success),status=int(result.status),message=str(result.message),iterations=int(result.nit),
                function_evaluations=int(result.nfev),jacobian_evaluations=int(result.njev),objective=float(result.fun)),
            counts=cnt,finite=finite,original_live_hash_before=before,original_live_hash_after=snapshot(l).fingerprint(),
            synthetic_only=True,blocked_live_actions=blocked,no_controlled_proxy_values=True,
            certificate_scope='four synthetic states only',native_calls=obj.native.calls-obj.native_calls_before)
        old.save('fixture.npz',dict(raw_x=result.x,theta=theta.numpy(),delta=delta.numpy(),old=baseline,after=after,
            oldw=oldw,neww=neww,stored=stored.numpy()))
        old.write('cells/'+cell+'.json',record);old.phase(cell,'complete',cnt)
    assert hooks()==saved_hooks and torch.equal(rng,torch.random.get_rng_state())
    verify(entry['bindings'],entry['external']);deadline(end)
    write_at(PREP,'native_synthetic.json',dict(passed=True,cell=cell,solver_calls=1,compiled_calls=record['native_calls'],
        live_snapshot_preserved=True,hooks_restored=True,RNG_preserved=True,states=f['states'],parameters=len(theta),
        research_solver_calls=0,research_checkpoint_reads=0,research_updates=0,result_status=record['status']))

if __name__=='__main__':main()
