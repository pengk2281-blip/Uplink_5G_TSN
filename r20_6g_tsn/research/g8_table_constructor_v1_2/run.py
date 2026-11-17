from pathlib import Path
from time import monotonic
from fractions import Fraction as F
from unittest.mock import patch
import numpy as np
import torch
from ..mainline_warm_transfer_v1.common import ROOT,BASE,read,sha,verify,write_at,seal
from ..g8_table_constructor_v1.fixture import load,certificate_metadata
from ..g8_table_constructor_v1_1.constructor import Constructor,counts
from ..g8_table_source_admission_v1.interface import forward,policy_loss,value_loss
from ..g8_table_derivative_v1.math_core import named,jacobian as action_J
from ..g8_table_derivative_v1.review import jacobian as numpy_J
from ..mainline_behavior_repair_trial_v1 import worker
from ..mainline_behavior_repair_trial_v1.transaction import snapshot
from ..mainline_explicit_correction_target_audit_v1.spec import state

OUT=BASE/'artifacts/g8_table_constructor_v1_2'
PARENT=BASE/'artifacts/g8_table_constructor_v1_1'
PROTO=BASE/'docs/G8_TABLE_CONSTRUCTOR_V1_2_PROTOCOL.md'

def main():
    if OUT.exists():raise FileExistsError('one certificate signature repair')
    m=read(PARENT/'delivery_manifest.json');verify(m['bindings'],m['external']);assert 'tolist' in read(PARENT/'failure.json')['error'] and read(PARENT/'resource.json')['passed']
    entry=dict(bindings=dict(m['bindings']),external=m['external'],states=7053,new_network_positions=0,new_research_solves=0,new_training=False,automatic_retries=0)
    for p in (PARENT/'delivery_manifest.json',PROTO,*sorted(Path(__file__).parent.glob('*.py'))):entry['bindings'][p.relative_to(ROOT).as_posix()]=sha(p)
    write_at(OUT,'entry.json',entry);start=monotonic();torch.set_num_threads(1);ordinary=0
    try:
        l,b,meta,origin=load();cm=certificate_metadata(meta,b['guard']);before=snapshot(l).fingerprint();c=counts();c['autograd_calls']=2;con=Constructor(origin,list(range(7021,7053)),[],c,start+300,OUT/'step')
        seed=con.seed();v=con.values(seed)
        with np.load(PARENT/'stored_seed.npz',allow_pickle=False) as h:stored={k:h[k].copy() for k in h.files}
        assert np.array_equal(stored['theta'],v['theta'].numpy()) and np.array_equal(stored['logits'],v['logits']) and np.array_equal(stored['weights'],v['weights'])
        with torch.no_grad():z=forward(l.policy,torch.tensor(stored['theta']),b['guard'],64).numpy();w=torch.tensor(z).softmax(-1).numpy();pl=float(policy_loss(l,b,torch.tensor(stored['theta'])));vl=float(value_loss(l,b,torch.tensor(stored['value'])))
        assert np.array_equal(z,stored['logits']) and np.array_equal(w,stored['weights']) and pl==v['loss']
        selected=[]
        for family in ('v3','online','triple','primary','current_table_rollout'):
            selected.append(next(i for i,m in enumerate(meta) if m['family']==family and i in con.by_state))
        sd={k:x[selected] for k,x in b['guard'].items()};t=v['theta'].detach().requires_grad_(True);zz=torch.func.functional_call(l.policy,named(l.policy,t),(sd,));p=zz.softmax(-1)
        with torch.no_grad():J=action_J(l.policy,t.detach(),sd).numpy()
        reference=numpy_J(l.policy,{k:x.detach().numpy() for k,x in named(l.policy,t).items()},{k:x.numpy() for k,x in sd.items()});mask=sd['mask'].numpy();error=float(np.max(np.abs(J[mask]-reference[mask])));assert error<=2e-12
        checks=[]
        for local,i in enumerate(selected):
            m=meta[i];legal=[j for j,ok in enumerate(m['mask']) if ok];g=list(map(F,m['guidance']));best=max(g[j] for j in legal);r=np.zeros(9);h=np.zeros(9)
            for j in legal:r[j]=float(best-g[j]);h[j]=int(best-g[j]>F(1,20))
            for k in con.by_state[i]:
                if k<len(con.groups):kind,_,q,j=con.rows[int(v['selected'][k])]
                else:_,q,j,_=con.explicit[k-len(con.groups)];kind='gap'
                if kind=='gap':out=zz[local,q]-zz[local,j];pred=J[local,q]-J[local,j]
                else:out=-(p[local]*torch.tensor(r if kind=='expected' else h)).sum();pred=-np.sum(v['coefficients'][i][0 if kind=='expected' else 1,:,None]*J[local],axis=0);pred[-1]=0.
                actual=torch.autograd.grad(out,t,retain_graph=True)[0].detach().numpy();ordinary+=1;err=float(np.max(np.abs(actual-pred)));assert err<=2e-11
                checks.append(dict(state=i,row=k,kind=kind,max_error=err,columns=4529))
        fullJ=con.jacobian(seed);tt=v['theta'].detach().requires_grad_(True);loss=policy_loss(l,b,tt);actual=-con.radius*torch.autograd.grad(loss,tt)[0].detach().numpy();ordinary+=1;loss_error=float(np.max(np.abs(fullJ[-3,:4529]-actual)));assert loss_error<=2e-11
        assert np.array_equal(fullJ[-2,:4529],-2*seed) and np.array_equal(fullJ[-1,:4529],2*seed)
        pairs=[]
        for m in meta:
            legal=[j for j,ok in enumerate(m['mask']) if ok];g=list(map(F,m['guidance']));best=max(g[j] for j in legal);pairs.append([(q,j) for q in legal if g[q]==best for j in legal if g[j]<best])
        errors=[i for i,m in enumerate(meta) if F(state(con.old[i],m)['regret'])>0]
        with patch.object(worker,'OUT',OUT/'finite'):
            finite=worker.certificate('actual_Adam_seed',con.old,z,con.old_weights,w,cm,pairs,errors,con.theta.numpy(),stored['theta'],con.delta.numpy(),origin.packet['loss'],pl,origin.packet['value_loss'],vl,start+300)
        assert finite['status']=='UNSAFE' and not con.final_basic(seed);origin.verify();assert snapshot(l).fingerprint()==before
        analysis=dict(states=7053,source_and_packet_hashes_reproduced=True,stored_seed_full_forward_bitwise_reproduced=True,ordinary_checks=checks,extra_autograd_calls=ordinary,independent_J_error=error,loss_row_error=loss_error,counts=c,finite=finite,unsafe_seed_rejected=True,
            inherited_activity=[read(PARENT/'activity_origin.json'),read(PARENT/'activity_Adam_interior.json')],inherited_resource=read(PARENT/'resource.json'),inherited_synthetic=read(PARENT/'synthetic.json'),inherited_normal_negative=read(PARENT/'normal_negative.json'),
            new_network_positions=0,new_research_slsqp_calls=0,new_environment_rollouts=0,new_O_queries=0,new_adoptions=0,complete_finite_certificate_recalculated=True,new_large_workspace_test=False,G8_original=False,execution_seconds=monotonic()-start)
        write_at(OUT,'analysis.json',analysis);write_at(OUT,'decision.json',dict(passed=True,status='FULL_TABLE_CONSTRUCTOR_STORAGE_AND_NORMAL_CALLBACK_ADMISSION_PASSED',actual_research_solve_executed=False,G8_original=False))
        assert monotonic()-start<300;verify(entry['bindings'],entry['external']);print(dict(passed=True,states=7053,finite=finite['status'],seconds=analysis['execution_seconds']),flush=True)
    except BaseException as exc:write_at(OUT,'failure.json',dict(error=repr(exc),extra_autograd_calls=ordinary,seconds=monotonic()-start));raise
    finally:seal(OUT,entry)

if __name__=='__main__':main()
