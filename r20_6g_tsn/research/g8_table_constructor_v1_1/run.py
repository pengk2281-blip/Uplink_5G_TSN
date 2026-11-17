from pathlib import Path
from time import monotonic
from fractions import Fraction as F
from unittest.mock import patch
import gc,hashlib
import numpy as np
import torch
from .constructor import Constructor,counts
from ..g8_table_constructor_v1.fixture import load,certificate_metadata
from ..g8_table_constructor_v1.synthetic import run as small_controls,negative
from ..g8_table_constructor_v1 import normals
from ..mainline_warm_transfer_v1.common import ROOT,BASE,read,sha,verify,write_at,save_at,seal
from ..g8_table_source_admission_v1.interface import forward,policy_loss,value_loss
from ..g8_table_derivative_v1.math_core import named,jacobian as action_J
from ..g8_table_derivative_v1.review import jacobian as numpy_J
from ..g8_relation_table_v1_1.model import COUNTS
from ..mainline_behavior_repair_trial_v1.transaction import snapshot,digest
from ..mainline_behavior_repair_trial_v1 import worker
from ..mainline_explicit_correction_target_audit_v1.spec import state
from ..g8_table_min_constraint_v1_1.winmemory import info
from ..mainline_behavior_repair_trial_v1.constructor import workspace_bytes

OUT=BASE/'artifacts/g8_table_constructor_v1_1'
PARENT=BASE/'artifacts/g8_table_constructor_v1'
PROTO=BASE/'docs/G8_TABLE_CONSTRUCTOR_V1_1_PROTOCOL.md'

def main():
    if OUT.exists():raise FileExistsError('one full constructor admission')
    parent=read(PARENT/'delivery_manifest.json');verify(parent['bindings'],parent['external']);assert (PARENT/'delivery_manifest.json').is_file()
    entry=dict(bindings=dict(parent['bindings']),external=parent['external'],states=7053,new_diagnostic_joint_positions=1,new_research_slsqp_calls=0,new_training=False,automatic_retries=0)
    for p in (PARENT/'delivery_manifest.json',PROTO,*sorted(Path(__file__).parent.glob('*.py'))):entry['bindings'][p.relative_to(ROOT).as_posix()]=sha(p)
    write_at(OUT,'entry.json',entry);start=monotonic();torch.set_num_threads(1);ordinary=0
    try:
        synth=small_controls();write_at(OUT,'synthetic.json',synth);rejects=negative();write_at(OUT,'normal_negative.json',rejects)
        l,b,meta,origin=load();certmeta=certificate_metadata(meta,b['guard']);before=snapshot(l).fingerprint();c=counts();c['autograd_calls']=2
        own=list(range(7021,7053));con=Constructor(origin,own,[],c,start+600,OUT/'step');assert con.target is not None
        seed=con.seed();seedv=con.values(seed);radius=con.radius
        write_at(OUT,'plan.json',dict(parameters=4529,auxiliary_parameters=1,native_columns=4531,states=len(meta),original_structural_rows=len(con.rows),groups=len(con.groups),total_represented_rows=con.m,target=con.target,norm_proof=con.norm_proof,memory=con.memory,source_token=origin.token,callback_source_before_after_hash=True,isolated_serial_worker_required=True,source_hash_reproduced=True,proposal_hash_reproduced=True,old_process_global_rng_reproduction_claimed=False))
        activity=[];hashes={}
        for label,u in [('origin',np.zeros(4529)),('Adam_interior',seed)]:
            J=con.jacobian(u);v=con.values(u);active=np.any(J[:len(con.groups),:4529]!=0,axis=0);activity.append(dict(point=label,nonzero_parameter_columns=int(active.sum()),all_columns=4529,minimum_raw=float(v['raw'].min()),minimum_signed=float(v['signed'].min()),minimum_guarded=float(v['guarded'].min())))
            h=hashlib.sha256()
            for first in range(0,len(J),32):h.update(J[first:first+32].tobytes())
            hashes[label]=h.hexdigest()
            if label=='origin':assert not active[:-17].any()
            else:assert int(active.sum())>16
            write_at(OUT,'activity_'+label+'.json',activity[-1]);print(activity[-1],flush=True)
            del J;gc.collect()
        v=con.values(seed);selected=[]
        for family in ('v3','online','triple','primary','current_table_rollout'):
            candidates=[i for i,m in enumerate(meta) if m['family']==family and i in con.by_state];assert candidates;selected.append(candidates[0])
        sd={k:x[selected] for k,x in b['guard'].items()};t=v['theta'].detach().requires_grad_(True);z=torch.func.functional_call(l.policy,named(l.policy,t),(sd,));p=z.softmax(-1)
        with torch.no_grad():AJ=action_J(l.policy,t.detach(),sd).numpy()
        arrays={k:x.detach().numpy() for k,x in named(l.policy,t).items()};independent=numpy_J(l.policy,arrays,{k:x.numpy() for k,x in sd.items()});mask=sd['mask'].numpy()
        np_error=float(np.max(np.abs(AJ[mask]-independent[mask])));assert np_error<=2e-12
        checks=[]
        for local,i in enumerate(selected):
            m=meta[i];legal=[j for j,ok in enumerate(m['mask']) if ok];g=list(map(F,m['guidance']));best=max(g[j] for j in legal);reg=np.zeros(9);high=np.zeros(9)
            for j in legal:reg[j]=float(best-g[j]);high[j]=int(best-g[j]>F(1,20))
            for k in con.by_state[i]:
                if k<len(con.groups):kind,_,q,j=con.rows[int(v['selected'][k])]
                else:_,q,j,_=con.explicit[k-len(con.groups)];kind='gap'
                if kind=='gap':out=z[local,q]-z[local,j];pred=AJ[local,q]-AJ[local,j]
                else:out=-(p[local]*torch.tensor(reg if kind=='expected' else high)).sum();pred=-np.sum(v['coefficients'][i][0 if kind=='expected' else 1,:,None]*AJ[local],axis=0);pred[-1]=0.
                actual=torch.autograd.grad(out,t,retain_graph=True)[0].detach().numpy();ordinary+=1;error=float(np.max(np.abs(actual-pred)));assert error<=2e-11
                checks.append(dict(state=i,row=k,kind=kind,max_error=error,columns=4529))
        # Full loss row and exact analytic proxy norm rows at the actual nonzero seed.
        J=con.jacobian(seed);tt=v['theta'].detach().requires_grad_(True);loss=policy_loss(l,b,tt);actual=-radius*torch.autograd.grad(loss,tt)[0].detach().numpy();ordinary+=1
        loss_error=float(np.max(np.abs(J[-3,:4529]-actual)));assert loss_error<=2e-11
        assert np.array_equal(J[-2,:4529],-2*seed) and np.array_equal(J[-1,:4529],2*seed)
        del J,AJ,independent,actual,z,p,tt,t;gc.collect()
        sigma=con.scaling(seed);_,fun,jac=con.callbacks('restoration',sigma);guarded=con.values(seed)['guarded'];slack=max(0.,float(np.max(-guarded[:-2]/sigma[:-2])));zz=np.r_[seed,slack]
        cons=dict(eq=(),ineq=(dict(jac=jac,args=()),));a_old=normals.assemble(zz,cons,con.m,4530,con.m,0,con.m)
        # Reference layout check avoids any extra model calls by reusing this fixed full prefix.
        reference_cons=dict(eq=(),ineq=(dict(jac=lambda x:a_old[:,:4530],args=()),));reference=normals.ORIGINAL(zz,reference_cons,con.m,4530,con.m,0,con.m)
        assert np.array_equal(a_old,reference) and a_old.dtype==reference.dtype and not np.signbit(a_old[:,-1]).any();del reference;gc.collect()
        assert con.native.double_array(a_old,a_old.shape,order='F') is a_old
        memory=workspace_bytes(4530,con.m);w=np.empty(memory['workspace']//8,dtype=np.float64);w.fill(0.)
        a_new=normals.assemble(zz,cons,con.m,4530,con.m,0,con.m);assert np.array_equal(a_old,a_new) and con.native.double_array(a_new,a_new.shape,order='F') is a_new
        measured=info();resource=dict(passed=measured['PeakWorkingSetSize']<=3221225472 and measured['PeakPagefileUsage']<=3221225472,memory=measured,actual_working_workspace=w.nbytes,simultaneous_old_new_normal_bytes=a_old.nbytes+a_new.nbytes,real_full_source_values_J_and_normal_callback=True,native_normal_input_copy=False,native_solve_peak_verified=False)
        write_at(OUT,'resource.json',resource);assert resource['passed'];del w,a_old,a_new;gc.collect()
        controls=[]
        def reject(label,change,undo):
            change()
            try:con.bound()
            except ValueError:controls.append(label)
            else:raise AssertionError('changed constructor accepted: '+label)
            finally:undo()
            con.bound()
        groups=con.groups;reject('changed_min_groups',lambda:setattr(con,'groups',groups[:-1]),lambda:setattr(con,'groups',groups))
        norm=con.norm_proof['parameters'];reject('changed_norm_proof',lambda:con.norm_proof.__setitem__('parameters',norm-1),lambda:con.norm_proof.__setitem__('parameters',norm))
        q=con.target['q'];reject('changed_current_target',lambda:con.target.__setitem__('q',q+1),lambda:con.target.__setitem__('q',q))
        v=con.values(seed);after=v['theta'].numpy().copy();value=(origin.packet['value']+origin.packet['value_delta']).numpy().copy()
        save_at(OUT,'stored_seed.npz',dict(theta=after,value=value,logits=v['logits'],weights=v['weights']))
        with np.load(OUT/'stored_seed.npz',allow_pickle=False) as h:
            with torch.no_grad():storedz=forward(l.policy,torch.tensor(h['theta']),b['guard'],64).numpy();storedw=torch.tensor(storedz).softmax(-1).numpy();pl=float(policy_loss(l,b,torch.tensor(h['theta'])));vl=float(value_loss(l,b,torch.tensor(h['value'])))
            assert np.array_equal(storedz,h['logits']) and np.array_equal(storedw,h['weights'])
        pairs=[]
        for m in meta:
            legal=[j for j,ok in enumerate(m['mask']) if ok];g=list(map(F,m['guidance']));best=max(g[j] for j in legal);pairs.append([(q,j) for q in legal if g[q]==best for j in legal if g[j]<best])
        errors=[i for i,m in enumerate(meta) if F(state(con.old[i],m)['regret'])>0]
        with patch.object(worker,'OUT',OUT/'finite'):
            finite=worker.certificate('actual_Adam_seed',con.old,storedz,con.old_weights,storedw,certmeta,pairs,errors,con.theta.numpy().tolist(),after.tolist(),con.delta.numpy().tolist(),origin.packet['loss'],pl,origin.packet['value_loss'],vl,start+600)
        assert finite['status']=='UNSAFE' and not con.final_basic(seed)
        origin.verify();assert snapshot(l).fingerprint()==before
        analysis=dict(states=7053,parameters=4529,value_parameters=3665,seed_activity=activity,full_J_hashes=hashes,independent_action_J_max_error=np_error,ordinary_checks=checks,ordinary_extra_autograd_calls=ordinary,loss_row_error=loss_error,
            synthetic=synth,normal_negative_controls=rejects,constructor_controls=controls,source_packet_and_batch_reproduced=True,certificate_metadata_full_DTO_checks=7053,resource=resource,stored_seed_all_state_forward_bitwise_equal=True,seed_finite=finite,unsafe_seed_rejected=True,
            counters=c,normal_counters=dict(normals.COUNTS),forward_counters=COUNTS,new_diagnostic_joint_positions=1,new_research_slsqp_calls=0,new_environment_rollouts=0,new_O_queries=0,new_adoptions=0,parameters_and_Adam_unchanged=True,G8_original=False,execution_seconds=monotonic()-start)
        write_at(OUT,'analysis.json',analysis);write_at(OUT,'decision.json',dict(passed=True,status='FULL_TABLE_CONSTRUCTOR_STORAGE_AND_NORMAL_CALLBACK_ADMISSION_PASSED',actual_research_solve_executed=False,G8_original=False))
        assert monotonic()-start<600 and sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())<128*1024**2
        verify(entry['bindings'],entry['external']);print(dict(states=7053,represented_rows=con.m,resource=resource,seed_activity=activity,finite_status=finite['status'],seconds=analysis['execution_seconds']),flush=True)
    except BaseException as exc:write_at(OUT,'failure.json',dict(error=repr(exc),extra_autograd_calls=ordinary,seconds=monotonic()-start));raise
    finally:seal(OUT,entry)

if __name__=='__main__':main()
