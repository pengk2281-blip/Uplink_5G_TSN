"""Same complete constraints, same derivative blocks, bounded intermediate storage."""
import numpy as np
import torch
from ..mainline_behavior_repair_trial_v1.constructor import Constructor
from ..mainline_behavior_repair_trial_v1.math_core import legal_action_jacobian,policy_loss


class StreamedConstructor(Constructor):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.witness_rows=[[] for _ in self.active]
        for row,(k,q,j) in enumerate(self.witness):
            self.witness_rows[k].append((row,q,j))
        self.expected_rows={k:len(self.witness)+i for i,k in enumerate(self.expected)}
        self.high_rows={k:len(self.witness)+len(self.expected)+i for i,k in enumerate(self.high)}
        self.stream_observation={}

    def jacobian(self,u):
        self.guard();key=self.key(u)
        if key in self.jac_cache:return self.jac_cache[key]
        if self.counts['jacobian_evaluations']>=self.cfg['max_jacobian_evaluations']:
            raise TimeoutError('Jacobian evaluation cap')
        self.counts['jacobian_evaluations']+=1
        values=self.values(u);theta=values['theta'];n=len(theta)
        out=np.empty((self.m,n),dtype=np.float64)
        written=np.zeros(self.m,dtype=bool)
        # Exactly the original nine-position contiguous state slice, including zero padding.
        local=np.zeros((9,n),dtype=np.float64);filled=np.zeros(9,dtype=bool)
        p=values['p'].numpy();reg=self.reg.numpy();bad=self.bad.numpy()
        ee=values['e'].numpy();pp=values['high'].numpy()
        completed=0;pending=None;max_block=0;block_sizes=[];state_boundary_crossings=0

        def flush(k):
            nonlocal completed
            if not np.array_equal(filled,self.mask[k].numpy()):
                raise AssertionError('Incomplete or duplicated state derivative')
            for row,q,j in self.witness_rows[k]:
                out[row]=self.radius*(local[q]-local[j]);written[row]=True
            if k in self.expected_rows:
                row=self.expected_rows[k]
                out[row]=-self.radius*np.sum((p[k]*(reg[k]-ee[k]))[:,None]*local,axis=0)
                written[row]=True
            if k in self.high_rows:
                row=self.high_rows[k]
                out[row]=-self.radius*np.sum((p[k]*(bad[k]-pp[k]))[:,None]*local,axis=0)
                written[row]=True
            completed+=1

        block=self.cfg['analytic_derivative_block_legal_actions']
        with torch.no_grad():
            for begin in range(0,len(self.legal),block):
                self.guard();ids=self.legal[begin:begin+block]
                inp=self.inputs[ids[:,0],ids[:,1]]
                # Do not alter batch shape/order: preserves the frozen tensor call.
                jj=legal_action_jacobian(theta,inp).numpy()
                size=len(ids);max_block=max(max_block,size);block_sizes.append(size)
                ordered=ids.tolist()
                if pending is not None and ordered[0][0]==pending:state_boundary_crossings+=1
                for offset,(k,a) in enumerate(ordered):
                    if k!=pending:
                        if pending is not None:flush(pending)
                        if pending is not None and k<=pending:raise AssertionError('legal indices not state ordered')
                        local.fill(0);filled.fill(False);pending=k
                    if filled[a]:raise AssertionError('duplicate legal action derivative')
                    local[a]=jj[offset];filled[a]=True
                self.counts['analytic_jacobian_legal_actions']+=size
                # Release the NumPy view of the torch output before computing the next block.
                del jj,inp,ids,ordered
            if pending is not None:flush(pending)
        assert completed==len(self.active)
        self.guard();t=theta.detach().requires_grad_(True)
        loss=policy_loss(self.l,self.b,t,self.counts)
        gradient=torch.autograd.grad(loss,t)[0];self.counts['autograd_calls']+=1
        at=len(self.witness)+len(self.expected)+len(self.high)
        out[at]=-self.radius*gradient.detach().numpy()
        out[at+1]=-2*np.asarray(u);out[at+2]=2*np.asarray(u)
        written[at:]=True
        assert at+3==self.m and written.all() and np.isfinite(out).all()
        self.stream_observation=dict(completed_active_states=completed,block_sizes=block_sizes,
            state_boundary_crossings=state_boundary_crossings,
            derivative_row_storage_upper_bound_bytes=(max_block+9)*n*8,
            full_constraint_output_bytes=out.nbytes,
            counts_include_analytic_output_and_local_rows_only=True,
            activation_scratch_and_full_output_excluded_from_derivative_bound=True)
        self.jac_cache={key:out};return out
