from pathlib import Path
from time import monotonic
from fractions import Fraction as F
import hashlib
import numpy as np
import torch
from .math_core import named,jacobian
from .review import jacobian as independent
from ..g8_relation_table_v1_1.model import Policy,Value,pack,COUNTS
from ..g8_relation_table_v1_2.run import sources,restore
from ..g8_relation_table_v1.encoder import encode
from ..mainline_warm_transfer_v1.common import ROOT,BASE,read,sha,verify,write_at,save_at,seal
from ..stage8c4n.structure import safety
from ...structured_rl.observer import CausalObserver
from ...structured_rl.contracts import make_contract
from ...baselines.base_scheduler import Context
from ...model.config import load_model_config

OUT=BASE/'artifacts/g8_table_derivative_v1'
PARENT=BASE/'artifacts/g8_relation_table_cross_v1_2'
PARAMS=BASE/'artifacts/g8_relation_table_counterexample_v1/untrained_parameters_and_logits.npz'
PROTO=BASE/'docs/G8_TABLE_DERIVATIVE_V1_PROTOCOL.md'

def flatten(module,arrays):return torch.tensor(np.concatenate([arrays[k].ravel() for k,_ in module.named_parameters()]),dtype=torch.float64)

def main():
    if OUT.exists():raise FileExistsError('single registered derivative execution')
    m=read(PARENT/'delivery_manifest.json');verify(m['bindings'],m['external']);assert read(PARENT/'decision.json')['passed']
    entry=dict(bindings=dict(m['bindings']),external=m['external'],states=7020,new_joint_positions=1,new_solver_calls=0,new_training=False,automatic_retries=0)
    for p in (PARENT/'delivery_manifest.json',PROTO,*sorted(Path(__file__).parent.glob('*.py'))):entry['bindings'][p.relative_to(ROOT).as_posix()]=sha(p)
    write_at(OUT,'entry.json',entry);start=monotonic();torch.set_num_threads(1);ordinary=0;completed=0;answers=[]
    try:
        with np.load(PARENT/'public_table_7020.npz',allow_pickle=False) as h:data={k:torch.tensor(h[k]) for k in h.files}
        with np.load(PARAMS,allow_pickle=False) as h:old={k:h[k].copy() for k in h.files}
        policy=Policy();value=Value();params={}
        for position in ('initial','witness'):
            params[position]={kind:{k:old[position+'_'+kind+'_'+k] for k in module.state_dict()} for kind,module in [('policy',policy),('value',value)]}
        rng=np.random.default_rng(671);params['diagnostic']={}
        for kind,module in [('policy',policy),('value',value)]:
            p={k:v.copy() for k,v in params['initial'][kind].items()}
            p['head.4.weight']=rng.normal(0,.03,p['head.4.weight'].shape);p['head.4.bias']=np.full_like(p['head.4.bias'],.001);params['diagnostic'][kind]=p
        save_at(OUT,'diagnostic_parameters.npz',{kind+'_'+k:v for kind,p in params['diagnostic'].items() for k,v in p.items()})
        rows=sources();selection=[]
        for family in ('v3','online','triple'):
            ids=[i for i,r in enumerate(rows) if r['family']==family and sum(r['mask'])>1][:2];assert len(ids)==2;selection.extend(ids)
        small={k:v[selection] for k,v in data.items()};model=load_model_config(require_verified_gates=False)
        op=next(model.opportunities(model.calendar_period_ticks));ctx=Context(op.start_tick,op.opportunity_id,op.end_tick,op.rb_indices,op.budget_bits,(),(),0,())
        empty=[]
        for number in (1,2):
            obs=CausalObserver([make_contract('F'+str(i),'B') for i in range(number)],model).refresh(ctx);empty.append(encode(model,obs,ctx,safety(model,obs,ctx)))
        ep=pack(empty);small={k:torch.cat((v,ep[k]),0) for k,v in small.items()}
        for position in params:
            points={};digests={};maxima={}
            for kind,module in [('policy',policy),('value',value)]:
                arrays=params[position][kind];theta=flatten(module,arrays);points[kind]=theta;digest=hashlib.sha256();maximum=0.;count=0
                for first in range(0,7020,16):
                    if monotonic()-start>900:raise TimeoutError('all-column table derivative clock')
                    block={k:v[first:first+16] for k,v in data.items()}
                    with torch.no_grad():J=jacobian(module,theta,block).numpy()
                    reference=independent(module,arrays,{k:v.numpy() for k,v in block.items()})
                    legal=block['mask'].numpy() if kind=='policy' else np.ones(len(J),dtype=bool)
                    error=float(np.max(np.abs(J[legal]-reference[legal])));maximum=max(maximum,error);assert error<=2e-12,(position,kind,first,error)
                    if position=='initial':assert np.all(J[legal,:-17]==0)
                    digest.update(J[legal].tobytes());count+=int(legal.sum());completed+=len(block['x'])
                maxima[kind]=maximum;digests[kind]=dict(sha256=digest.hexdigest(),rows=count,columns=len(theta))
            modes=('public_table','original_information') if position=='diagnostic' else ('public_table',)
            checks=[]
            for mode in modes:
                pol=Policy(mode=mode);val=Value(mode=mode);t=points['policy'].clone().requires_grad_(True);vt=points['value'].clone().requires_grad_(True)
                z=torch.func.functional_call(pol,named(pol,t),(small,));pred=torch.func.functional_call(val,named(val,vt),(small,));prob=z.softmax(-1)
                with torch.no_grad():J=jacobian(pol,t.detach(),small).numpy();VJ=jacobian(val,vt.detach(),small).numpy()
                if mode=='original_information':
                    for mod,kind,primary in [(pol,'policy',J),(val,'value',VJ)]:
                        r=independent(mod,params[position][kind],{k:v.numpy() for k,v in small.items()});mask=small['mask'].numpy() if kind=='policy' else np.ones(8,dtype=bool)
                        assert np.max(np.abs(primary[mask]-r[mask]))<=2e-12
                def check(output,leaf,expected,label):
                    nonlocal ordinary
                    actual=torch.autograd.grad(output,leaf,retain_graph=True)[0].detach().numpy();ordinary+=1
                    err=float(np.max(np.abs(actual-expected)));assert err<=2e-11,(label,err)
                    checks.append(dict(mode=mode,label=label,max_abs_error=err,columns=len(actual)))
                for i in range(8):
                    allowed=torch.nonzero(small['mask'][i]).flatten().tolist()
                    for a in allowed:check(z[i,a],t,J[i,a],f'logit_{i}_{a}')
                    check(pred[i],vt,VJ[i],f'value_{i}')
                    if i>=6:continue
                    g=list(map(F,rows[selection[i]]['guidance']));best=max(g[a] for a in allowed)
                    q=max(allowed,key=lambda a:g[a]);j=next(a for a in allowed if a!=q)
                    check(z[i,q]-z[i,j],t,J[i,q]-J[i,j],f'margin_{i}')
                    regret=np.zeros(9);high=np.zeros(9)
                    for a in allowed:regret[a]=float(best-g[a]);high[a]=int(best-g[a]>F(1,20))
                    pp=prob[i].detach().numpy()
                    for label,w in [('expected',regret),('high',high)]:
                        expected=np.sum((pp*(w-np.dot(pp,w)))[:,None]*J[i],axis=0)
                        check((prob[i]*torch.tensor(w)).sum(),t,expected,f'{label}_{i}')
            answers.append(dict(position=position,independent_max_abs_errors=maxima,all_column_hashes=digests,ordinary_checks=checks))
            print(dict(position=position,max_abs_errors=maxima,ordinary_calls=ordinary),flush=True)
        try:named(policy,torch.zeros(2433,dtype=torch.float64))
        except ValueError:pass
        else:raise AssertionError('old width accepted')
        analysis=dict(states=7020,positions=3,new_joint_parameter_positions=1,results=answers,ordinary_autograd_calls=ordinary,all_policy_columns=4529,all_value_columns=3665,completed_state_module_positions=completed,legacy_width_rejected=True,forward_counters=COUNTS,new_solver_calls=0,new_optimizer_steps=0,new_O_queries=0,new_environment_rollouts=0,new_adoptions=0,safe_constructor_integrated=False,G8_original=False,execution_seconds=monotonic()-start)
        write_at(OUT,'analysis.json',analysis);write_at(OUT,'decision.json',dict(passed=True,status='FULL_TABLE_ALL_COLUMN_DERIVATIVES_VERIFIED',G8_original=False))
        assert sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())<128*1024**2
        verify(entry['bindings'],entry['external'])
    except BaseException as exc:write_at(OUT,'failure.json',dict(error=repr(exc),ordinary_calls=ordinary,completed_state_module_positions=completed));raise
    finally:seal(OUT,entry)

if __name__=='__main__':main()
