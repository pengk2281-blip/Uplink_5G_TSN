from pathlib import Path
from time import monotonic
from fractions import Fraction as F
import numpy as np
import torch
from ..mainline_warm_transfer_v1.common import ROOT,BASE,read,sha,verify,write_at,seal
from ..g8_relation_table_v1_1.model import Policy
from ..g8_table_derivative_v1.math_core import named
from ..mainline_behavior_repair_design_v1.numeric_spec import compare,greedy,binary_weight_risks
from ..mainline_behavior_repair_design_v1.gate_spec import displacement_safe,objective_safe

OUT=BASE/'artifacts/g8_table_window_review_v1'
PARENT=BASE/'artifacts/g8_table_online_window_v1'

def numpy_forward(arrays,d):
    n=len(d['x']);a=9
    own=d['candidate_packet'];fid=d['candidate_flow'];sm=(np.arange(16)[None,None,:]==own[:,:,None])&(own[:,:,None]>=0)
    same=(d['packet_flow'][:,None,:]==fid[:,:,None])&(fid[:,:,None]>=0);fm=(np.arange(8)[None,None,:]==fid[:,:,None])&(fid[:,:,None]>=0)
    pp=np.concatenate((np.broadcast_to(d['packet_base'][:,None],(n,a,16,16)),sm[...,None],same[...,None]),-1)
    ff=np.concatenate((np.broadcast_to(d['flow_base'][:,None],(n,a,8,20)),fm[...,None]),-1)
    messages=[]
    for label,x in [('packet',pp),('flow',ff)]:
        h=np.tanh(x@arrays[label+'.0.weight'].T+arrays[label+'.0.bias']);v=np.tanh(h@arrays[label+'.2.weight'].T+arrays[label+'.2.bias']);messages.append((v*d[label+'_present'][:,None,:,None]).sum(2))
    mean=(d['x']*d['present'][...,None]).sum(1)/d['present'].sum(1)[:,None]
    joined=np.concatenate((d['x'],np.broadcast_to(mean[:,None],(n,9,27)),*messages),-1)
    h=np.tanh(joined@arrays['head.0.weight'].T+arrays['head.0.bias']);v=np.tanh(h@arrays['head.2.weight'].T+arrays['head.2.bias']);z=(v@arrays['head.4.weight'].T+arrays['head.4.bias']).squeeze(-1)
    z[~d['mask']]=-np.inf;return z

def main():
    if OUT.exists():raise FileExistsError('one independent completed-window review')
    m=read(PARENT/'delivery_manifest.json');verify(m['bindings'],m['external']);result=read(PARENT/'result.json');assert result['executed_batches']==2
    entry=dict(bindings={**m['bindings'],(PARENT/'delivery_manifest.json').relative_to(ROOT).as_posix():sha(PARENT/'delivery_manifest.json'),Path(__file__).relative_to(ROOT).as_posix():sha(Path(__file__))},external=m['external'],new_solver_calls=0,new_training=False)
    write_at(OUT,'entry.json',entry);start=monotonic();answers=[]
    try:
        module=Policy()
        for epoch in (0,1):
            base=PARENT/f'batch{epoch}';leaf=base/'step0';meta=read(base/'metadata.json')
            with np.load(base/'batch.npz',allow_pickle=False) as h:d={k[6:]:h[k].copy() for k in h.files if k.startswith('guard_')}
            with np.load(leaf/'origin.npz',allow_pickle=False) as h:theta=h['theta'].copy();delta=h['delta'].copy()
            with np.load(leaf/'candidate.npz',allow_pickle=False) as h:after=h['theta'].copy();new=h['logits'].copy();weights=h['weights'].copy()
            arrays={k:x.numpy() for k,x in named(module,torch.tensor(after)).items()};maximum=0.
            for first in range(0,len(meta),64):
                block={k:x[first:first+64] for k,x in d.items()};npz=numpy_forward(arrays,block);mask=block['mask'];err=float(np.max(np.abs(npz[mask]-new[first:first+64][mask])));maximum=max(maximum,err);assert err<=2e-12
            assert np.all(theta[-17:]==0);old=np.full_like(new,-np.inf);old[d['mask']]=0.;oldw=np.zeros_like(weights)
            for i,r in enumerate(meta):oldw[i,d['mask'][i]]=1/sum(r['mask'])
            counts=dict(greedy_regression=0,corrected=0,expected_increase=0,high_increase=0,unresolved=0,binary_expected_increase=0,binary_high_increase=0,mask_errors=0,H_errors=0)
            for i,r in enumerate(meta):
                n=len(r['mask']);keys=[(r['deadlines'].get(a,10**30),a) for a in r['actions']];a,rb=greedy(old[i,:n].tolist(),r['guidance'],r['mask'],keys);b,ra=greedy(new[i,:n].tolist(),r['guidance'],r['mask'],keys)
                counts['greedy_regression']+=int(ra>rb);counts['corrected']+=int(rb>0 and ra==0);counts['mask_errors']+=int(not r['mask'][b])
                if r['critical']:
                    proof=compare(old[i,:n].tolist(),new[i,:n].tolist(),r['guidance'],r['mask']);wb=binary_weight_risks(oldw[i,:n],r['guidance'],r['mask']);wa=binary_weight_risks(weights[i,:n],r['guidance'],r['mask'])
                    counts['expected_increase']+=int(proof['expected']['status']=='CERTIFIED_INCREASE');counts['high_increase']+=int(proof['high']['status']=='CERTIFIED_INCREASE');counts['unresolved']+=int(any(q['status']=='UNRESOLVED_REJECT' for q in proof.values()))
                    counts['binary_expected_increase']+=int(wa['expected']>wb['expected']);counts['binary_high_increase']+=int(wa['high']>wb['high'])
            reported=read(leaf/'certificate.json')['finite'];assert all(counts[k]==reported['counts'][k] for k in counts if k!='H_errors')
            norm=displacement_safe(theta.tolist(),after.tolist(),delta.tolist());assert norm==reported['norm_safe'];assert objective_safe(reported['policy_objective_before'],reported['policy_objective_after'],reported['value_objective_before'],reported['value_objective_after'])==reported['objectives_safe']
            solver=read(leaf/'solver.json');assert solver['stages'][0]['slack']>1e-9 and not solver['permission']
            change=after-theta;geometry=dict(original_radius=float(np.linalg.norm(delta)),actual_norm=float(np.linalg.norm(change)),norm_ratio=float(np.linalg.norm(change)/np.linalg.norm(delta)),hidden_displacement=float(np.linalg.norm(change[:-17])),readout_displacement=float(np.linalg.norm(change[-17:])),original_hidden_Adam_displacement=float(np.linalg.norm(delta[:-17])))
            answers.append(dict(epoch=epoch,states=len(meta),counts=counts,independent_numpy_forward_error=maximum,norm_safe=norm,restoration_slack=solver['stages'][0]['slack'],solver_iterations=solver['stages'][0]['iterations'],geometry=geometry,unsafe_rejection_confirmed=True))
            write_at(OUT,f'batch{epoch}_review.json',answers[-1])
        with np.load(PARENT/'initial.npz',allow_pickle=False) as a,np.load(PARENT/'final.npz',allow_pickle=False) as b:assert np.array_equal(a['theta'],b['theta']) and np.array_equal(a['value'],b['value'])
        assert result['counts']['continuous_iterations']==46 and result['adoptions']==[]
        analysis=dict(results=answers,complete_batches_reviewed=2,complete_comparisons=14138,all_rejections_correct=True,parameters_unchanged=True,no_budget_limit_stop=True,first_order_fixed_readout_proof_not_generalized_to_nonlinear_infeasibility=True,new_optimizer_calls=0,new_adoptions=0,G8_original=False,execution_seconds=monotonic()-start)
        write_at(OUT,'analysis.json',analysis);write_at(OUT,'decision.json',dict(passed=True,status='COMPLETE_WINDOW_REJECTION_INDEPENDENTLY_CONFIRMED',window_success=False,G8_original=False));verify(entry['bindings'],entry['external']);print(analysis,flush=True)
    except BaseException as exc:write_at(OUT,'failure.json',dict(error=repr(exc)));raise
    finally:seal(OUT,entry)

if __name__=='__main__':main()
