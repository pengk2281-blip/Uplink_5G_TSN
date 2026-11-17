from time import monotonic
import numpy as np
import torch

from .common import (PRE,OUT,SEEDS,UPDATES,Policy,weights_from_logits,normalizer,train_file,
                     checkpoint_path,read,write,sha,parameter_hash,COST_KEYS,SIGNS)
from ..g8_three_arm_mvp_v1.run import verify,seal


class Feedback:
    def __init__(self,payload):
        self.records=payload['records'];self.allowed=set(payload['training_indices'])
        assert {r['index'] for r in self.records}==self.allowed
        self.queries=0;self.seen={}

    def query(self,local,option):
        r=self.records[local]
        assert r['index'] in self.allowed and 0<=option<=3
        self.queries+=1
        self.seen[r['index']]=self.seen.get(r['index'],0)+1
        return [(float(r['values'][option][k])-float(r['values'][3][k]))*s*100
                for k,s in zip(COST_KEYS,SIGNS)]


def as_floats(payload):
    # Exact fractions are converted only inside the training split capability.
    from fractions import Fraction
    for r in payload['records']:
        r['values']=[{k:float(Fraction(v)) for k,v in vv.items()} for vv in r['values']]
    return payload


def save(arm,seed,fold,p,mean,std,lam,optimizer,record,dimension):
    path=checkpoint_path(arm,seed,fold)
    path.parent.mkdir(parents=True,exist_ok=True)
    assert not path.exists()
    torch.save(dict(arm=arm,seed=seed,fold=fold,policy=p.state_dict(),mean=mean.tolist(),std=std.tolist(),
                    dimension=dimension,multipliers=lam.tolist(),optimizer=optimizer.state_dict() if optimizer else None,
                    training=record,updates=0 if arm=='F' else UPDATES),path)


def run_one(arm,seed,fold,payload):
    start=monotonic()
    payload=as_floats(payload)
    mean,std=normalizer(payload)
    x=torch.tensor((np.asarray([r['features'] for r in payload['records']])-mean)/std,dtype=torch.float64)
    dimension=x.shape[-1]
    p=Policy(dimension,seed)
    initial=parameter_hash(p)
    opt=torch.optim.Adam(p.parameters(),lr=.003,eps=1e-8) if arm!='F' else None
    lam=torch.ones(4,dtype=torch.float64)
    feedback=Feedback(payload)
    generator=torch.Generator().manual_seed(seed+7000+fold*100)
    logs=[];nonzero=0
    if arm!='F':
        for step in range(UPDATES):
            n=6 if arm=='SV' else 18
            ids=torch.randint(len(payload['records']),(n,),generator=generator)
            logits=p(x[ids])
            probabilities=weights_from_logits(logits)
            if arm=='SV':
                terminal=torch.tensor([[feedback.query(int(i),j) for j in range(3)] for i in ids],dtype=torch.float64)
                costs=(probabilities[:,:3,None]*terminal).sum(1)
                weighted=costs[:,0]+(costs[:,1:]*lam).sum(1)
                loss=weighted.mean()
            else:
                u=torch.rand((n,1),generator=generator,dtype=torch.float64)
                options=(u>probabilities.detach().cumsum(1)).sum(1).clamp(max=3)
                costs=torch.tensor([feedback.query(int(i),int(j)) for i,j in zip(ids,options)],dtype=torch.float64)
                weighted=costs[:,0]+(costs[:,1:]*lam).sum(1)
                control=(weighted.sum()-weighted)/(n-1)
                advantage=(weighted-control).detach()
                logp=probabilities.gather(1,options[:,None]).squeeze(1).clamp_min(1e-300).log()
                loss=(advantage*logp).mean()
            assert torch.isfinite(loss)
            opt.zero_grad();loss.backward()
            grad=float(torch.nn.utils.clip_grad_norm_(p.parameters(),1.))
            assert np.isfinite(grad)
            nonzero+=grad>0
            opt.step()
            lam=(lam+.05*costs[:,1:].detach().mean(0)).clamp_min(0)
            if step in (0,49,99,149,199):
                logs.append(dict(update=step+1,queries=feedback.queries,loss=float(loss.detach()),gradient_norm=grad,
                                 multipliers=lam.tolist(),mean_cost_delta_pp=costs.detach().mean(0).tolist(),
                                 parameter_hash=parameter_hash(p)))
    assert feedback.queries==(0 if arm=='F' else 3600)
    final=parameter_hash(p)
    record=dict(arm=arm,seed=seed,fold=fold,initial_hash=initial,final_hash=final,queries=feedback.queries,
                accessed_coordinate_ids=sorted(feedback.seen),training_indices=payload['training_indices'],
                nonzero_gradient_updates=nonzero,logical_updates=0 if arm=='F' else UPDATES,
                distinct_external_coordinates=len(feedback.seen),seconds=monotonic()-start,logs=logs,
                training_file=str(train_file(fold)),training_file_sha256=sha(train_file(fold)),
                parameter_count=sum(q.numel() for q in p.parameters()))
    assert set(record['accessed_coordinate_ids'])<=set(payload['training_indices'])
    save(arm,seed,fold,p,mean,std,lam,opt,record,dimension)
    return record


def main():
    assert not OUT.exists() and read(PRE/'decision.json')['passed']
    frozen=dict(read(PRE/'delivery_manifest.json')['bindings']);verify(frozen)
    write(OUT/'entry.json',dict(bindings=frozen,seeds=SEEDS,updates=UPDATES,training_inputs=[str(train_file(f)) for f in (0,1)],
                              evaluation_labels_decoded=False,evaluation_labels_used_for_training=False,G8_original=False))
    torch.set_num_threads(1)
    start=monotonic();records=[]
    for fold in (0,1):
        for seed in SEEDS:
            hashes=[]
            for arm in ('F','SV','RL'):
                r=run_one(arm,seed,fold,read(train_file(fold)))
                records.append(r);hashes.append(r['initial_hash'])
                print({k:r[k] for k in ('arm','seed','fold','queries','nonzero_gradient_updates','seconds')},flush=True)
            assert len(set(hashes))==1
    write(OUT/'training_records.json',records)
    write(OUT/'training_decision.json',dict(passed=True,models=18,learned_models=12,updates=2400,
         logical_terminal_queries=sum(r['queries'] for r in records),seconds=monotonic()-start,
         evaluation_labels_decoded=False,evaluation_labels_used_for_training=False,G8_original=False))
    seal(OUT,frozen)


if __name__=='__main__':main()
