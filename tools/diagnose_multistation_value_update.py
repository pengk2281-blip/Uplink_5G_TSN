"""Read v2 evidence and reproduce its first update without new interaction."""
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from tools import run_multistation_service_action_rl as old

ROOT=old.REPO/'r20_6g_tsn/artifacts/multistation_value_update_v3_20261123'
b=old.base

def metric(net,data):
    with torch.no_grad():
        logits,values,_=net(data['raw'],data['extra'],data['mask'])
        p=logits.softmax(1)[:,34]
    return dict(wait_recall=float((logits.argmax(1)==34).float().mean()),
                mean_wait_probability=float(p.mean()),value_mean=values.mean(0).tolist())

def cat(parts):return {k:torch.cat([x[k] for x in parts]) for k in parts[0]}

def batch(seed,arm,u):
    arrays=[];ds=[];aa=[];rr=[]
    for radio in (1811,1812):
        out=old.BOX/'runs'/f'{seed}_{arm}_u{u:02d}_{radio}'/str(radio)/'output'
        x,d=b.records(out);a,r=b.advantages(d,b.read_binary(out/'rl_rewards.bin',b.REW))
        arrays.append(x);ds.append(d);aa.append(a);rr.append(r)
    return cat(arrays),np.concatenate(ds),torch.from_numpy(np.concatenate(aa)),torch.from_numpy(np.concatenate(rr))

def replay(seed,arm,wait,mode):
    torch.manual_seed(seed);net=old.Net(arm=='history')
    net.load_state_dict(torch.load(old.ROOT/f'init_{seed}/bc.pt',weights_only=True))
    opt=torch.optim.Adam(net.parameters(),lr=3e-4)
    data,d,a,target=batch(seed,arm,1)
    oldlp=torch.from_numpy(d['logp'].copy());av=-(a[:,0]+100*a[:,1]);av=(av-av.mean())/(av.std()+1e-8)
    gradients=[];trace=[metric(net,wait)];stop=False
    for epoch in range(4):
        for idx in torch.randperm(len(d)).split(1024):
            x=b.slice_data(data,idx);lp,ent,values=b.probability(net,x)
            ratio=(lp-oldlp[idx]).exp();p=-torch.minimum(ratio*av[idx],ratio.clamp(.8,1.2)*av[idx]).mean()
            v=.25*((values-target[idx])**2).mean();e=-.01*ent.mean()
            if mode=='joint':
                params=[z for z in net.parameters() if z.requires_grad]
                gs=[]
                for loss in (p,v,e):
                    g=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
                    gs.append(torch.cat([(torch.zeros_like(z) if q is None else q).flatten() for z,q in zip(params,g)]))
                gradients.append(dict(policy_norm=float(gs[0].norm()),value_norm=float(gs[1].norm()),entropy_norm=float(gs[2].norm()),
                    policy_value_cos=float(torch.dot(gs[0],gs[1])/(gs[0].norm()*gs[1].norm()+1e-20)),
                    value_loss=float(v),policy_loss=float(p)))
            loss={'joint':p+v+e,'no_value':p+e,'value_only':v,'entropy_only':e}[mode]
            opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(net.parameters(),.5);opt.step()
            kl=float((oldlp[idx]-lp).mean())
            if kl>.03:stop=True;break
        trace.append(metric(net,wait))
        if stop:break
    result=dict(mode=mode,trace=trace,gradients=gradients,epochs=epoch+1)
    if mode=='joint':
        saved=torch.load(old.ROOT/f'{seed}_{arm}/u01.pt',weights_only=True)
        result['archived_weight_max_error']=max(float((z-saved[k]).abs().max()) for k,z in net.state_dict().items())
        assert result['archived_weight_max_error']<1e-6,result['archived_weight_max_error']
    return result

def main():
    torch.set_num_threads(2);started=time.time();ROOT.mkdir(exist_ok=True)
    stamp=ROOT/'diagnostic_registration.json'
    assert not stamp.exists(),'diagnostic already registered'
    old.save(stamp,dict(protocol_sha256=old.HASH(ROOT/'PROTOCOL.md'),script_sha256=old.HASH(Path(__file__)),
        started_epoch=started,max_seconds=900,source='frozen v2 only; no new simulator run',
        source_registration_sha256=old.HASH(old.ROOT/'registration.json')))
    demos=[b.records(old.BOX/'runs'/f'demo_{r}'/str(r)/'output')[0] for r in (1811,1812)]
    demo=cat(demos);wait=b.slice_data(demo,torch.where(demo['action']==34)[0]);del demos,demo
    report={}
    for seed in (73,137):
        for arm in ('raw','history'):
            net=old.Net(arm=='history');rows=[]
            logs=old.load(old.ROOT/f'{seed}_{arm}/training.json')
            for u in range(33):
                path=old.ROOT/(f'init_{seed}/bc.pt' if u==0 else f'{seed}_{arm}/u{u:02d}.pt')
                net.load_state_dict(torch.load(path,weights_only=True))
                z=dict(update=u,**metric(net,wait),weight_sha256=old.HASH(path))
                if u:z['training_misses']=logs[u-1]['misses'];z['training_start']=logs[u-1]['start']
                rows.append(z)
            calibration=[]
            for u in (1,2,4,8,16,32):
                _,d,a,ret=batch(seed,arm,u);target=ret.numpy();pred=d['value']
                var=target.var(0)
                calibration.append(dict(update=u,records=len(d),pred_mean=pred.mean(0).tolist(),
                    target_mean=target.mean(0).tolist(),mse=((target-pred)**2).mean(0).tolist(),
                    explained_variance=np.where(var>1e-12,1-(target-pred).var(0)/np.maximum(var,1e-12),0).tolist(),
                    note='GAE bootstrapped target; not independent Monte Carlo truth'))
            interventions=[replay(seed,arm,wait,m) for m in ('joint','no_value','value_only','entropy_only')]
            report[f'{seed}_{arm}']=dict(checkpoints=rows,calibration=calibration,first_update=interventions)
            old.save(ROOT/'diagnostic.json',report)
            print(seed,arm,'wait first/final',rows[0]['wait_recall'],rows[-1]['wait_recall'],
                  'interventions',[(x['mode'],x['trace'][-1]['mean_wait_probability']) for x in interventions],flush=True)
            assert time.time()-started<900
    old.save(ROOT/'diagnostic_completion.json',dict(seconds=time.time()-started,existing_wait_states=len(wait['action']),
        new_interaction=0,temporary_first_update_gradient_fits=16,not_deployed=True))

if __name__=='__main__':main()
