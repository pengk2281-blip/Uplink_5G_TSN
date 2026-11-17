import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import sys
import time
import subprocess
from .common import *

def restore(sid):
    from rl_training.stage8c4n_learning import torch
    from r20_6g_tsn.research.stage8c4n.runtime import run
    from r20_6g_tsn.research.stage8c4j.runtime import metrics
    torch.set_num_threads(1)
    data=torch.load(ROOT/'artifacts/stage8c4n/teacher_data.pt',map_location='cpu',weights_only=False)
    scenarios={s['id']:s for s in read(ROOT/'artifacts/stage8c4h/development_V2_traces.json')}
    sim,records,_=run(scenarios[sid],'B0');name=sid.split('/')[-1]
    old=read(ROOT/f'artifacts/stage8c4n/teacher/{name}.json')
    rule=read(ROOT/f'artifacts/stage8c4h/rules/{name}_B4.json')
    scores=read(E5/f'scores/{name}.json')
    assert len(records)==len(data['perconfig'][sid])==len(scores)==2560
    actions=[(r['ctx'].tick,r['action']) for r in records]
    ah=sha256(canonical(actions)).hexdigest();eh=sha256(canonical(sim.log)).hexdigest()
    assert sha256(str(actions).encode()).hexdigest()==old['action_hash']
    assert ah==rule['action_hash'] and eh==rule['event_hash']
    assert canonical(metrics(sim))==canonical(old['metrics'])
    assert sim.tail_accounting_tick>=scenarios[sid]['horizon_ticks']
    rows=[]
    for idx,(r,d,s) in enumerate(zip(records,data['perconfig'][sid],scores)):
        assert canonical(d)==canonical({k:r[k] for k in ('features','mask','target','weight')})
        assert s['index']==idx and s['target']==r['target'] and s['mask']==list(r['mask']) and s['region']==r['region']
        view=r['view'];last=any(n>0 and sk==0 for n,sk in view.H[:-1])
        retry=not last and any(n==2 and sk<2 for n,sk in view.H[:-1])
        deadlines={p.packet_id:p.deadline_tick for p in r['ctx'].candidates}
        g=[F(x) for x in s['guidance']]
        for j,(dx,du) in enumerate(zip(s['delta_X'],s['delta_U'])):
            expected=sum(F(v['Z'])*F(x)-(F(v['Y'])*F(u)/v['period']**2 if v['Y'] is not None else 0)
                for v,x,u in zip(s['debt'],dx,du))
            assert expected==g[j]
        legal=[j for j,b in enumerate(r['mask']) if b]
        t=min(legal,key=lambda j:(-g[j],deadlines.get(view.actions[j],10**30),view.actions[j]))
        assert t==r['target'] and view.actions[t]==r['action']
        rows.append(dict(config=sid,record_index=idx,tick=r['ctx'].tick,actions=view.actions,
            deadlines=deadlines,H=view.H,h_mask=view.h_mask,mask=view.mask,target=r['target'],
            critical=view.critical,dominance=view.dominance,region=r['region'],last=last,retry=retry,
            guidance=s['guidance'],input_hash=sha256(canonical(d)).hexdigest()))
    rows_write(f'metadata/{name}_actions.jsonl.gz',[dict(tick=t,action=a) for t,a in actions])
    rows_write(f'metadata/{name}_events.jsonl.gz',sim.log)
    write(f'metadata/{name}.json',dict(rows=rows,action_hash=ah,event_hash=eh,metrics=metrics(sim),
        all_inputs_restored=True,full_FLUSH=True,decisions=2560))
    print('restored',sid,len(rows),flush=True)

def model(v,seed):
    import numpy as np
    from rl_training.stage8c4n_learning import torch,Learner
    from r20_6g_tsn.research.innovation_guard_admissibility.run import logits
    torch.set_num_threads(1);c,data,meta,pairs=load_inputs()
    learner=Learner.load(ROOT/f'artifacts/stage8c4n/{v}/seed{seed}/checkpoint6.pt')
    before=memory_hash(learner,torch);global_rng=sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
    raw=np.array(read(ROOT/f'artifacts/innovation_optimizer_audit/cells/{v}_seed{seed}.json')['last_Adam_vector'])
    saved=np.load(S1/f'cells/{v}_seed{seed}.npz');dirs={'projected':saved['projected']*np.linalg.norm(raw),'raw_control':raw}
    offsets,ix,ta,co=pair_indices(data,pairs)
    base=logits(learner.policy,data,None,c);base_margin=base[ix,ta]-base[ix,co]
    old=np.load(A1/f'finite/{v}_seed{seed}.npz')
    assert np.max(np.abs(base_margin-old['baseline']))<=c['identity_tolerance']
    chosen=[selection(z,m) for z,m in zip(base,meta)]
    baseline=[measurement(m,j,j,0,0) for m,j in zip(meta,chosen)]
    rows_write(f'baseline/{v}_seed{seed}.jsonl.gz',baseline)
    arrays={'baseline':base};summary=[]
    for direction,delta in dirs.items():
        for alpha in c['multipliers']:
            params={};off=0
            for key,p in learner.policy.named_parameters():
                n=p.numel();params[key]=p.detach().clone()+alpha*torch.tensor(delta[off:off+n].reshape(p.shape),dtype=torch.float64);off+=n
            assert off==len(delta)
            z=logits(learner.policy,data,params,c);key=f'{direction}_{alpha}';arrays[key]=z
            margin=z[ix,ta]-z[ix,co]
            assert np.max(np.abs(margin-old[key]))<=c['identity_tolerance']
            neg=margin-base_margin < -c['margin_tolerance']
            counts=np.zeros(7680,dtype=int);protected=np.zeros(7680,dtype=int)
            for k,pair in enumerate(pairs):
                for o in pair['occurrences']:
                    j=offsets[o['config']]+o['record_index'];counts[j]+=int(neg[k]);protected[j]+=1
            rows=[]
            for k,(m,zb,j) in enumerate(zip(meta,z,chosen)):
                r=measurement(m,j,selection(zb,m),int(counts[k]),int(protected[k]))
                r.update(variant=v,seed=seed,direction=direction,multiplier=alpha)
                rows.append(r)
            rows_write(f'rows/{v}_seed{seed}_{key}.jsonl.gz',rows)
            summary.append(dict(direction=direction,multiplier=alpha,protected_margin_decreases=int(neg.sum()),groups=aggregate(rows)))
    p=OUT/f'logits/{v}_seed{seed}.npz';p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as f:np.savez_compressed(f,**arrays)
    assert before==memory_hash(learner,torch) and all(p.grad is None for p in learner.policy.parameters())
    assert global_rng==sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
    write(f'cells/{v}_seed{seed}.json',dict(variant=v,seed=seed,baseline=aggregate(baseline),probes=summary,
        baseline_units=1,probe_units=6,state_rows=46080,memory_hash_before=before,memory_hash_after=memory_hash(learner,torch),global_RNG_unchanged=True))
    print('computed',v,seed,[(s['direction'],s['multiplier'],s['groups']['all']['counts'].get('action_changed',0)) for s in summary],flush=True)

def task(args,label,start,limit):
    remaining=budgets(start,limit)
    if remaining<=0: raise TimeoutError('total budget exhausted')
    begin=time.monotonic()
    try:
        p=subprocess.run([sys.executable,'-m','r20_6g_tsn.research.innovation_behavior.run',*args],cwd=REPO,
            capture_output=True,text=True,timeout=remaining,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        log=dict(returncode=p.returncode,stdout=p.stdout,stderr=p.stderr,timed_out=False)
    except subprocess.TimeoutExpired as ex:
        def dec(x): return x.decode(errors='replace') if isinstance(x,bytes) else x
        log=dict(returncode=None,stdout=dec(ex.stdout),stderr=dec(ex.stderr),timed_out=True)
    log.update(seconds=time.monotonic()-begin,attempts=1,timeout_seconds=remaining);write('logs/'+label+'.json',log)
    print(label,log,flush=True)
    if log['timed_out'] or log['returncode']!=0: raise RuntimeError('single attempt failed: '+label)

def main():
    freeze();start=time.monotonic()
    from .test_design import checks
    write('design_tests.json',checks());c=read(CONFIG)
    from .closure import catalog
    write('coverage_pre_execution.json',catalog())
    try:
        for sid in c['train_configs']: task(['--restore',sid],'restore_'+sid.split('/')[-1],start,c['replay_timeout_seconds'])
        cells=[]
        for v in c['variants']:
            for s in c['seeds']:
                task(['--model',v,str(s)],f'{v}_seed{s}',start,c['model_timeout_seconds'])
                cells.append(read(OUT/f'cells/{v}_seed{s}.json'))
        assert not integrity() and time.monotonic()-start<=c['total_timeout_seconds']
        write('analysis.json',dict(cells=cells,baseline_units=9,probe_units=54,probe_state_rows=414720,
            G8=False,training_permission=False,E5_A1_No_Go_unchanged=True))
        write('completion.json',dict(complete=True,teacher_replays=3,teacher_decisions=7680,baseline_units=9,
            probe_units=54,probe_state_rows=414720,seconds=time.monotonic()-start,
            policy_updates=0,persistent_updates=0,held_out_semantic_reads=0,perturbed_checkpoints_saved=0,
            original_inputs_unchanged=True,G8=False,training_permission=False))
    except Exception as ex:
        write('completion.json',dict(complete=False,stopped=True,error=repr(ex),seconds=time.monotonic()-start,G8=False,training_permission=False))
        raise

if __name__=='__main__':
    if '--restore' in sys.argv: restore(sys.argv[-1])
    elif '--model' in sys.argv: model(sys.argv[-2],int(sys.argv[-1]))
    else: main()
