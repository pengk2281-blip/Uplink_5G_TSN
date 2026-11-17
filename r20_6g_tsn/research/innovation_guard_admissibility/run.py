import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import sys
import subprocess
import time
from .common import *


def early_worker(v,seed,k):
    import numpy as np
    from scipy.optimize import nnls
    from rl_training.stage8c4n_learning import torch,Learner
    c=read(CONFIG);torch.set_num_threads(1)
    data=torch.load(ROOT/'artifacts/stage8c4n/teacher_data.pt',map_location='cpu',weights_only=False);pairs=read(E5/'pairs.json')
    learner=Learner.load(ROOT/f'artifacts/stage8c4n/{v}/seed{seed}/checkpoint{k}.pt');before=memory_hash(learner,torch)
    a,norms=matrix(learner.policy,pairs,data,torch);u,rawnorm,kind=early_direction(learner,k,data,c)
    start=time.perf_counter();y,rnorm=nnls(a.T,-u,maxiter=c['maxiter']);seconds=time.perf_counter()-start;d=u+a.T@y
    q=quality(a,u,d,y,c);ad=a@d;positive=int((ad>c['positive_pair_direction_tolerance']).sum())
    assert abs(rnorm-np.linalg.norm(d))<=c['identity_tolerance']
    assert before==memory_hash(learner,torch) and all(p.grad is None for p in learner.policy.parameters())
    p=OUT/f'early/{v}_seed{seed}_checkpoint{k}.npz';p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as f:np.savez(f,raw_unit=u,projected=d,dual=y,jacobian_norms=np.array(norms))
    write(f'early/{v}_seed{seed}_checkpoint{k}.json',dict(variant=v,seed=seed,checkpoint=k,computed=True,quality=q,
        positive_protected_pairs=positive,early_pass=q['candidate_pass'] and positive>0,raw_direction_norm=rawnorm,raw_direction_kind=kind,
        solver_seconds=seconds,memory_hash_before=before,memory_hash_after=memory_hash(learner,torch)))


def logits(policy,data,params,c):
    from rl_training.stage8c4n_learning import torch,pack
    zs=[]
    with torch.no_grad():
        for start in range(0,len(data['demos']),c['batch_size']):
            x,p,m=pack(data['demos'][start:start+c['batch_size']])
            z=policy(x,p,m) if params is None else torch.func.functional_call(policy,params,(x,p,m))
            zs.append(z.detach().numpy())
    import numpy as np
    return np.concatenate(zs)


def probe(v,seed,data,pairs,c):
    import numpy as np
    from rl_training.stage8c4n_learning import torch,Learner
    learner=Learner.load(ROOT/f'artifacts/stage8c4n/{v}/seed{seed}/checkpoint6.pt');before=memory_hash(learner,torch)
    e=np.load(E5/f'cells/{v}_seed{seed}.npz');s=np.load(S1/f'cells/{v}_seed{seed}.npz')
    raw=np.array(read(ROOT/f'artifacts/innovation_optimizer_audit/cells/{v}_seed{seed}.json')['last_Adam_vector'])
    scale=float(np.linalg.norm(raw));directions={'projected':s['projected']*scale,'raw_control':raw}
    offsets={sid:j*2560 for j,sid in enumerate(data['perconfig'])}
    indices=np.array([offsets[p['representative']['config']]+p['representative']['record_index'] for p in pairs])
    targets=np.array([p['target'] for p in pairs]);compet=np.array([p['competitor'] for p in pairs])
    base_logits=logits(learner.policy,data,None,c);base=base_logits[indices,targets]-base_logits[indices,compet]
    output={};records=[]
    for name,delta in directions.items():
        full_linear=e['jacobian_norms']*(e['A']@delta)
        for alpha in c['finite_step_multipliers']:
            params={};offset=0
            for key,p in learner.policy.named_parameters():
                count=p.numel();change=torch.tensor(delta[offset:offset+count].reshape(p.shape),dtype=torch.float64);offset+=count
                params[key]=p.detach().clone()+alpha*change
            assert offset==len(delta)
            z=logits(learner.policy,data,params,c);margin=z[indices,targets]-z[indices,compet]
            linear=alpha*full_linear;stats=margin_changes(base,margin,linear,pairs,c)
            key=f'{name}_{alpha}';output[key]=margin;output[key+'_linear']=linear
            records.append(dict(direction=name,multiplier=alpha,**stats))
    assert before==memory_hash(learner,torch) and all(p.grad is None for p in learner.policy.parameters())
    p=OUT/f'finite/{v}_seed{seed}.npz';p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as f:np.savez(f,baseline=base,**output)
    return dict(variant=v,seed=seed,checkpoint=6,records=records,original_scale=scale,
        memory_hash_before=before,memory_hash_after=memory_hash(learner,torch),finite_pass=all(r['finite_pass'] for r in records if r['direction']=='projected'))


def main():
    freeze()
    from .test_design import checks
    c=read(CONFIG);write('design_tests.json',checks(c))
    from rl_training.stage8c4n_learning import torch,Learner,phash
    torch.set_num_threads(1);data=torch.load(ROOT/'artifacts/stage8c4n/teacher_data.pt',map_location='cpu',weights_only=False);pairs=read(E5/'pairs.json')
    initial_hashes={}
    for seed in c['seeds']:
        hashes={v:phash(Learner.load(ROOT/f'artifacts/stage8c4n/{v}/seed{seed}/checkpoint0.pt').policy) for v in c['variants']}
        assert len(set(hashes.values()))==1;initial_hashes[str(seed)]=hashes
    write('initial_aliases.json',dict(policy_hashes=initial_hashes,unique_initial_solves=3,nominal_initial_models=9))
    early=[]
    unique=[('B4',seed,0) for seed in c['seeds']]+[(v,seed,3) for v in c['variants'] for seed in c['seeds']]
    for v,seed,k in unique:
        print('early',v,seed,k,flush=True);start=time.perf_counter()
        cmd=[sys.executable,'-m','r20_6g_tsn.research.innovation_guard_admissibility.run','--early-worker',v,str(seed),str(k)]
        try:
            proc=subprocess.run(cmd,cwd=REPO,capture_output=True,text=True,timeout=c['per_early_cell_seconds'],creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
            log=dict(returncode=proc.returncode,stdout=proc.stdout,stderr=proc.stderr,timed_out=False,seconds=time.perf_counter()-start)
        except subprocess.TimeoutExpired as ex:
            def dec(x):return x.decode('utf-8',errors='replace') if isinstance(x,bytes) else x or ''
            log=dict(returncode=None,stdout=dec(ex.stdout),stderr=dec(ex.stderr),timed_out=True,seconds=time.perf_counter()-start)
        write(f'logs/{v}_seed{seed}_checkpoint{k}.json',log)
        if log['returncode']==0 and not log['timed_out']:r=read(OUT/f'early/{v}_seed{seed}_checkpoint{k}.json')
        else:
            r=dict(variant=v,seed=seed,checkpoint=k,computed=False,early_pass=False,failure='timeout' if log['timed_out'] else 'solver_error')
            write(f'failures/{v}_seed{seed}_checkpoint{k}.json',r)
        early.append(r);print('early result',v,seed,k,r.get('quality'),flush=True)
    nominal=[]
    for v in c['variants']:
        for seed in c['seeds']:
            for k in c['early_checkpoints']:
                representative='B4' if k==0 else v
                result=next(r for r in early if (r['variant'],r['seed'],r['checkpoint'])==(representative,seed,k))
                nominal.append(dict(variant=v,seed=seed,checkpoint=k,representative=representative,early_pass=result['early_pass']))
    finite=[]
    for v in c['variants']:
        for seed in c['seeds']:
            result=probe(v,seed,data,pairs,c);write(f'finite/{v}_seed{seed}.json',result);finite.append(result)
            print('finite',v,seed,[(r['direction'],r['multiplier'],r['decreased_pairs']) for r in result['records']],flush=True)
    early_gate=all(r['early_pass'] for r in nominal);finite_gate=all(r['finite_pass'] for r in finite)
    assert not integrity()
    write('analysis.json',dict(early_unique_cells=early,early_nominal_cells=nominal,finite_cells=finite,
        early_gate=early_gate,finite_gate=finite_gate,necessary_conditions_pass=early_gate and finite_gate,training_permission=False,G8=False))
    write('completion.json',dict(complete=True,early_solver_attempts=12,early_nominal_models=18,functional_parameter_probes=54,
        policy_optimizer_updates=0,persistent_parameter_updates=0,environment_steps=0,held_out_reads=0,memory_hashes_unchanged=True,G8=False,original_No_Go_unchanged=True))
    report(early,finite,early_gate,finite_gate)


def report(early,finite,eg,fg):
    lines=['# E5-A1：早期与有限步训练前审查结果','',f'early门槛={eg}；finite门槛={fg}；training_permission=false；G8=false。','',
        '|代表模型|seed|checkpoint|计算完成|KKT认证|范数保留|正方向pair数|early通过|','|---|---:|---:|---|---|---:|---:|---|']
    for r in early:
        q=r.get('quality',{});lines.append(f"|{r['variant']}|{r['seed']}|{r['checkpoint']}|{r['computed']}|{q.get('certified')}|{q.get('retention')}|{r.get('positive_protected_pairs')}|{r['early_pass']}|")
    lines+=['','初始化B4/B5/B6各seed policy相同，三个代表结果映射到九个名义模型，不作为独立重复；初始方向只是原静态teacher CE代理，不是完整RL首步。','',
        '|模型|seed|方向|步长倍率|下降pair数|最坏下降|最大一阶余项|','|---|---:|---|---:|---:|---:|---:|']
    for r in finite:
        for p in r['records']:lines.append(f"|{r['variant']}|{r['seed']}|{p['direction']}|{p['multiplier']}|{p['decreased_pairs']}|{p['max_decrease']:.8g}|{p['maximum_first_order_remainder']:.8g}|")
    lines+=['','有限步下降使用原logit margin与预注册1e-10容忍。全部固定步长均报告，不选择best step；raw_control仅配对描述，不作为候选门槛。',
        '只有临时parameter字典forward，原policy/value/optimizer/RNG及模型文件不变；无训练、持久参数更新、环境或认证数值访问。',
        '本轮结果不改变S1最终一阶认证；不证明训练曲线、闭环SLA或RL必要性。未满足本轮全部必要条件时不进入训练。无V3或正式8C-5。']
    p=OUT/'RESULTS.md'
    if p.exists():raise FileExistsError(p)
    p.write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    if '--early-worker' in sys.argv:early_worker(sys.argv[-3],int(sys.argv[-2]),int(sys.argv[-1]))
    else:main()
