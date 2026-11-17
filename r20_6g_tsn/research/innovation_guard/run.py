import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from collections import Counter
from hashlib import sha256
import gc
from .common import *


def restore(data,c):
    from r20_6g_tsn.research.stage8c4n.runtime import run
    from r20_6g_tsn.research.stage8c4j.runtime import metrics
    from r20_6g_tsn.research.stage8c4h.runtime import guidance
    from r20_6g_tsn.structured_rl.optimized_opportunity import OptimizedJointOpportunity
    scenarios={s['id']:s for s in read(ROOT/'artifacts/stage8c4h/development_V2_traces.json')}
    scores={};restores=[]
    for sid in c['train_configs']:
        sim,records,_=run(scenarios[sid],'B0');name=sid.split('/')[-1]
        assert len(records)==len(data['perconfig'][sid])==2560
        for old,row in zip(data['perconfig'][sid],records):
            assert canonical(old)==canonical({k:row[k] for k in ('features','mask','target','weight')})
        actions=[(r['ctx'].tick,r['action']) for r in records]
        n=read(ROOT/f'artifacts/stage8c4n/teacher/{name}.json');h=read(ROOT/f'artifacts/stage8c4h/rules/{name}_B4.json')
        assert sha256(str(actions).encode()).hexdigest()==n['action_hash']
        assert sha256(canonical(actions)).hexdigest()==h['action_hash'] and sha256(canonical(sim.log)).hexdigest()==h['event_hash']
        assert canonical(metrics(sim))==canonical(n['metrics'])
        calc=OptimizedJointOpportunity(sim.config);rows=[]
        for idx,r in enumerate(records):
            ob=r['obs'];o=calc.calculate(ob,r['ctx']);g=guidance(ob,o)
            assert o.action_ids==r['view'].actions and o.H==r['view'].H and o.legal_mask==r['view'].h_mask
            assert all(g[r['target']]>=g[j] for j,v in enumerate(r['mask']) if v)
            rows.append(dict(index=idx,target=r['target'],mask=list(r['mask']),guidance=g,region=r['region'],
                debt=[dict(Z=v.Z,Y=v.Y,period=v.contract.period) for v in ob.flows],delta_X=o.delta_X,delta_U=o.delta_U))
        scores[sid]=rows;restores.append(dict(config=sid,decisions=2560,full_inputs_actions_events_endpoint_restored=True,
            full_FLUSH=sim.tail_accounting_tick>=scenarios[sid]['horizon_ticks']))
        write(f'scores/{name}.json',rows);print('restored',sid,flush=True)
        del sim,records,rows,calc;gc.collect()
    write('restorations.json',restores)
    return scores


def main():
    freeze()
    from .test_design import checks
    c=read(CONFIG);write('design_tests.json',checks(c))
    import numpy as np
    from rl_training.stage8c4n_learning import torch,Learner
    torch.set_num_threads(c['threads']);data=torch.load(ROOT/'artifacts/stage8c4n/teacher_data.pt',map_location='cpu',weights_only=False)
    scores=restore(data,c);pairs=make_pairs(scores,data,c);assert pairs
    write('pairs.json',pairs);counts=Counter(x['config'] for p in pairs for x in p['occurrences'])
    cells=[]
    for v in c['variants']:
        for seed in c['seeds']:
            learner=Learner.load(ROOT/f'artifacts/stage8c4n/{v}/seed{seed}/checkpoint6.pt');before=memory_hash(learner,torch)
            a,norms=matrix(learner.policy,pairs,data,torch)
            raw=np.array(read(E4/f'cells/{v}_seed{seed}.json')['last_Adam_vector'],dtype=np.float64);rawnorm=float(np.linalg.norm(raw));assert rawnorm>0
            u=raw/rawnorm;d,y,solver=project(a,u,c);q=quality(a,u,d,y,c)
            assert before==memory_hash(learner,torch) and all(p.grad is None for p in learner.policy.parameters())
            path=OUT/f'cells/{v}_seed{seed}.npz';path.parent.mkdir(parents=True,exist_ok=True)
            if path.exists():raise FileExistsError(path)
            np.savez(path,A=a,raw_unit=u,projected=d,dual=y,jacobian_norms=np.array(norms))
            result=dict(variant=v,seed=seed,unique_pairs=len(pairs),original_pairs=sum(counts.values()),
                zero_Jacobians=sum(n==0 for n in norms),parameter_count=a.shape[1],matrix_bytes=a.nbytes,
                original_Adam_norm=rawnorm,solver=solver,quality=q,memory_hash_before=before,memory_hash_after=memory_hash(learner,torch))
            write(f'cells/{v}_seed{seed}.json',result);cells.append(result)
            print(v,seed,'certified',q['certified'],'retention',q['retention'],'iterations',solver['iterations'],flush=True)
    assert not integrity()
    allpass=all(q['quality']['candidate_pass'] for q in cells)
    write('analysis.json',dict(cells=cells,protected_pairs_by_config=dict(counts),unique_pairs=len(pairs),
        original_pairs=sum(counts.values()),all_nine_candidate_feasibility_pass=allpass,training_permission=False,G8=False))
    write('completion.json',dict(complete=True,full_teacher_replays=3,teacher_decisions=7680,policy_updates=0,new_random_tapes=0,
        learned_policy_replays=0,held_out_reads=0,memory_hashes_unchanged=True,input_mismatches=[],G8=False,original_No_Go_unchanged=True))
    lines=['# E5-N1：结构排序方向保护可行性结果','',
        f'候选离线可行性门槛通过={allpass}；训练授权=false；G8=false。原No-Go保留。',
        f'原7680个teacher训练状态全部恢复。保护原pair数={sum(counts.values())}，精确去重后={len(pairs)}；配置计数={dict(counts)}。','',
        '|方法|seed|KKT认证|方向范数保留比例|最大约束违反|最大互补残差|原违反pair数|迭代数|耗时秒|','|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for r in cells:
        q=r['quality'];s=r['solver'];lines.append(f"|{r['variant']}|{r['seed']}|{q['certified']}|{q['retention']:.6g}|{q['max_violation']:.3g}|{q['max_complementarity']:.3g}|{q['raw_negative_unique_pairs']}|{s['iterations']}|{s['seconds']:.3f}|")
    lines+=['','该机制以VQ/H/O结构优势定义训练方向约束，覆盖全部原训练配置，不按72条错误补规则。H hard mask保持原接口；同分和near-tie不强制排序。',
        '零方向总可行；未认证不意味着数学不可行，也不能据此声称方向必然坍缩。仅KKT认证的投影可以解释为近似最近可行方向。',
        '这是冻结参数处的一阶可行性审查，无参数更新、learned-policy回放或SLA实验。不能认定有限步安全、sample efficiency、BC/RL修复或RL必要性。无新网络/loss/reward/critic；不创建V3、不进入8C-5。']
    p=OUT/'RESULTS.md'
    if p.exists():raise FileExistsError(p)
    p.write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':main()
