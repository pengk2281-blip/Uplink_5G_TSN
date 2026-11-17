"""Original sampler replay and read-only Adam directions; no research updates."""
from .common import *


def sampler(variant,seed,learner,data,torch):
    c=learner.config;g=torch.Generator().manual_seed(seed+840400);total=0;verified=[];last=None
    for episode in range(c['episodes']):
        sid=c['train'][episode%len(c['train'])]
        if variant=='B5':n=len(data['perconfig'][sid])
        else:n=read(OLD/f'{variant}/seed{seed}/trajectory{episode+1}.json')['structure']['decisions']
        for epoch in range(c['epochs']):
            order=torch.randperm(n,generator=g)
            for start in range(0,n,c['minibatch']):
                idx=order[start:start+c['minibatch']];k=len(idx)
                demoids=torch.randint(len(data['demos']),(k,),generator=g)
                second=torch.randint(len(data['demos']),(k,),generator=g) if variant=='B5' else None
                last=dict(episode=episode+1,epoch=epoch+1,config=sid,own_indices=idx.tolist(),demoids=demoids.tolist(),
                          second_demoids=second.tolist() if second is not None else None)
                total+=1
        if episode+1 in (3,6):
            cp=torch.load(OLD/f'{variant}/seed{seed}/checkpoint{episode+1}.pt',map_location='cpu',weights_only=False)
            assert torch.equal(g.get_state(),cp['rng']) and cp['optimizer_steps']==total
            verified.append(episode+1)
    assert torch.equal(g.get_state(),learner.rng.get_state()) and total==learner.optimizer_steps
    return dict(last_batch=last,checkpoint_rng_bytes_verified=verified,optimizer_steps_accounted=total)


def evaluate(variant,seed,data,roots,choices,c):
    from rl_training.stage8c4n_learning import torch,Learner,pack,ce,phash
    from r20_6g_tsn.research.innovation_symmetry.common import greedy
    learner=Learner.load(OLD/f'{variant}/seed{seed}/checkpoint6.pt')
    before=memory_hash(learner,torch);sam=sampler(variant,seed,learner,data,torch)
    training=read(OLD/f'{variant}/seed{seed}/training.json');complete=read(OLD/f'{variant}/seed{seed}/complete.json')
    assert len(training)==6 and training[-1]['update']['policy_hash_after']==phash(learner.policy)==complete['policy_hash']
    assert training[-1]['update']['optimizer_steps']==complete['optimizer_steps']==learner.optimizer_steps
    config=learner.config;lam=config['guide_schedule']['start']+(config['guide_schedule']['end']-config['guide_schedule']['start'])*(config['episodes']-1)/(config['episodes']-1)
    assert lam==training[-1]['update']['lambda_guide']
    coeff=lam/2 if variant=='B4' else .5 if variant=='B6' else 1.
    params=tuple(learner.policy.parameters());batch=sam['last_batch']
    def sampled_loss(ids):
        rows=[data['demos'][j] for j in ids];x,p,m=pack(rows)
        return ce(learner.policy(x,p,m),torch.tensor([r['target'] for r in rows]),torch.tensor([r['weight'] for r in rows],dtype=torch.float64))
    if variant=='B5':loss=.5*(sampled_loss(batch['demoids'])+sampled_loss(batch['second_demoids']))
    else:loss=coeff*sampled_loss(batch['demoids'])
    glast=flatgrad(loss,params,torch)
    e3=read(E3/f'cells/{variant}_seed{seed}.json');gd=torch.tensor(e3['global_gradient'],dtype=torch.float64)
    hypothetical_grad=coeff*gd;clipped,norm,clipscale=clipped_vector(hypothetical_grad,config['max_grad_norm'],torch)
    ulast,unext,steps=vectors(learner,clipped,torch)
    oldrows={r['root']:r for r in e3['rows']};rows=[]
    for root in roots:
        row=data['perconfig'][root['config']][root['record_index']]
        assert row['features']==root['feature_rows'] and list(row['mask'])==root['mask'] and row['target']==root['target']
        x,p,m=pack([row]);logits=learner.policy(x,p,m);t=row['target']
        winners=(logits[0]==logits[0].max()).nonzero().flatten().tolist();sel=greedy(winners,root['actions'],root['candidate_deadlines'])
        assert sel==choices[root['root'],variant,seed]['selected']==oldrows[root['root']]['selected']
        margin=logits[0,t]-logits[0,sel];gm=flatgrad(margin,params,torch)
        d=dict(full_static_CE=-float(gd.dot(gm)),last_static_component=-float(glast.dot(gm)),
            last_Adam_operator=float(ulast.dot(gm)),hypothetical_next_static_Adam=float(unext.dot(gm)))
        assert abs(d['full_static_CE']-oldrows[root['root']]['global_direction'])<c['numeric_identity_tolerance']
        rows.append(dict(root=root['root'],config=root['config'],target=t,selected=sel,margin=float(margin.detach()),directions=d))
    assert before==memory_hash(learner,torch) and all(p.grad is None for p in params)
    return dict(variant=variant,seed=seed,checkpoint=6,sampler=sam,lambda_final=lam,static_coefficient=coeff,
        last_static_component_loss_at_final=float(loss.detach()),last_static_gradient_norm=float(glast.norm()),
        hypothetical_gradient_norm=norm,hypothetical_clip_scale=clipscale,last_Adam_vector_norm=float(ulast.norm()),next_static_Adam_vector_norm=float(unext.norm()),
        parameter_steps=steps,original_last_configuration=training[-1]['config'],original_reward_used=training[-1]['update']['reward_used'],
        own_trajectory_gradients_recovered=False,PPO_gradient_recovered=False,
        memory_hash_before=before,memory_hash_after=memory_hash(learner,torch),
        rows=rows,summary=summary(rows,c),last_static_gradient=glast.tolist(),last_Adam_vector=ulast.tolist(),hypothetical_next_static_Adam_vector=unext.tolist())


def main():
    freeze()
    from .test_design import checks
    write('design_tests.json',checks())
    import torch
    c=read(CONFIG);torch.set_num_threads(c['threads'])
    data=torch.load(OLD/'teacher_data.pt',map_location='cpu',weights_only=False);assert len(data['demos'])==c['teacher_rows']
    rootconfig=read(ROOT/'configs/innovation_gradient_audit.json');roots,choices=load_roots(rootconfig)
    cells=[]
    for v in c['variants']:
        for seed in c['seeds']:
            q=evaluate(v,seed,data,roots,choices,c);write(f'cells/{v}_seed{seed}.json',q)
            cells.append({k:x for k,x in q.items() if k not in ('rows','last_static_gradient','last_Adam_vector','hypothetical_next_static_Adam_vector')})
            print(v,seed,q['summary']['counts'],flush=True)
    assert not integrity()
    write('analysis.json',dict(cells=cells))
    write('recoverability.json',dict(source_of_truth='original stage8c4n run/runtime and learning module',
        preserved=['static teacher rows','policy/value/checkpoint optimizer states','sampling generator bytes','episode aggregate metrics and losses'],
        absent=['per-step own trajectory features/targets/weights','old action log probabilities','rewards/vector costs/advantages','intermediate parameters and pre-last optimizer moments'],
        recovered=['last teacher sampling indices with checkpoint3/6 RNG equality','static sampled objective evaluated at final parameters','saved-moment Adam algebraic vector'],
        not_recovered=['full historical PPO gradient','own-trajectory teacher gradient','exact pre-last parameters','finite historical margin change'],
        historical_gradient_causal_attribution_allowed=False))
    report(cells)
    write('completion.json',dict(complete=True,cells=9,root_cells=666,policy_updates=0,environment_steps=0,held_out_reads=0,
        synthetic_tensor_optimizer_steps=3,memory_hashes_unchanged=True,input_mismatches=[],G8=False,original_No_Go_unchanged=True))


def report(cells):
    lines=['# E4：冻结优化器方向审查结果','',
        '完成9个冻结模型、74个既定状态共666个单元诊断；研究policy更新0、环境步0、认证数值读取0。原No-Go及G8=false保留。','',
        '各列只统计72个既定错误，格式为有利/不利/近零。Adam列是保存算子向量在最终参数处的局部margin投影，不能直接解释为历史有限步改善。','',
        '|方法|seed|E3全体CE|原末批静态项（在最终参数处）|保存的末次Adam算子|假设下一步仅静态项Adam|',
        '|---|---:|---|---|---|---|']
    for q in cells:
        fields=('full_static_CE','last_static_component','last_Adam_operator','hypothetical_next_static_Adam')
        vals=['/'.join(str(q['summary']['counts'][f].get(s,0)) for s in ('positive','negative','near_zero')) for f in fields]
        lines.append(f"|{q['variant']}|{q['seed']}|"+'|'.join(vals)+'|')
    lines+=['','## 恢复范围','',
        '全部原采样序列在checkpoint3/6恢复相同generator bytes与step计数；9个模型完整内存hash未改变。原最后episode配置由冻结训练流程确定为stress，未根据本轮结果选择。',
        'B5末批监督目标可从原静态数据和采样索引恢复，但这里在最终参数处评估，不是更新前历史梯度。B4/B6只恢复静态分量；原逐步自身轨迹与PPO标签未保存，完整目标梯度仍未知。',
        '原source中的B4目标是PPO（含entropy）+λ/2×(自身CE+静态CE)，B5是两个静态batch CE的均值，B6是(自身CE+静态CE)/2且不含环境回报。value网络独立。','',
        '## 判读限制','',
        '末次保存moment可复原Adam代数向量；未复原前参数、逐次梯度或精确有限步margin变化，不能分离PPO与CE的因果贡献。',
        '“下一步仅静态项”明确是假设梯度，保留原moment、lr、eps、betas和clipping。它移除了未知项，不是原完整训练下一步，也没有执行优化。',
        'CE下降方向、Adam局部方向与完成greedy纠错是三个不同问题。B6无RL回报，必须继续作为RL必要性的反例；本轮不提供独立RL收益、SLA改善或新方法创新验收。',
        '74个状态为teacher定向子集，不是独立重复或部署错误率。无新loss、架构、reward、critic、数据、seed、训练预算、V3或8C-5。']
    p=OUT/'RESULTS.md'
    if p.exists():raise FileExistsError(p)
    p.write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':main()
