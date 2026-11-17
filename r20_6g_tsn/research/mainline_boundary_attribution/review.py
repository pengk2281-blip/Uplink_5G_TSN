import sys
import time
import gzip
import pickle
from .common import *


def independent_objective(z,b,variant,c,lam,theta=None):
    from rl_training.stage8c4n_learning import torch
    if theta is None:forward=z.policy
    else:
        parts={};pos=0
        for name,p in z.policy.named_parameters():
            parts[name]=theta[pos:pos+p.numel()].view_as(p);pos+=p.numel()
        forward=lambda x,p,m:torch.func.functional_call(z.policy,parts,(x,p,m))
    def log_probs(x,p,m):
        scores=forward(x,p,m);return scores-scores.logsumexp(dim=1,keepdim=True)
    def supervised(x,p,m,t,w):
        lp=log_probs(x,p,m)
        return (-lp[torch.arange(len(t)),t]*w).mean()
    d=b['ids'];lp=log_probs(b['dx'][d],b['dp'][d],b['dm'][d])
    zero=lp[torch.isfinite(lp)].sum()*0
    sa=supervised(b['dx'][d],b['dp'][d],b['dm'][d],b['dt'][d],b['dw'][d]);pol=own=sb=zero
    if variant=='B5':
        s=b['second'];sb=supervised(b['dx'][s],b['dp'][s],b['dm'][s],b['dt'][s],b['dw'][s]);total=(sa+sb)/2
    else:
        i=b['idx'];own=supervised(b['x'][i],b['p'][i],b['mask'][i],b['t'][i],b['w'][i])
        if variant=='B4':
            lp=log_probs(b['x'][i],b['p'][i],b['mask'][i]);pr=lp.exp()
            entropy=-(pr*lp.masked_fill(~b['mask'][i],0)).sum(1)
            ratio=(lp[torch.arange(len(i)),b['action'][i]]-b['oldlogp'][i]).exp()
            obj1=ratio*b['adv'][i];obj2=ratio.clamp(1-c['clip'],1+c['clip'])*b['adv'][i]
            pol=-torch.minimum(obj1,obj2).mean()-c['entropy']*entropy.mean()
            total=pol+lam*(own+sa)/2
        else:total=(own+sa)/2
    return dict(ppo=pol,own=own,static_a=sa,static_b=sb,total=total)


def independent_behavior(before,after,meta):
    counts={}
    for i,row in enumerate(meta):
        allowed=list(range(len(row['actions'])))
        def chosen(scores):
            return sorted(allowed,key=lambda j:(-float(scores[j]),row['deadlines'].get(row['actions'][j],10**30),row['actions'][j]))[0]
        old,new=chosen(before[i]),chosen(after[i]);target=row['target']
        old_r=F(row['guidance'][target])-F(row['guidance'][old]);new_r=F(row['guidance'][target])-F(row['guidance'][new])
        for group in ('all',row['config'],'multiple' if sum(row['mask'])>1 else 'single'):
            q=counts.setdefault(group,{k:0 for k in ('states','changed','regret_increased','regret_decreased','point_before',
                'point_after','optimal_before','optimal_after','high_enter','high_exit','mask_errors')})
            events=dict(states=True,changed=new!=old,regret_increased=new_r>old_r,regret_decreased=new_r<old_r,
                point_before=old==target,point_after=new==target,optimal_before=old_r==0,optimal_after=new_r==0,
                high_enter=old_r<=F(1,20) and new_r>F(1,20),high_exit=old_r>F(1,20) and new_r<=F(1,20),mask_errors=not row['mask'][new])
            for key,flag in events.items():q[key]+=int(flag)
    return counts


def review_cell(row,meta,config):
    from rl_training.stage8c4n_learning import torch,Learner,pack
    from ..innovation_gradient.common import memory_hash
    from ..stage8c4n.runtime import teacher_label
    from ..stage8c4n.structure import features
    from ...model.config import load_model_config
    from ...structured_rl.optimized_opportunity import OptimizedJointOpportunity
    variant,seed,cp=row['variant'],row['seed'],row['checkpoint'];prefix=f'{variant}_seed{seed}_cp{cp}'
    z=Learner.load(OLD/f'{variant}/seed{seed}/checkpoint{cp}.pt');memory=memory_hash(z,torch)
    with np.load(OUT/f'bundles/{prefix}.npz',allow_pickle=False) as a:raw={k:a[k].copy() for k in a.files}
    b={k:torch.from_numpy(v) for k,v in raw.items()}
    atol=config['tolerance']['absolute'];rtol=config['tolerance']['relative']
    def equal(actual,expected):
        actual=torch.as_tensor(actual);expected=torch.as_tensor(expected)
        assert actual.shape==expected.shape and torch.allclose(actual,expected,atol=atol,rtol=rtol)
    data=torch.load(OLD/'teacher_data.pt',map_location='cpu',weights_only=False);dx,dp,dm=pack(data['demos'])
    assert torch.equal(dx,b['dx']) and torch.equal(dp,b['dp']) and torch.equal(dm,b['dm'])
    assert b['dt'].tolist()==[r['target'] for r in data['demos']]
    equal(b['dw'],[r['weight'] for r in data['demos']])
    rng=torch.Generator();rng.set_state(z.rng.get_state())
    idx=torch.randperm(len(b['x']),generator=rng)[:z.config['minibatch']]
    ids=torch.randint(len(data['demos']),(len(idx),),generator=rng)
    assert torch.equal(idx,b['idx']) and torch.equal(ids,b['ids'])
    if variant=='B5':
        second=torch.randint(len(data['demos']),(len(idx),),generator=rng);assert torch.equal(second,b['second'])
        x,p,m=pack(data['perconfig'][row['config']]);assert torch.equal(x,b['x']) and torch.equal(p,b['p']) and torch.equal(m,b['mask'])
    else:
        with gzip.open(OUT/f'public_records/{prefix}.pkl.gz','rb') as f:records=pickle.load(f)
        model=load_model_config(require_verified_gates=False);calc=OptimizedJointOpportunity(model)
        for r in records:
            t,w,region,gap,_=teacher_label(model,r['obs'],r['ctx'],r['view'],calc)
            ff,mask=features(model,r['obs'],r['ctx'],r['view'],variant)
            assert t==r['target'] and w==r['weight'] and gap==r['gap'] and region==r['region']
            assert ff==r['features'] and list(mask)==list(r['mask'])
        x,p,m=pack(records);assert torch.equal(x,b['x']) and torch.equal(p,b['p']) and torch.equal(m,b['mask'])
        assert b['t'].tolist()==[r['target'] for r in records];equal(b['w'],[r['weight'] for r in records])
        equal(b['oldlogp'],[r['logp'] for r in records]);assert b['action'].tolist()==[r['action_index'] for r in records]
        transition=read(OUT/f'transitions/{prefix}.json');fi={flow:j for j,flow in enumerate(transition['flowids'])}
        rr=torch.tensor([s['on_time_reward'] for s in transition['steps']],dtype=torch.float64)
        zz=torch.zeros_like(b['z']);yy=torch.zeros_like(b['y']);seen=set()
        for i,s in enumerate(transition['steps']):
            for cost in s['vector_costs']:
                assert s['action_tick']<=cost['release_tick']<=s['end_tick']
                key=cost['flow_id'],cost['release_tick'];assert key not in seen;seen.add(key)
                j=fi[cost['flow_id']];zz[i,j]+=float(F(cost['average_channel']))
                if cost['time_channel_mask']:yy[i,j]+=float(F(cost['time_normalized']))
        equal(rr,b['rewards']);equal(zz,b['z']);equal(yy,b['y'])
        signal=rr-z.config['reward_average_cost_weight']*zz.mean(1)
        if b['time'].any():signal-=z.config['reward_time_cost_weight']*yy[:,b['time']].mean(1)
        with torch.no_grad():values=z.value(b['x'],b['p'])
        equal(values,b['oldv']);equal(signal,b['signal'])
        unnormalized=torch.zeros_like(signal);carry=signal[-1]*0
        for i in range(len(signal)-1,-1,-1):
            nxt=values[i+1] if i+1<len(signal) else values[i]*0
            carry=signal[i]+z.config['gamma']*nxt-values[i]+z.config['gamma']*z.config['gae_lambda']*carry
            unnormalized[i]=carry
        equal(unnormalized+values,b['targetv'])
        adv=(unnormalized-unnormalized.mean())/max(float(unnormalized.std(unbiased=False)),1e-8);equal(adv,b['adv'])
    losses=independent_objective(z,b,variant,z.config,row['lambda_guide']);params=tuple(z.policy.parameters())
    for key,loss in losses.items():
        g=torch.cat([p.detach().flatten() for p in torch.autograd.grad(loss,params,retain_graph=True)])
        equal(g,b[f'g_{key}']);assert abs(float(loss.detach())-row['finite_objective_before'][key])<atol+rtol*abs(float(loss.detach()))
    theta,m,v=[],[],[]
    for p in params:
        state=z.opt.state.get(p,{})
        theta.append(p.detach().flatten());m.append(state.get('exp_avg',torch.zeros_like(p)).flatten());v.append(state.get('exp_avg_sq',torch.zeros_like(p)).flatten())
    theta,m,v=map(torch.cat,(theta,m,v));equal(theta,b['theta_before']);equal(m,b['moment_m_before']);equal(v,b['moment_v_before'])
    group=z.opt.param_groups[0];b1,b2=group['betas'];step=z.optimizer_steps+1
    g=b['g_total']*min(1.,z.config['max_grad_norm']/(float(b['g_total'].norm())+1e-6))
    nm=b1*m+(1-b1)*g;nv=b2*v+(1-b2)*g.square()
    delta=-group['lr']*(nm/(1-b1**step))/(torch.sqrt(nv/(1-b2**step))+group['eps'])
    equal(nm,b['moment_m_predicted']);equal(nv,b['moment_v_predicted']);equal(delta,b['delta_predicted'])
    with torch.no_grad():
        finite=independent_objective(z,b,variant,z.config,row['lambda_guide'],theta+delta)
        for key,value in finite.items():assert abs(float(value)-row['finite_objective_after'][key])<atol+rtol*abs(float(value))
        named={};offset=0
        for name,p in z.policy.named_parameters():
            named[name]=(theta+delta)[offset:offset+p.numel()].view_as(p);offset+=p.numel()
        before=z.policy(dx,dp,dm);after=torch.func.functional_call(z.policy,named,(dx,dp,dm))
        equal(before,b['logits_before']);equal(after,b['logits_after'])
        # For discrete actions use the stored original-arithmetic delta. Mathematically
        # equivalent Adam evaluation can differ by a final ULP, which is not a tie tolerance.
        named={};offset=0
        for name,p in z.policy.named_parameters():
            named[name]=(theta+b['delta_predicted'])[offset:offset+p.numel()].view_as(p);offset+=p.numel()
        exact_after=torch.func.functional_call(z.policy,named,(dx,dp,dm))
    assert independent_behavior(before.numpy(),exact_after.numpy(),meta)==row['behavior']
    assert memory==memory_hash(z,torch) and all(p.grad is None for p in params)
    return dict(cell=prefix,passed=True,original_target_gradient_recomputed=True,public_teacher_rows_checked=2560 if variant!='B5' else 0,
                historical_finite_delta_observed=False,optimizer_step_calls=0)


def report(rows):
    lines=['# 原训练边界首批归因结果','',
        '完成18个原保存边界的首批目标恢复，12条原自身轨迹重建；optimizer.step与Learner.update均为0。',
        '只覆盖更新1/121（均为normal）；不能外推全部2160次原更新、joint/stress训练或闭环增益。',
        'delta由恢复目标和保存moment推导，不是历史保存的逐batch后参数；有限变化为原步长临时functional探针。','',
        '|方法|seed|原更新|PPO局部变化|加权指导局部变化|完整目标有限变化|静态动作变化|regret恶化/改善|',
        '|---|---:|---:|---:|---:|---:|---:|---|']
    for r in rows:
        q=r['behavior']['all'];f=r['first_order_changes']
        lines.append(f"|{r['variant']}|{r['seed']}|{r['original_update']}|{f['PPO']:.6g}|{f['weighted_guide']:.6g}|{r['finite_objective_after']['total']-r['finite_objective_before']['total']:.6g}|{q['changed']}|{q['regret_increased']}/{q['regret_decreased']}|")
    lines+=['','负局部/有限目标变化表示该固定输入目标下降；不等于SLA改善。梯度对实际算子方向的对齐不是PPO净因果贡献。',
            'BC/B6均无PPO回报，必须保留其相同或不同现象；同teacher数据但原指导系数及参数位置不同。',
            '原裁剪全部未激活；本轮没有调整裁剪、系数、采样、步长或训练预算。其余2142更新的更新前参数与完整自身目标仍未恢复。',
            '原No-Go、收益false、G8_original=false及G8_claims_closure=true保持。没有新checkpoint、V3、8C-5或认证开发读取。']
    p=OUT/'RESULTS.md'
    with p.open('x',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')


def verify():
    e=read(OUT/'evidence_manifest.json');bad=[n for n,h in e['files'].items() if sha(REPO/n)!=h]+integrity();assert not bad,bad
    r=read(OUT/'review.json');c=read(OUT/'completion.json');assert r['passed'] and c['complete'] and c['policy_updates']==0
    print(dict(read_only=True,cells=18,independent_review_passed=True,original_G8=False,optimizer_step_calls=0,mismatches=[]))


def main():
    if '--verify' in sys.argv:verify();return
    if (OUT/'review.json').exists():raise FileExistsError('Review already exists')
    assert not integrity();c=read(CONFIG);begin=time.monotonic()
    from rl_training.stage8c4n_learning import torch
    torch.set_num_threads(c['threads']);meta=[]
    for sid in read(REPO/c['source_config'])['train']:
        meta.extend(read(ROOT/f'artifacts/innovation_behavior_risk/metadata/{sid.split("/")[-1]}.json')['rows'])
    rows=[];checks=[]
    for v in c['variants']:
        for seed in c['seeds']:
            for cp in c['checkpoints']:
                assert time.monotonic()-begin<c['review_seconds']
                row=read(OUT/f'cells/{v}_seed{seed}_cp{cp}.json')
                checks.append(review_cell(row,meta,c));rows.append(row);print('reviewed',checks[-1]['cell'],flush=True)
    assert len(rows)==18 and not integrity()
    write('review.json',dict(passed=True,cells=checks,elapsed_seconds=time.monotonic()-begin,independent_objective_and_behavior_implementation=True,
                             complete_historical_attribution=False,optimizer_step_calls=0))
    write('completion.json',dict(complete=True,cells=18,reconstructed_trajectories=12,reconstructed_decisions=30720,
        original_updates_partially_restored=[1,121],unrestored_updates=2142,policy_updates=0,optimizer_step_calls=0,
        checkpoint_saves=0,certification_numeric_reads=0,original_G8=False,G8_claims_closure=True,
        full_historical_failure_cause_proved=False))
    report(rows)
    files={p.relative_to(REPO).as_posix():sha(p) for p in OUT.rglob('*') if p.is_file()}
    write('evidence_manifest.json',dict(files=files,complete_historical_attribution=False,original_G8=False))
    verify()


if __name__=='__main__':main()
