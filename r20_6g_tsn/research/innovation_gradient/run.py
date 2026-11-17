"""Frozen directional derivatives; deliberately no optimizer or environment calls."""
from itertools import combinations
from math import log
from .common import *


def dataset_gradient(policy, rows, c, torch, pack, ce):
    params=tuple(policy.parameters())
    g=torch.zeros(sum(p.numel() for p in params),dtype=torch.float64); loss_sum=0.
    for start in range(0,len(rows),c['batch_size']):
        sub=rows[start:start+c['batch_size']];x,p,m=pack(sub)
        t=torch.tensor([r['target'] for r in sub]);w=torch.tensor([r['weight'] for r in sub],dtype=torch.float64)
        loss=ce(policy(x,p,m),t,w)*len(sub)/len(rows)
        g+=flatgrad(loss,params,torch);loss_sum+=float(loss.detach())
    return loss_sum,g


def evaluate(variant, seed, data, roots, choices, c):
    from rl_training.stage8c4n_learning import torch, Learner, pack, ce
    from r20_6g_tsn.research.innovation_symmetry.common import greedy
    learner=Learner.load(ROOT/f'artifacts/stage8c4n/{variant}/seed{seed}/checkpoint{c["checkpoint"]}.pt')
    before=memory_hash(learner,torch);policy=learner.policy;params=tuple(policy.parameters())
    loss,gd=dataset_gradient(policy,data['demos'],c,torch,pack,ce)
    per={sid:dataset_gradient(policy,data['perconfig'][sid],c,torch,pack,ce) for sid in c['train_configs']}
    residual=float((gd-sum(v[1] for v in per.values())/3).abs().max())
    assert residual<c['numeric_identity_tolerance']
    rows=[]
    for root in roots:
        row=data['perconfig'][root['config']][root['record_index']]
        assert row['features']==root['feature_rows'] and list(row['mask'])==root['mask'] and row['target']==root['target']
        assert row['weight']==1., 'all original static E1 weights were 1; do not change weights'
        x,p,m=pack([row]);logits=policy(x,p,m);t=root['target']
        winners=(logits[0]==logits[0].max()).nonzero().flatten().tolist()
        selected=greedy(winners,root['actions'],root['candidate_deadlines'])
        old=choices[root['root'],variant,seed]
        assert selected==old['selected'] and winners==old['winner_indices']
        prob=float(logits.softmax(-1)[0,t].detach())
        assert abs(prob-old['teacher_probability'])<c['numeric_identity_tolerance']
        point=ce(logits,torch.tensor([t]),torch.tensor([row['weight']],dtype=torch.float64))
        gs=flatgrad(point,params,torch,True)
        margin=logits[0,t]-logits[0,selected]
        gm=flatgrad(margin,params,torch,True)
        # Verify the post-E2 analytic claim on every actual frozen root/model.
        class_loss=-torch.logsumexp(logits.log_softmax(-1)[0,root['peers']],0)*row['weight']
        class_grad=flatgrad(class_loss,params,torch)
        identity=float((gs-class_grad).abs().max())
        offset=abs(float((point-class_loss).detach())-row['weight']*log(len(root['peers'])))
        assert identity<c['numeric_identity_tolerance'] and offset<c['numeric_identity_tolerance']
        dirs={sid:-float(g.dot(gm)) for sid,(_,g) in per.items()}
        direction=-float(gd.dot(gm));decomp=abs(direction-sum(dirs.values())/3)
        assert decomp<c['numeric_identity_tolerance']
        rows.append(dict(root=root['root'],config=root['config'],target=t,selected=selected,
            teacher_probability=prob,margin=float(margin.detach()),own_CE=float(point.detach()),
            own_gradient_norm=float(gs.norm()),margin_gradient_norm=float(gm.norm()),
            global_direction=direction,configuration_directions=dirs,self_direction=-float(gs.dot(gm)),
            own_global_dot=float(gs.dot(gd)),own_global_cosine=cosine(gs,gd),
            direction_decomposition_residual=decomp,class_gradient_residual=identity,class_loss_offset_residual=offset))
    assert before==memory_hash(learner,torch) and all(p.grad is None for p in params)
    return dict(variant=variant,seed=seed,checkpoint=c['checkpoint'],static_CE=loss,global_gradient_norm=float(gd.norm()),
        configuration_losses={sid:v[0] for sid,v in per.items()},configuration_gradient_norms={sid:float(v[1].norm()) for sid,v in per.items()},
        configuration_gradient_cosines={a+' | '+b:cosine(per[a][1],per[b][1]) for a,b in combinations(c['train_configs'],2)},
        gradient_decomposition_residual=residual,global_gradient=gd.tolist(),configuration_gradients={sid:v[1].tolist() for sid,v in per.items()},
        memory_hash_before=before,memory_hash_after=memory_hash(learner,torch),grad_buffers_untouched=True,
        rows=rows,summary=aggregate(rows,c))


def report(c, cells):
    lines=['# E3：冻结监督梯度方向诊断结果','',
        '诊断已完成；未更新参数、未运行环境、未读取认证数据。历史No-Go与G8=false保留。','',
        '方向表示负静态teacher CE梯度对正确logit margin的一阶影响，正数为有利，负数为不利。每模型固定72个类外错误，另2个正确控制。','',
        '|方法|seed|静态CE梯度范数|总体方向 正/负/近零|自身CE方向 正/负/近零|总体方向范围|',
        '|---|---:|---:|---|---|---|']
    for q in cells:
        s=q['summary']
        def count(k):return '/'.join(str(s[k].get(t,0)) for t in ('positive','negative','near_zero'))
        lines.append(f"|{q['variant']}|{q['seed']}|{q['global_gradient_norm']:.8g}|{count('global_direction_counts')}|{count('self_direction_counts')}|{s['global_direction_range']}|")
    lines+=['','## 配置分解','', '|方法|seed|normal方向 正/负/近零|joint方向 正/负/近零|stress方向 正/负/近零|','|---|---:|---|---|---|']
    for q in cells:
        parts=['/'.join(str(q['summary']['configuration_direction_counts'][sid].get(t,0)) for t in ('positive','negative','near_zero')) for sid in c['train_configs']]
        lines.append(f"|{q['variant']}|{q['seed']}|"+'|'.join(parts)+'|')
    lines+=['','全部9模型的原74根状态和实际动作恢复；2条正确控制的固定teacher对自身margin和全部方向均为0。总体梯度与三配置等权平均、方向分解、E1梯度范数、同特征集合CE解析恒等式均已核查。详细逐状态结果和配置梯度余弦保存在cells目录。','',
        '## 推理边界','',
        '局部margin方向与CE梯度余弦回答不同问题，不能把其中一个的符号替换为另一个。跨配置分解只定位静态teacher监督项；B4还含PPO及自身轨迹teacher项，B6还含自身轨迹teacher项。未复原这些梯度或Adam动量，不证明实际更新方向或PPO冲突。',
        '无穷小方向不证明追加训练能够完成纠正；该74根状态来自teacher轨迹定向子集，不能外推部署错误率、SLA代价、样本效率或RL必要性。集合CE恒等式仅适用于完全相同候选特征集合，未提出新训练loss。','',
        '本轮新增证据只用于选择下一项可证伪的实验问题，不是创新验收或性能Go。不创建V3，不进入8C-5。']
    p=OUT/'RESULTS.md'
    if p.exists():raise FileExistsError(p)
    p.write_text('\n'.join(lines)+'\n',encoding='utf-8')


def main():
    freeze()
    from .test_design import checks
    write('design_tests.json',checks())
    from rl_training.stage8c4n_learning import torch
    c=read(CONFIG);torch.set_num_threads(c['threads'])
    data=torch.load(REPO/c['dataset'],map_location='cpu',weights_only=False)
    assert len(data['demos'])==c['expected_teacher_rows'] and list(data['perconfig'])==c['train_configs']
    assert all(len(rows)==2560 for rows in data['perconfig'].values())
    assert data['demos']==sum((data['perconfig'][sid] for sid in c['train_configs']),[])
    roots,choices=load_roots(c);cells=[]
    for v in c['variants']:
        for s in c['seeds']:
            q=evaluate(v,s,data,roots,choices,c);write(f'cells/{v}_seed{s}.json',q);cells.append(q)
            print(v,s,q['summary']['global_direction_counts'],flush=True)
    assert not integrity()
    write('analysis.json',dict(cells=[{k:v for k,v in q.items() if k not in ('rows','global_gradient','configuration_gradients')} for q in cells]))
    report(c,cells)
    write('completion.json',dict(complete=True,cells=len(cells),root_cells=len(cells)*len(roots),teacher_rows=len(data['demos']),
        policy_updates=0,environment_steps=0,held_out_reads=0,memory_hashes_unchanged=True,input_mismatches=[],G8=False,original_No_Go_unchanged=True))


if __name__=='__main__':main()
