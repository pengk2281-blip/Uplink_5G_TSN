from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ..g8_three_arm_mvp_v1.core import BASE,ROOT,read,write,sha,parameter_hash
from ..g8_three_arm_mvp_v1.run import verify,seal
from ..g8_three_arm_value_v1.core import Learner
from ..g8_three_arm_value_v1.run import fit
from ..g8_bc_continuation_v1.run import paired
from ..g8_legal_choice_review_v1.run import from_packets
from ..g8_three_arm_mvp_review_v1.run import KEYS
from ..g8_three_arm_value_v1_1.core import OLD,PRE

SOURCE=BASE/'artifacts/g8_three_arm_value_v1_1'
OUT=BASE/'artifacts/g8_three_arm_value_review_v1_1'


def load_data(path):
    with np.load(path,allow_pickle=False) as npz:
        return dict(data={k:torch.from_numpy(npz[k]) for k in npz.files if k!='target'},
            target=torch.from_numpy(npz['target']))


def values(trace):
    exact=from_packets(trace['packet_outcomes'],trace['metrics'])
    return {k:float(exact[k]) for k in (*KEYS,'business_J')}


def main():
    assert not OUT.exists()
    parent=read(SOURCE/'delivery_manifest.json');verify(parent['bindings'])
    frozen=dict(parent['bindings'])
    for p in (SOURCE/'delivery_manifest.json',*sorted(Path(__file__).parent.glob('*.py'))):
        frozen[p.relative_to(ROOT).as_posix()]=sha(p)
    write(OUT/'entry.json',dict(bindings=frozen,new_training=False,new_teacher_queries=0,
        new_environment_executions=0,policy_seed_unit=True,retrospective_checkpoint_selection=False))
    try:
        answer=read(SOURCE/'analysis.json');config=read(SOURCE/'entry.json')['config']
        pretest=read(SOURCE/'pre_test_freeze.json');assert pretest['all_training_completed']
        assert read(PRE/'decision.json')['passed'] and read(PRE/'decision.json')['fifteen_source_updates_identical']
        inherited_files=0
        for seed,arm in ((42,'A'),(42,'B'),(42,'C'),(43,'A')):
            origin=OLD/f'seed{seed}'/arm;target=SOURCE/f'seed{seed}'/arm
            for p in origin.rglob('*'):
                if p.is_file():assert sha(p)==sha(target/p.relative_to(origin));inherited_files+=1
        for ep in range(1,66):
            for relative in (f'seed43/B/training/episode{ep}.json',f'seed43/B_states/episode{ep}.npz'):
                assert sha(OLD/relative)==sha(SOURCE/relative);inherited_files+=1
        assert read(SOURCE/'partition_check.json')['all_contents_disjoint']
        seeds=config['seeds'];test=read(SOURCE/'heldout_test_tapes.json')
        actor_updates=critic_updates=state_count=training_traces=curve_traces=test_traces=0
        rows={};curves={};flow_totals={};fits={};held=load_data(SOURCE/'heldout_teacher_states.npz')
        exposure=dict(states_with_Z=0,states_with_Y=0,cross_flow_states=0,cross_flow_with_debt=0)
        tail_updates=0
        for seed in seeds:
            c=dict(config,seed=seed);initial={};critic_initial={};curves[str(seed)]={};b_state=[];target=[]
            for arm in ('A','B','C'):
                root=SOURCE/f'seed{seed}'/arm
                l=Learner(arm,c);zero=torch.load(root/'checkpoint0.pt',map_location='cpu',weights_only=True)
                l.policy.load_state_dict(zero['policy']);previous=parameter_hash(l.policy);initial[arm]=previous
                assert sum(p.numel() for p in l.policy.parameters())==4529 and l.policy.mode=='public_table'
                assert zero['policy_steps']==0 and not zero['optimizer']['state']
                assert all(torch.count_nonzero(v)==0 for k,v in zero['policy'].items() if k.startswith('head.4.'))
                if arm!='C':
                    l.value.load_state_dict(zero['value']);critic_initial[arm]=parameter_hash(l.value)
                    assert sum(p.numel() for p in l.value.parameters())==3665
                for ep in range(1,101):
                    record=read(root/'training'/f'episode{ep}.json');u=record['update']
                    assert u['before']==previous and u['after']!=previous;previous=u['after']
                    assert u['policy_steps']==4*ep and u['value_steps']==(0 if arm=='C' else 4*ep)
                    assert u['teacher_used']==(arm=='C') and u['reward_used']==(arm!='C')
                    if arm=='C':
                        assert record['B_state_episode']==ep and record['selected_start']==(ep-1)*128
                        assert record['selected_stop']==ep*128 and record['new_environment_decisions']==0
                        assert u['teacher_exposures']==ep*256
                    else:
                        trace=record['trajectory'];v=values(trace);training_traces+=1
                        assert trace['exact_O_calls']==0
                        assert abs(u['signal_diagnostics']['terminal_business_J']-v['business_J'])<1e-14
                        if trace['metrics']['accounting_tick']!=config['accounting_horizon_ticks']:
                            tail_updates+=1
                            assert u['signal_diagnostics']['terminal_tail_correction']
                            assert u['signal_diagnostics']['actual_terminal_horizon']==trace['metrics']['accounting_tick']
                        if arm=='B':
                            data=load_data(SOURCE/f'seed{seed}'/'B_states'/f'episode{ep}.npz')
                            assert len(data['target'])==128
                            assert data['data']['mask'][torch.arange(128),data['target']].all()
                            b_state.append(data['data']);target.append(data['target']);state_count+=128
                            z=data['data']['flow_base'][:,:,7].ne(0).any(-1)
                            y=data['data']['flow_base'][:,:,8].ne(0).any(-1)
                            cross=torch.tensor([len(set(row[row>=0].tolist()))>1 for row in data['data']['candidate_flow']])
                            exposure['states_with_Z']+=int(z.sum());exposure['states_with_Y']+=int(y.sum())
                            exposure['cross_flow_states']+=int(cross.sum());exposure['cross_flow_with_debt']+=int((cross&(z|y)).sum())
                    if ep in config['checkpoints']:
                        checkpoint=torch.load(root/f'checkpoint{ep}.pt',map_location='cpu',weights_only=True)
                        l.policy.load_state_dict(checkpoint['policy']);assert parameter_hash(l.policy)==previous
                        assert checkpoint['policy_steps']==ep*4 and all(float(s['step'])==ep*4 for s in checkpoint['optimizer']['state'].values())
                        if arm=='C':
                            b=torch.load(SOURCE/f'seed{seed}'/'B'/f'checkpoint{ep}.pt',map_location='cpu',weights_only=True)
                            assert torch.equal(b['rng'],checkpoint['rng'])
                actor_updates+=400;critic_updates+=0 if arm=='C' else 400
                assert parameter_hash(l.policy)==pretest['final_policies'][f'{seed}/{arm}']['policy_hash']
                assert sha(root/'checkpoint100.pt')==pretest['final_policies'][f'{seed}/{arm}']['checkpoint_hash']
                curves[str(seed)][arm]=[]
                for ep in (0,50,100):
                    vv=[]
                    for i in range(10):
                        trace=read(root/f'curve{ep}'/f'tape{i}.json');vv.append(values(trace));curve_traces+=1
                        assert trace['exact_O_calls']==0
                    source_curve=next(x for x in answer['curve_values'][str(seed)][arm] if x['episode']==ep)['values']
                    assert all(all(abs(a[k]-b[k])<1e-14 for k in a) for a,b in zip(vv,source_curve))
                    curves[str(seed)][arm].append({k:float(np.mean([v[k] for v in vv])) for k in vv[0]})
                if arm=='C':
                    demos=dict(data={k:torch.cat([d[k] for d in b_state]) for k in b_state[0]},target=torch.cat(target))
                    fits[str(seed)]=dict(training_B_states=fit(l,demos),heldout_teacher_states=fit(l,held))
                    assert fits[str(seed)]==answer['C_teacher_fit'][str(seed)]
            assert len(set(initial.values()))==1 and len(set(critic_initial.values()))==1
        assert actor_updates==3600 and critic_updates==2400 and state_count==38400
        assert tail_updates==answer['terminal_tail_updates']
        names=[f'{s}/{a}' for s in seeds for a in ('A','B','C')]+['initial','teacher']
        for name in names:
            vv=[];flows={f:dict(N=0,M=0,U_ticks=0) for f in ('A0','A1','B0','B1')}
            for i,tape in enumerate(test):
                trace=read(SOURCE/'test'/name/f'tape{i}.json')
                assert trace['scenario_id']==tape['id'] and trace['exact_O_calls']==(128 if name=='teacher' else 0)
                vv.append(values(trace));test_traces+=1
                for f in trace['metrics']['flows']:
                    for k in flows[f['flow']]:flows[f['flow']][k]+=f[k]
            rows[name]=vv;flow_totals[name]=flows
            for k in vv[0]:assert abs(float(np.mean([v[k] for v in vv]))-answer['means'][name][k])<1e-14
        pairs={};directions={}
        for seed in seeds:
            pairs[str(seed)]={}
            for left,right in (('B','A'),('B','C'),('B','initial'),('C','initial')):
                right_name='initial' if right=='initial' else f'{seed}/{right}'
                key=f'{left}_minus_{right}'
                pp=paired(rows[f'{seed}/{left}'],rows[right_name]);pairs[str(seed)][key]=pp
                expected=answer['paired_by_seed'][str(seed)][key]
                for metric in pp:
                    for stat in pp[metric]:
                        a,b=pp[metric][stat],expected[metric][stat]
                        assert abs(a-b)<1e-14
        for pair in ('B_minus_A','B_minus_C','B_minus_initial','C_minus_initial'):
            effects=[pairs[str(s)][pair]['business_J']['mean'] for s in seeds]
            directions[pair]=dict(seed_effects=effects,mean=float(np.mean(effects)),
                better_seeds=sum(x < -1e-14 for x in effects),worse_seeds=sum(x>1e-14 for x in effects),equal_seeds=sum(abs(x)<=1e-14 for x in effects))
            old=answer['directions'][pair]
            assert abs(directions[pair]['mean']-old['mean'])<1e-14 and directions[pair]['better_seeds']==old['negative_seeds']
        write(OUT/'analysis.json',dict(passed=True,training_traces_checked=training_traces,curve_traces_checked=curve_traces,
            test_traces_checked=test_traces,B_C_matched_numerical_states=state_count,actor_updates_verified=actor_updates,
            critic_updates_verified=critic_updates,directions=directions,means=answer['means'],arm_means=answer['arm_means'],
            paired_by_seed=pairs,C_teacher_fit=fits,flow_totals=flow_totals,new_training=False,new_environment_executions=0,
            new_teacher_queries=0,B_training_signal_exposure=exposure,inherited_files_byte_verified=inherited_files,
            terminal_tail_updates_verified=tail_updates,G8_original=False))
        write(OUT/'decision.json',dict(read_only_review_passed=True,original_G8=False,
            explicit_VQ_direction_three_of_three=directions['B_minus_A']['better_seeds']==3,
            RL_over_BC_direction_three_of_three=directions['B_minus_C']['better_seeds']==3,
            RL_over_initial_direction_three_of_three=directions['B_minus_initial']['better_seeds']==3,
            universal_RL_necessity_certified=False))
        def meaning(d,label):
            if d['better_seeds']==3:return f'{label}的J在3/3训练种子更低，支持该固定负载、预算和表示下的一致方向；不等同统计显著性或普遍有效。'
            if d['better_seeds']==0:return f'{label}没有任何训练种子显示J更低，该比较未提供正向收益依据。'
            return f'{label}仅{d["better_seeds"]}/3种子J更低，方向不稳定，不能认证独立方法增量。'
        information=meaning(directions['B_minus_A'],'显式VQ相对无显式VQ')
        method=meaning(directions['B_minus_C'],'普通RL相对等状态BC')
        learning=meaning(directions['B_minus_initial'],'完整输入RL相对共同起点')
        mean=answer['arm_means']
        table='\n'.join(f"|{arm}|{mean[arm]['on_time_ratio']*100:.4f}%|{mean[arm]['average_excess']*100:.4f}%|"
            f"{mean[arm]['worst_flow_miss']*100:.4f}%|{mean[arm]['time_excess']*100:.4f}%|"
            f"{mean[arm]['business_J']*100:.4f}%|{mean[arm]['satisfied_ratio']*100:.2f}%|" for arm in ('A','B','C'))
        seeds_table='\n'.join(f"|{seed}|{answer['means'][f'{seed}/A']['business_J']*100:.6f}%|"
            f"{answer['means'][f'{seed}/B']['business_J']*100:.6f}%|{answer['means'][f'{seed}/C']['business_J']*100:.6f}%|"
            f"{directions['B_minus_A']['seed_effects'][i]*100:+.6f}|{directions['B_minus_C']['seed_effects'][i]*100:+.6f}|"
            for i,seed in enumerate(seeds))
        fit_table='\n'.join(f"|{s}|{fits[str(s)]['training_B_states']['accuracy']*100:.4f}%|"
            f"{fits[str(s)]['training_B_states']['cross_flow_accuracy']*100:.4f}%|"
            f"{fits[str(s)]['heldout_teacher_states']['accuracy']*100:.4f}%|"
            f"{fits[str(s)]['heldout_teacher_states']['cross_flow_accuracy']*100:.4f}%|" for s in seeds)
        baseline=answer['means']['initial'];teacher=answer['means']['teacher']
        report=f'''# 三臂研究价值验证与完整复核

**显式VQ的跨种子方向：{directions['B_minus_A']['better_seeds']}/3 J改善；RL相对等状态BC：{directions['B_minus_C']['better_seeds']}/3 J改善。原G8仍未通过。**

{information}

{method}

{learning}

## 最终留出评价

三个训练种子42/43/44，每臂100轮、400政策更新、25600样本曝光。所有9个最终政策先封存，随后才访问100条新外生测试轨迹；三个训练重复共用这100条轨迹。下表对每种子均值再平均，不把31200报文当31200个独立统计样本。

|臂|按时率↑|平均正SLA超额↓|最差流失期率↓|时间超额↓|业务J↓|合同满足比例↑|
|---|---:|---:|---:|---:|---:|---:|
{table}

|训练种子|A的J↓|B的J↓|C的J↓|B−A（百分点）|B−C（百分点）|
|---|---:|---:|---:|---:|---:|
{seeds_table}

共同未训练greedy起点：J={baseline['business_J']*100:.6f}%，按时率{baseline['on_time_ratio']*100:.4f}%，最差流{baseline['worst_flow_miss']*100:.4f}%，时间超额{baseline['time_excess']*100:.6f}%。固定H/O教师：J={teacher['business_J']*100:.6f}%，按时率{teacher['on_time_ratio']*100:.4f}%，最差流{teacher['worst_flow_miss']*100:.4f}%，时间超额{teacher['time_excess']*100:.6f}%。教师是有限规则，不是全局J最优策略。

J=平均正SLA超额+Class A时间超额。最差流先取每条轨迹内最大再取均值；J改善不能掩盖时间或最差流恶化。配对胜负和逐流N/M/U见analysis.json。

## 本轮回答了什么

A/B共享完整关系表示和已释放历史，唯一输入差别为显式Z/Y及其变换。A仍有N/M/U、EWMA、首个失期和最近及时交付等原始信息，可间接形成债务代理。这是显式VQ相对已有历史的增量检验，不是所有VQ/历史信息一起关闭，也不是关系表示消融；与旧原信息A的试验不可混成同一臂定义。

A/B使用完全相同的业务对齐PPO奖励和超参数。C使用B真实访问的12800个数值状态、同政策初值、同排列和400步，离线固定教师标注。B/C因此匹配状态与政策更新，监督信息与总算力不同；C每种子12800标签，B无教师损失，A/B各另400次critic更新。

38400个B训练状态中的实际信号暴露：非零Z {exposure['states_with_Z']}，非零Y {exposure['states_with_Y']}，跨流竞争 {exposure['cross_flow_states']}，跨流且有债务 {exposure['cross_flow_with_debt']}。这些数量帮助区分“显式债务存在但未形成收益”和“试验基本没有出现债务”，不直接证明信息独立性。

## BC是否学好教师

|种子|训练总体准确率|训练跨流选择准确率|留出教师状态总体准确率|留出教师跨流选择准确率|
|---|---:|---:|---:|---:|
{fit_table}

总体高准确率可能受单候选/idle状态影响，所以同时报告跨流选择。留出标签只作最终诊断，不进入训练或选点。如果C明显偏离教师表现，B>C不足以证明RL必要性；反之C不差于B，也仅说明这个固定负载和预算未显示RL额外优势。

## 验证与成本

预检证明A对Z/Y扰动不变、A/B其余字段逐位相同，政策和critic初值一致，规范化排序与旧完整关系模型前向最大差6.94e-18，三臂实际更新发生。正式38400个B/C状态、900份更新记录、全部检查点、600条RL训练、270条开发曲线和1100条测试的报文计数与可用性参考积分核验通过；3600次政策、2400次critic更新符合预算。所有B/C保存检查点的随机排列生成器一致。复核没有新增训练、教师或环境执行。

正式教师训练标签38400次、最终参考12800次，预检128标签及1次独立教师参考单列；学生O0、SLSQP0、无回滚或逐状态保护。全部数据仍研究筛查，不访问旧认证集；测试不用于挑检查点。后继运行{answer['seconds']:.3f}秒，原失败登记{answer['source_failed_trial_seconds']:.3f}秒、恢复预检{answer['recovery_preflight_seconds']:.3f}秒另计；恢复额外计算64次actor/critic更新，不计作新的400步预算。继承365条RL和100轮BC，仅新执行235条RL、200轮BC；标签继承21120、新增17280。分阶段成本：{answer['costs_seconds']}。

旧v1因真实64.125ms尾部触发固定64ms断言停止，旧失败保持。后继只在完整terminal结算使用实际分母，前缀仍用已知64ms；正常轨迹直接旧函数。15轮正常轨迹的动作、报文和全部更新逐位重放一致，{inherited_files}份继承文件字节核对，{tail_updates}次真实尾部更新的终点J与奖励恒等式复核通过。未截断物理尾部、改变UL机会或按结果调参数。

## 对研究价值的判断边界

只有3个训练种子、一个已验证容量的负载。三种子一致方向可支持有限投入依据，不证明普遍有效或统计显著性；单项加权收益也不证明连续安全。若显式VQ方向不稳，须降低对应信息增量主张；若RL不优于等状态BC，须降低独立RL方法贡献主张，不能继续堆护栏、加episode或挑中期最好点追求正号。

即使本轮某项向好，额外状态可识别性、独立校准及分析原创性仍待，不直接通过原G8。下一步应围绕本轮最关键的正向或负向比较决定保留/收敛主张，不新增无依据的负载、训练角色或论文承诺。
'''
        (OUT/'RESULTS.md').write_text(report,encoding='utf-8')
        fig,axes=plt.subplots(1,2,figsize=(10.4,4.1),constrained_layout=True)
        x=np.arange(len(seeds));width=.24
        for j,(arm,color) in enumerate((('A','#7b8794'),('B','#2176ae'),('C','#ed9c32'))):
            axes[0].bar(x+(j-1)*width,[answer['means'][f'{s}/{arm}']['business_J']*100 for s in seeds],width,label=arm,color=color)
            yy=np.mean([[v['business_J']*100 for v in curves[str(s)][arm]] for s in seeds],axis=0)
            axes[1].plot([0,50,100],yy,'o-',label=arm,color=color)
        axes[0].axhline(baseline['business_J']*100,color='#333333',linestyle='--',label='Initial EDF tie')
        axes[0].axhline(teacher['business_J']*100,color='#3b9560',linestyle=':',label='Fixed teacher')
        axes[0].set_xticks(x,seeds);axes[0].set_xlabel('Learning seed');axes[0].set_ylabel('Held-out business J (%)')
        axes[0].set_title('Frozen final policies, 100 paired tapes');axes[0].legend(fontsize=8)
        axes[1].set_xlabel('Training episodes');axes[1].set_ylabel('Development-curve business J (%)')
        axes[1].set_title('Same 100-episode endpoint; no best-point selection');axes[1].legend(fontsize=8)
        for ax in axes:ax.grid(axis='y',alpha=.2);ax.set_ylim(bottom=0)
        fig.savefig(OUT/'three_arm_value.png',dpi=180);plt.close(fig)
        print(dict(review_passed=True,directions=directions,arm_means=mean,baseline=baseline,teacher=teacher,C_fit=fits),flush=True)
    except BaseException as exc:
        write(OUT/'failure.json',dict(error=repr(exc)));raise
    finally:seal(OUT,frozen)


if __name__=='__main__':
    torch.set_num_threads(1);main()
