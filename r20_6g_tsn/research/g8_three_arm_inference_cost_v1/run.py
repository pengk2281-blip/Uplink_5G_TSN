from pathlib import Path
from time import perf_counter_ns,monotonic
from unittest.mock import patch
import numpy as np
import torch
from ..g8_three_arm_mvp_v1 import core as engine
from ..g8_three_arm_mvp_v1.core import BASE,ROOT,read,write,sha,pack,parameter_hash
from ..g8_three_arm_mvp_v1.run import verify,seal
from ..g8_three_arm_value_v1.core import numerical,Learner
from ..g8_bc_continuation_v1.run import replay
from ..stage8c4h.runtime import rule_action
from ...structured_rl.optimized_opportunity import OptimizedJointOpportunity
from ...baselines.base_scheduler import choose

SOURCE=BASE/'artifacts/g8_three_arm_value_v1_1'
PARENT=BASE/'artifacts/g8_three_arm_value_review_v1_1'
OUT=BASE/'artifacts/g8_three_arm_inference_cost_v1'
PROTO=BASE/'docs/G8_THREE_ARM_INFERENCE_COST_V1_PROTOCOL.md'


def stats(values):
    a=np.asarray(values,dtype=np.float64)/1000
    return dict(calls=len(a),mean_us=float(a.mean()),median_us=float(np.median(a)),p95_us=float(np.quantile(a,.95)))


def main():
    assert not OUT.exists();parent=read(PARENT/'delivery_manifest.json');verify(parent['bindings'])
    frozen=dict(parent['bindings'])
    for p in (PARENT/'delivery_manifest.json',PROTO,*sorted(Path(__file__).parent.glob('*.py'))):frozen[p.relative_to(ROOT).as_posix()]=sha(p)
    write(OUT/'entry.json',dict(bindings=frozen,source_episodes=[1,50,100],indices=list(range(0,128,8)),
        warmup_rounds=3,measured_rounds=20,device='CPU',torch_threads=1,teacher_calls=1104,new_training=False,
        public_refresh_and_physics_excluded=True,complete_method_input_and_choice_included=True,G8_original=False))
    begin=monotonic()
    try:
        config=read(SOURCE/'entry.json')['config'];tapes=read(SOURCE/'development_tapes.json')['training']
        records=[];models={};anchors={}
        with patch.object(engine,'numerical',numerical):
            for ep in (1,50,100):
                old=read(SOURCE/'seed42/B/training'/f'episode{ep}.json')['trajectory']
                sim,rr,trace=replay(tapes[ep-1],old)
                write(OUT/'replays'/f'episode{ep}.json',trace)
                records.extend((sim.config,r,ep,i) for i,r in enumerate(rr) if i%8==0)
        assert len(records)==48
        for seed in (42,43,44):
            l=Learner('C',dict(config,seed=seed));l.policy.load_state_dict(torch.load(SOURCE/f'seed{seed}/C/checkpoint100.pt',map_location='cpu',weights_only=True)['policy'])
            models[f'C{seed}']=l;anchors[f'C{seed}']=parameter_hash(l.policy)
        model=records[0][0];calculator=OptimizedJointOpportunity(model);names=list(models)+['teacher'];raw=[]
        def action(name,model,r):
            obs,ctx=r['obs'],r['ctx']
            if name=='teacher':
                o=calculator.calculate(obs,ctx);a=rule_action('B4',obs,o,ctx)
            else:
                data,view=numerical(model,obs,ctx,'C');logits=models[name].policy(pack([data]))[0]
                cp={p.packet_id:p for p in ctx.candidates}
                winners=[j for j in range(len(view.actions)) if logits[j]==logits.max()]
                j=min(winners,key=lambda j:(cp[view.actions[j]].deadline_tick if view.actions[j]!='idle' else 10**30,view.actions[j]))
                a=view.actions[j]
            return choose(ctx,next((p for p in ctx.candidates if p.packet_id==a),None),name)
        with torch.no_grad():
            for state,(model,r,ep,index) in enumerate(records):
                expected={}
                for round in range(-3,20):
                    offset=(round+3+state)%4;order=names[offset:]+names[:offset]
                    for name in order:
                        start=perf_counter_ns();decision=action(name,model,r);elapsed=perf_counter_ns()-start
                        ids=decision.packet_ids;assert not ids or ids[0] in {p.packet_id for p in r['ctx'].candidates}
                        if name=='teacher':
                            a=ids[0] if ids else 'idle';assert r['view'].h_mask[r['view'].actions.index(a)]
                        if name in expected:assert ids==expected[name]
                        expected[name]=ids
                        if round>=0:raw.append(dict(state=state,episode=ep,index=index,candidates=len(r['ctx'].candidates),
                            round=round,method=name,ns=elapsed,selected=ids[0] if ids else 'idle'))
        assert len(raw)==48*20*4
        for name,l in models.items():assert parameter_hash(l.policy)==anchors[name] and l.policy_steps==0
        write(OUT/'raw_timing.json',raw)
        summary={}
        for group in ('all','zero','one','two_plus'):
            rr=[r for r in raw if group=='all' or (group=='zero' and r['candidates']==0) or
                (group=='one' and r['candidates']==1) or (group=='two_plus' and r['candidates']>=2)]
            if not rr:continue
            summary[group]={name:stats([r['ns'] for r in rr if r['method']==name]) for name in names}
        ratio={name:summary['all'][name]['mean_us']/summary['all']['teacher']['mean_us'] for name in models}
        write(OUT/'analysis.json',dict(passed=True,public_states=48,source_replays=3,teacher_cost_calls=1104,
            method_timed_calls=3840,summary=summary,C_over_teacher_mean_ratio=ratio,policy_weights_unchanged=True,
            new_training=False,new_training_labels=0,seconds=monotonic()-begin,G8_original=False))
        write(OUT/'decision.json',dict(execution_passed=True,all_C_faster_than_teacher=all(x<1 for x in ratio.values()),
            hardware_and_state_scope_only=True,hard_realtime_certified=False,G8_original=False))
        table='\n'.join(f"|{name}|{summary['all'][name]['mean_us']:.2f}|{summary['all'][name]['median_us']:.2f}|"
            f"{summary['all'][name]['p95_us']:.2f}|{ratio[name]:.3f}×|" for name in models)
        t=summary['all']['teacher'];table+=f"\n|固定教师|{t['mean_us']:.2f}|{t['median_us']:.2f}|{t['p95_us']:.2f}|1.000×|"
        meaning='本固定样本中全部C平均较快，但其业务J仍劣于教师；这是局部成本—性能取舍，不是全面优势。' if all(v<1 for v in ratio.values()) else '本固定样本没有显示全部C平均更快；不能用无在线O调用宣称部署成本优势。'
        text=f'''# 相同公开状态的推理成本核查

{meaning} 原G8仍未通过。

固定48状态，来自seed42/B第1/50/100训练轨迹，每8决策取1；3条原动作重放完全一致。单线程CPU，每状态3轮预热、20轮计时，四方法轮换顺序。共享不可变obs/ctx；C计入规范化编码、tensor准备、网络、greedy和Decision，教师计入直接O、B4和Decision；公共观察刷新、物理执行和日志不计。教师不执行部署不需要的神经编码。

|方法|均值，微秒|中位数，微秒|95分位，微秒|平均C/教师|
|---|---:|---:|---:|---:|
{table}

无训练、模型hash保持。1104次O仅为成本基准，不是新标签；3次状态恢复重放单列。原始3840次测量及0/1/2+候选分组见analysis.json/raw_timing.json。重复计时不是独立状态样本，不认证不同设备、全候选规模或硬实时上限。三臂业务结论保持；若无成本或泛化收益，学习器相对直接结构规则的独立部署主张应收敛。
'''
        (OUT/'RESULTS.md').write_text(text,encoding='utf-8')
        print(dict(summary=summary,ratios=ratio,seconds=monotonic()-begin),flush=True)
    except BaseException as exc:write(OUT/'failure.json',dict(error=repr(exc)));raise
    finally:seal(OUT,frozen)


if __name__=='__main__':
    torch.set_num_threads(1);main()
