from pathlib import Path
from time import monotonic
import numpy as np
import torch
from ..g8_three_arm_mvp_v1.core import BASE, ROOT, read, write, sha, parameter_hash, run
from ..g8_three_arm_mvp_v1.run import verify, seal
from ..g8_three_arm_mvp_review_v1.run import independent, KEYS
from ..g8_three_arm_mvp_v2.run import scenario
from ..g8_bc_reward_contrast_v1.core import Learner, CONFIG, BC

OUT = BASE / 'artifacts/g8_bc_reward_recheck_v1'
PARENT = BASE / 'artifacts/g8_bc_reward_contrast_review_v1'
TRIAL = BASE / 'artifacts/g8_bc_reward_contrast_v1'


def main():
    assert not OUT.exists()
    parent = read(PARENT / 'delivery_manifest.json')
    verify(parent['bindings'])
    frozen = dict(parent['bindings'])
    for p in (PARENT / 'delivery_manifest.json', Path(__file__), Path(__file__).with_name('__init__.py')):
        frozen[p.relative_to(ROOT).as_posix()] = sha(p)
    models = dict(BC=BC, aligned50=TRIAL / 'aligned/checkpoint50.pt', aligned100=TRIAL / 'aligned/checkpoint100.pt')
    write(OUT / 'entry.json', dict(bindings=frozen, registered_tapes=100,
        registered_models={k: sha(p) for k,p in models.items()},
        phase='bc_reward_contrast_recheck', new_training=False, new_teacher_queries=0,
        checkpoint_selection=False, scientific_scope='new development recheck, not formal calibration or confirmation',
        interpretation='paired descriptive effects for fixed trained policies; no cross-policy-seed stability claim'))
    begin = monotonic()
    try:
        c = read(CONFIG)
        tapes = [scenario(c, 'bc_reward_contrast_recheck', i) for i in range(100)]
        write(OUT / 'development_tapes.json', tapes)
        rows, means = {}, {}
        for name, path in models.items():
            learner = Learner('aligned', c)
            checkpoint = torch.load(path, map_location='cpu', weights_only=True)
            learner.policy.load_state_dict(checkpoint['policy'])
            anchor = parameter_hash(learner.policy)
            rows[name] = []
            for i,tape in enumerate(tapes):
                if monotonic() - begin > 600:
                    raise TimeoutError('fixed no-training recheck wall limit')
                _, _, trace = run(tape, learner, greedy=True)
                values, _ = independent(trace)
                values['business_J'] = values['average_excess'] + values['time_excess']
                assert trace['exact_O_calls'] == 0 and learner.policy_steps == 0
                write(OUT / name / f'tape{i}.json', trace)
                rows[name].append(values)
                if (i+1) % 25 == 0:
                    print(dict(model=name,tapes=i+1,seconds=monotonic()-begin),flush=True)
            assert parameter_hash(learner.policy) == anchor
            means[name] = {k: float(np.mean([r[k] for r in rows[name]])) for k in (*KEYS,'business_J')}
        paired = {}
        for left,right in (('aligned50','BC'),('aligned100','BC'),('aligned100','aligned50')):
            paired[left+'_minus_'+right] = {}
            for k in (*KEYS,'business_J'):
                ds = [a[k]-b[k] for a,b in zip(rows[left],rows[right])]
                paired[left+'_minus_'+right][k] = dict(mean=float(np.mean(ds)),
                    min=min(ds),max=max(ds),positive=sum(d>1e-14 for d in ds),
                    negative=sum(d < -1e-14 for d in ds),equal=sum(abs(d)<=1e-14 for d in ds))
        answer = dict(means=means, paired=paired, tapes=100, environment_replays=300,
            new_training=False,new_teacher_queries=0,all_policy_weights_unchanged=True,
            new_development_phase=True, independent_calibration_or_confirmation=False,
            G8_original=False,seconds=monotonic()-begin)
        write(OUT/'analysis.json',answer)
        write(OUT/'decision.json',dict(execution_passed=True,
            early_business_direction_repeated=means['aligned50']['business_J']<means['BC']['business_J'],
            final_business_direction_repeated=means['aligned100']['business_J']<means['BC']['business_J'],
            RL_necessity_certified=False,G8_original=False))
        table='\n'.join(f"|{name}|{v['on_time_ratio']*100:.4f}%|{v['average_excess']*100:.4f}%|"
            f"{v['worst_flow_miss']*100:.4f}%|{v['time_excess']*100:.4f}%|{v['satisfied_ratio']*100:.2f}%|"
            for name,v in means.items())
        report=f'''# 已有政策的新开发轨迹复核

预先固定BC、aligned50、aligned100三个既有权重和100条新phase开发轨迹，仅评价，不训练、不调用教师、不改业务、不挑选新checkpoint。完整300次环境执行，所有政策权重保持。不同无线结果用于检查原10条开发评价上小幅改善的可重复性；不充当正式独立校准/确认或跨训练种子稳定证明。

|权重|按时率↑|平均正SLA超额↓|最差流失期率↓|时间超额↓|合同满足比例↑|
|---|---:|---:|---:|---:|---:|
{table}

50−BC配对差：{paired['aligned50_minus_BC']}。

100−BC配对差：{paired['aligned100_minus_BC']}。

本结果在策略和预算冻结后取得。J仍为平均正超额+时间超额，下降不代表所有主要指标改善。若新轨迹方向不重复，应降低此前中期改善的证据权重；若重复，也只支持此固定政策/业务的有限方向，需要等预算继续BC、独立校准和学习种子复核后才谈RL独立方法贡献。不能用本次评价重新挑选最好checkpoint然后称原G8通过。

全部数据及配对计数位于analysis.json。执行{answer['seconds']:.3f}秒，原G8仍false。
'''
        (OUT/'RESULTS.md').write_text(report,encoding='utf-8')
        print(dict(means=means,paired=paired,seconds=answer['seconds']),flush=True)
    except BaseException as exc:
        write(OUT/'failure.json',dict(error=repr(exc)));raise
    finally:
        seal(OUT,frozen)


if __name__ == '__main__':
    torch.set_num_threads(1)
    main()
