"""Independent result arithmetic, causal feedback audit, and registered replays."""
from .core import plain
from collections import deque
from fractions import Fraction as F
from pathlib import Path
from time import monotonic
import numpy as np
from .core import BASE, ROOT, OUT as SOURCE, CONFIG, METHODS, read, write, sha, policies, parameter_hash, run_trial
from ..g8_three_arm_mvp_v1.run import verify, seal
from ..g8_legal_choice_review_v1.run import from_packets

OUT = BASE / 'artifacts/g8_drift_sensitivity_review_v1_2'
KEYS = ('on_time_ratio', 'average_excess', 'worst_flow_miss', 'time_excess', 'satisfied_ratio', 'business_J')


def trace_at(p, method, index):
    path = SOURCE / 'runs' / p.replace('/', '_') / method / f'tape{index}.json'
    tr = read(path)
    if 'reused_from' in tr:
        assert p == '1/10' and method == 'oracle'
        target = SOURCE / tr['reused_from']
        assert target.resolve().is_relative_to(SOURCE.resolve())
        assert sha(target) == tr['source_sha256']
        tr = read(target)
    return tr


def audit(trace, bundle, p, method, config):
    expected_p = F(p)
    values = {k: float(v) for k, v in from_packets(trace['packet_outcomes'], trace['metrics']).items()}
    attempts = trace['radio_attempts']
    assert len(attempts) == trace['metrics']['attempts']
    assert len({(a['packet_id'], a['number']) for a in attempts}) == len(attempts)
    for a in attempts:
        u = bundle['private_uniform64'][a['packet_id']][a['number']-1]
        threshold = 2**64 * expected_p.numerator // expected_p.denominator
        assert a['success'] == (u >= threshold)
        assert a['success'] == bundle['worlds'][p]['private_TB_outcomes'][a['packet_id']][a['number']-1]
        assert a['tx_start_tick'] <= a['tx_end_tick'] < a['decode_tick'] < a['feedback_tick']
    feedback = sorted((dict(packet_id=a['packet_id'], tick=a['feedback_tick'], attempt=a['number'],
                            success=a['success']) for a in attempts), key=lambda x: (x['tick'], x['packet_id']))
    assert trace['final_released_feedback'] == feedback
    seen = []; window = deque(maxlen=config['estimator']['window']); h_errors = 0
    for r in trace['actions']:
        available = [f for f in feedback if f['tick'] <= r['tick']]
        new = available[len(seen):]
        assert r['estimate']['new_feedback'] == new
        seen.extend(new); window.extend(not f['success'] for f in new)
        est = r['estimate']
        assert est['released'] == len(seen) and est['window_samples'] == len(window)
        assert est['window_failures'] == sum(window)
        estimate = F(config['estimator']['prior_failures']+sum(window), config['estimator']['prior_total']+len(window))
        assert estimate == F(est['numerator'], est['denominator'])
        model_p = F(r['model_probability']) if r['model_probability'] is not None else None
        assert model_p == (F(1, 10) if method == 'stale' or (p == '1/10' and method == 'oracle') else
                           expected_p if method == 'oracle' else estimate if method == 'adaptive' else None)
        assert r['action'] in r['actions']
        j = r['actions'].index(r['action']); h_errors += not r['H_legal'][j]
        if method in ('stale', 'oracle', 'adaptive', 'Z_H'):
            assert r['H_legal'][j]
        if 'shadow' in r:
            sh = r['shadow']
            assert method in ('stale', 'oracle') and sh['stale'] == r['action'] and sh['H_equal']
            assert F(sh['true_probability']) == expected_p
            assert sh['true_guidance_gap'] >= -1e-14 and sh['adaptive_true_guidance_gap'] >= -1e-14
            assert all(r['H_legal'][r['actions'].index(sh[m])] for m in ('oracle', 'adaptive'))
    assert trace['full_FLUSH'] and len(trace['actions']) == trace['decisions'] == 128
    if method in ('Z_H', 'C42', 'C43', 'C44'):
        assert trace['exact_O_calls'] == trace['shadow_O_calls'] == 0
    return values, h_errors


def deltas(a, b):
    result = {}
    for key in KEYS:
        d = [x[key]-y[key] for x, y in zip(a, b)]
        result[key] = dict(mean=sum(d)/len(d), min=min(d), max=max(d),
            positive=sum(x > 1e-14 for x in d), negative=sum(x < -1e-14 for x in d),
            equal=sum(abs(x) <= 1e-14 for x in d))
    return result


def main():
    assert not OUT.exists()
    frozen = dict(read(SOURCE / 'delivery_manifest.json')['bindings']); verify(frozen)
    for path in (SOURCE / 'delivery_manifest.json', BASE / 'artifacts/g8_drift_sensitivity_review_v1/delivery_manifest.json', BASE / 'artifacts/g8_drift_sensitivity_review_v1/failure.json', BASE / 'artifacts/g8_drift_sensitivity_review_v1_1/delivery_manifest.json', BASE / 'artifacts/g8_drift_sensitivity_review_v1_1/failure.json', Path(__file__)):
        frozen[path.relative_to(ROOT).as_posix()] = sha(path)
    config = read(CONFIG); begin = monotonic()
    write(OUT / 'entry.json', dict(bindings=frozen, replay_indices=config['replay_indices'],
        new_training=False, teacher_training_labels=0, diagnostic_replays=26, earlier_failed_review_extra_executions=1, earlier_failed_review_extra_O_calls=256, JSON_sequence_normalization_only=True, G8_original=False))
    try:
        answer = read(SOURCE / 'analysis.json'); bundles = read(SOURCE / 'private_tapes.json')
        rows = {p: {m: [] for m in METHODS} for p in config['probabilities']}
        h_errors = {}; checked = 0; attempts = released = actual = reuse = 0
        ss = {p: [] for p in config['probabilities']}
        ests = {p: [] for p in config['probabilities']}
        for bundle in bundles:
            for pid, uu in bundle['private_uniform64'].items():
                assert len(uu) == 2 and all(0 <= u < 2**64 for u in uu)
                a = bundle['worlds']['1/10']['private_TB_outcomes'][pid]
                b = bundle['worlds']['1/5']['private_TB_outcomes'][pid]
                assert all(not y or x for x, y in zip(a, b))
        for p in config['probabilities']:
            for m in METHODS:
                h_errors[f'{p}/{m}'] = 0
                for i, bundle in enumerate(bundles):
                    tr = trace_at(p, m, i)
                    v, err = audit(tr, bundle, p, m, config); rows[p][m].append(v)
                    h_errors[f'{p}/{m}'] += err; checked += 1
                    if m == 'oracle' and p == '1/10':
                        reuse += 1
                    else:
                        actual += 1; attempts += len(tr['radio_attempts'])
                        released += sum(len(r['estimate']['new_feedback']) for r in tr['actions'])
                    if m == 'stale':
                        ss[p].extend(r['shadow'] for r in tr['actions'])
                    if m == 'adaptive':
                        ests[p].append([float(F(r['estimate']['numerator'], r['estimate']['denominator'])) for r in tr['actions']])
                for key in KEYS:
                    calculated = sum(v[key] for v in rows[p][m])/len(rows[p][m])
                    assert abs(calculated-answer['means'][p][m][key]) < 1e-14
                for name, report in answer['paired'][p].items():
                    a, b = name.split('_minus_')
                    if not rows[p][a] or not rows[p][b]:
                        continue
                    calc = deltas(rows[p][a], rows[p][b])
                    for key in KEYS:
                        for field, value in calc[key].items():
                            assert abs(value-report[key][field]) < 1e-14
        for m in METHODS:
            calc = deltas(rows['1/5'][m], rows['1/10'][m])
            for key in KEYS:
                for field, value in calc[key].items():
                    assert abs(value-answer['shift_minus_baseline'][m][key][field]) < 1e-14
        for p in config['probabilities']:
            sh = answer['shadow'][p]; rr = ss[p]
            assert sh['states'] == len(rr) == 5120
            assert sh['oracle_action_changes'] == sum(r['oracle'] != r['stale'] for r in rr)
            assert sh['adaptive_action_changes'] == sum(r['adaptive'] != r['stale'] for r in rr)
            assert sh['positive_true_guidance_gap'] == sum(r['true_guidance_gap'] > 1e-14 for r in rr)
            assert abs(sh['mean_true_guidance_gap'] - sum(r['true_guidance_gap'] for r in rr)/len(rr)) < 1e-14
            matrix = np.array(ests[p]); report = answer['estimates'][p]
            assert np.allclose(matrix.mean(0), report['mean_by_decision'], rtol=0, atol=1e-14)
            assert abs(matrix[:, -32:].mean()-report['mean_last32']) < 1e-14
            assert abs(np.abs(matrix[:, -32:]-float(F(p))).mean()-report['MAE_last32']) < 1e-14
        assert checked == 560 and actual == 520 and reuse == 40
        ps = policies(); anchors = {k: parameter_hash(v) for k, v in ps.items()}
        assert anchors == read(SOURCE / 'entry.json')['frozen_policy_hashes']
        replayed = 0; replay_O_calls = 0
        for p in config['probabilities']:
            for m in METHODS:
                if p == '1/10' and m == 'oracle':
                    continue
                for i in config['replay_indices']:
                    _, tr = run_trial(bundles[i]['worlds'][p], p, m, config, ps.get(m), shadow=m == 'stale')
                    old = trace_at(p, m, i)
                    for key in ('actions', 'metrics', 'packet_outcomes', 'radio_attempts', 'final_released_feedback',
                                'exact_O_calls', 'shadow_O_calls'):
                        assert plain(tr[key]) == old[key], f'replay differs: {p}/{m}/{i}/{key}'
                    write(OUT / 'replays' / p.replace('/', '_') / m / f'tape{i}.json', tr)
                    replayed += 1; replay_O_calls += tr['exact_O_calls']
        assert replayed == 26 and all(parameter_hash(ps[k]) == anchors[k] for k in ps)
        decision = dict(review_passed=True, checked_logical_traces=checked, actual_source_traces=actual,
            reused_traces=reuse, checked_radio_attempts=attempts, checked_released_ACKs=released,
            independent_packet_and_availability_integrals=True, causal_estimator_all_decisions=True,
            common_random_coordinates=True, registered_replays=replayed,
            extra_replay_O_calls=replay_O_calls, H_errors=h_errors,
            no_policy_changes=True, new_training=False, new_training_labels=0,
            seconds=monotonic()-begin, G8_original=False)
        write(OUT / 'decision.json', decision)
        table = '\n'.join(f"|{m}|{answer['means']['1/10'][m]['business_J']*100:.6f}%|"
            f"{answer['means']['1/5'][m]['business_J']*100:.6f}%|"
            f"{answer['means']['1/5'][m]['worst_flow_miss']*100:.4f}%|"
            f"{answer['means']['1/5'][m]['time_excess']*100:.6f}%|" for m in METHODS)
        oracle_delta = answer['paired']['1/5']['oracle_minus_stale']['business_J']
        adaptive_delta = answer['paired']['1/5']['adaptive_minus_stale']['business_J']
        text = f'''# 漂移敏感性完整结果与复核

40组新开发轨迹，两恒定概率世界，共560条逻辑评价、520次完整执行、40条基线oracle复用。三个BC权重只读，未训练RL。该实验不是连续系统的中途漂移，不认证RL适应或原G8。

|方法|p=0.1的J↓|p=0.2的J↓|p=0.2最差流↓|p=0.2时间超额↓|
|---|---:|---:|---:|---:|
{table}

漂移后oracle−stale的J平均差为{oracle_delta['mean']*100:.6f}个百分点，改善{oracle_delta['negative']}/恶化{oracle_delta['positive']}/相同{oracle_delta['equal']}条。adaptive−stale为{adaptive_delta['mean']*100:.6f}个百分点，改善{adaptive_delta['negative']}/恶化{adaptive_delta['positive']}/相同{adaptive_delta['equal']}条。全部指标和逐轨迹差保留在源analysis.json，不以J替换其他指标。

stale的5120个漂移后相同公开状态中，正确概率使教师动作改变{answer['shadow']['1/5']['oracle_action_changes']}次；正局部指导差{answer['shadow']['1/5']['positive_true_guidance_gap']}次。四机会指导差不等同端到端J。自适应教师最后32个决策的平均估计为{answer['estimates']['1/5']['mean_last32']:.6f}，平均绝对误差{answer['estimates']['1/5']['MAE_last32']:.6f}；不知真实p，只用已释放ACK、64样本窗口和固定0.1先验。

全部报文失期、可用性积分、实际解码坐标及ACK递推核对；固定0/39索引26次完整重放逐字段相同，额外O计算{replay_O_calls}次单列。策略哈希不变，未标注训练样本。复核结果保存在decision.json。

信息边界：O在本模型使用公开日历、合同、已生成报文、TX/ACK及已释放接收报告；未来到达和未来结果不进入控制器。真实设备是否能及时提供这些字段尚未确认。p为研究假设，oracle真实p只作诊断；自适应规则可部署性仍受同样遥测和时间精度条件约束。H规则也需要公开日历和反馈，O-free不等于无信息依赖。
'''
        with (OUT / 'RESULTS.md').open('x', encoding='utf-8') as f:
            f.write(text)
        print(decision, flush=True)
    except BaseException as exc:
        write(OUT / 'failure.json', dict(error=repr(exc))); raise
    finally:
        seal(OUT, frozen)


if __name__ == '__main__':
    main()
