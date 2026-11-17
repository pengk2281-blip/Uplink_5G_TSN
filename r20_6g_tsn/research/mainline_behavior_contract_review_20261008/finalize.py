import argparse
from .common import ROOT, OUT, CONFIG, read, sha, write


def main(verify=False):
    if verify:
        m = read(OUT / 'delivery_manifest.json')
        bad = [p for p, h in m['bindings'].items() if not (ROOT / p).is_file() or sha(ROOT / p) != h]
        assert not bad, bad
        print(dict(read_only=True, mismatches=0, bindings=len(m['bindings']), status=read(OUT / 'decision.json')['status'], training_permission=False, G8_original=False))
        return
    manifest = read(OUT / 'review_manifest.json')
    assert not [p for p, h in manifest['bindings'].items() if sha(ROOT / p) != h]
    assert read(OUT / 'review.json')['passed']
    s = read(OUT / 'summary.json')
    out = ['# 行为保持与有限纠错：前置审查结果', '', '2026-10-08。研究主线、原teacher CE/PPO、网络、VQ/H/O和可信实验环境保持。本次为已有评分的后验指标审查及前瞻合同设计，不是新修复试验。', '',
           '**前置审查与独立复核完成；尚无可提交的新更新机制。** 原No-Go、旧准入与训练停止状态不变。', '',
           '## 已核查范围', '',
           f"原7680条teacher记录、18个冻结边界；两个既有视图共36组、{s['state_comparisons']}条状态比较。比较出现数相关，不是独立交通样本。全部使用原精确G、mask和deadline/packet ID平局；无新网络前向、梯度、求解器、参数提议或训练。", '',
           '原Adam视图来自原梯度/moment推导位移的封存前后评分，不冒充历史保存的更新后权重。pool视图是已停止的前向语义候选，不是参数更新。', '',
           '## 正确集、错误集与纠错距离', '',
           '|方法/seed|cp0错误/多合法1636|cp0错误精确平局|cp3错误/多合法1636|cp3严格边界错误|cp3最大跨界距离|', '|---|---:|---:|---:|---:|---:|']
    cfg = read(CONFIG)
    for v in cfg['variants']:
        for seed in cfg['seeds']:
            a = read(OUT / f'cells/{v}_seed{seed}_cp0.json')
            b = read(OUT / f'cells/{v}_seed{seed}_cp3.json')
            distance = b['required_strict_crossing_distance_max']
            shown = f'{distance:.8g}' if distance is not None else 'N/A'
            out.append(f"|{v}/{seed}|{a['baseline_errors']}|{a['wrong_exact_ties']}|{b['baseline_errors']}|{b['errors_behind_strict_boundary']}|{shown}|")
    out += ['', '上述距离为logit单位，不是G-regret或物理时长；不能跨方法当性能指标。cp0零读出出现精确平局，cp3错误需要有限跨界，正向导数不等于动作纠错。', '',
            f"全部原状态中，单合法{s['dataset']['single_legal']}条、多合法{s['dataset']['multiple_legal']}条；全部合法动作G同值{s['dataset']['all_legal_G_tied']}条。G同值是额外描述，不重定义原critical/free标签。", '',
            '## 部署行为与训练采样风险', '',
            '|已有视图|新增错误|实际纠错|greedy不变但期望G-regret增加|greedy不变但高regret概率增加|期望风险数值未决|', '|---|---:|---:|---:|---:|---:|']
    for view in cfg['views']:
        q = s['totals'][view]['counts']
        out.append(f"|{view}|{q['new_error']}|{q['corrected']}|{q['action_unchanged_expected_increased']}|{q['action_unchanged_high_probability_increased']}|{q['expected_unresolved']}|")
    out += ['', '**动作不变不能替代采样风险保护。** 数值增加为超过冻结诊断分辨尺度的增加；全部原始差值及未决记录保留，不将近零填成严格不变。这些是固定状态动作分布指标，不能写成新闭环SLA损害。', '',
            '合成反例还验证：所有teacher相对margin增加，期望结构regret仍可因非最优动作间概率重新分配而增加。因此旧margin单调性既不等价于部署正确保持，也不足以单独认证随机探索安全。旧候选仍按旧门槛No-Go，不据此降门槛救活。', '',
            '## 已完成的合同设计与未完成项', '',
            '建议合同逐次保护合法性、原正确最优集合及逐状态G-regret，同时保护critical状态的采样期望regret和高regret概率。原同batch目标不增单独检查，不能作为行为保护代理。', '',
            '单步分布进展与实际纠错分开。建议有限纠错窗口沿用原一个episode的40个计划更新位置，至少一个原错误变为零regret且进入时错误集总regret下降；拒绝占用尝试位置，不重抽或加预算。原6episode预算不扩大。本次没有完整窗口轨迹，未进行验收。', '',
            '这只是前瞻合同，**未替代旧每pair margin/单步纠错标准，也未正式采纳为新方法准入**。需要在任何新候选运行前独立冻结并明确允许的更新接口变化。', '',
            '旧LP结果为8个数值可行、10个阻断、0个严格矛盾；其结果不能迁移到同时包含实际动作、采样风险、原目标和半径的新合同。独立状态logit空间的结构要求可一致，并不证明原2305个共享参数存在可接受位移。当前此项可行性仍未知。', '',
            '下一项具体工作是完善同一更新接口的合同采纳与唯一候选构造规格；必须含数值未决处置、完整有限验收和事务恢复。当前缺少构造器、严格概率误差界及Learner事务适配层，不直接训练或重跑停止的投影。', '',
            '事务规范要求拒绝不泄漏策略/value、优化器/RNG及已提交计数；尝试/拒绝审计计数不回退，固定抽样不重新抽取。此规范已写清，但没有冒充已实现的适配器。全部拒绝、纯bias位移或teacher接管都不算student纠错。', '',
            'B4、BC B5和reward-free B6使用同一接口才能归因。VQ通过原G排序与风险进入指导合同，H继续保护合法性，exact O仅用于训练指导/审查；部署仍为原公开输入和网络，无在线exact O。', '',
            '## 复核与状态', '',
            f"执行{s['elapsed_seconds']:.3f}秒；独立标量动作、Fraction G、math.exp/math.fsum复核{read(OUT/'review.json')['seconds']:.3f}秒，全量36组一致。两套浮点实现一致不构成严格概率区间证书。", '',
            '旧封存输入、模型和文件哈希保持；历史4N N2_tests.json绑定例外继续保留。G1～G7=true，G8_original=false、G8_claims_closure=true；三项Benefit及RL独立必要性false，无V3、正式8C-5和认证开发语义访问。', '',
            '材料：配置与协议、逐状态states/、逐cell cells/、summary.json、contract_review.json、review.json及decision.json。只读核查：', '',
            '```text', 'python -m r20_6g_tsn.research.mainline_behavior_contract_review_20261008.finalize --verify', '```', '']
    report = OUT / 'RESULTS.md'
    with report.open('x', encoding='utf-8') as f:
        f.write('\n'.join(out))
    files = [p for p in OUT.rglob('*') if p.is_file()]
    assert sum(p.stat().st_size for p in files) < cfg['output_bytes']
    write('delivery_manifest.json', dict(bindings={**manifest['bindings'], **{p.relative_to(ROOT).as_posix(): sha(p) for p in files}},
                                          mutable_navigation_excluded='CURRENT_DELIVERY.md', old_history_unchanged=True,
                                          scope='review completed, no candidate or training adopted'))
    print('DELIVERY SEALED', len(read(OUT / 'delivery_manifest.json')['bindings']), 'bindings')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--verify', action='store_true'); main(p.parse_args().verify)
