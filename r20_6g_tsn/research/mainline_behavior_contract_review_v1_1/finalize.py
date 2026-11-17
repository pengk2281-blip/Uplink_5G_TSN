import argparse
from .common import ROOT, BASE, OLD, OUT, CONFIG, PROTO, read, sha, write, cell_names


def main(verify=False):
    if verify:
        m = read(OUT / 'delivery_manifest.json')
        bad = [p for p, h in m['bindings'].items() if not (ROOT / p).is_file() or sha(ROOT / p) != h]
        assert not bad, bad
        print(dict(read_only=True, mismatches=0, bindings=len(m['bindings']), status=read(OUT / 'decision.json')['status'],
                   full_quantitative_review=True, training_permission=False, G8_original=False)); return
    manifest = read(OUT / 'review_manifest.json')
    assert not [p for p, h in manifest['bindings'].items() if sha(ROOT / p) != h]
    assert read(OUT / 'review.json')['passed']
    for phase in ('execution', 'review'):
        q = read(OUT / (phase + '_supervision.json'))
        assert not q['timed_out'] and q['exit_code'] == 0
    cfg = read(CONFIG); summary = read(OUT / 'summary.json'); review = read(OUT / 'review.json')
    lines = ['# 行为保持与有限纠错：全量风险审查v1.1', '', '2026-10-08。按用户继续指令完成同一审查的工程恢复。原超时和部分结果保留；原方法、参数及科学判据未改。', '',
             '**18/18单元、36组、276480条固定状态比较及独立复核完成。技术阻断已解除；实际更新修复仍未准入。** 首单元按原字节继承，其余17单元新计算261120条比较。', '',
             '## 全量部署行为与训练采样风险', '',
             '|已有视图/边界|状态出现数|新增错误|实际纠错|期望结构regret增加|高regret概率增加|greedy不变但期望增加|greedy不变但高regret概率增加|', '|---|---:|---:|---:|---:|---:|---:|---:|']
    for view in cfg['views']:
        for cp in ('cp0', 'cp3'):
            r = summary['by_checkpoint'][view][cp]; c = r['counts']
            lines.append(f"|{view}/{cp}|{r['state_comparisons']}|{c['new_error']}|{c['corrected']}|{c['expected_increased']}|{c['high_probability_increased']}|{c['action_unchanged_expected_increased']}|{c['action_unchanged_high_probability_increased']}|")
    lines += ['', '出现数包含B4/BC/B6及3个seed对同一状态的重复比较，不能作独立交通样本。原Adam视图是原梯度/moment推导位移的封存前后评分，非历史保存的更新后权重；pool视图是已停止的前向语义改变，非参数更新。', '',
              '**greedy保持不足以认证探索安全；指导目标降低也不足以认证实际纠错。** G衡量冻结teacher的有限结构目标，采样指标不等于闭环SLA损害。这些后验指标不用于改判旧候选。', '',
              '## B4、BC与无回报控制', '',
              '|方法/seed/cp3|原更新：greedy不变但期望增加|pool：greedy不变但期望增加|pool：高regret概率增加|原错误数|纠错所需最大严格logit跨界距离|', '|---|---:|---:|---:|---:|---:|']
    for cell in cell_names(cfg):
        if not cell.endswith('cp3'): continue
        r = read(OUT / f'cells/{cell}.json'); old = r['views'][cfg['views'][0]]['all']['counts']; pool = r['views'][cfg['views'][1]]['all']['counts']
        distance = r['required_strict_crossing_distance_max']; shown = f'{distance:.8g}' if distance is not None else 'N/A'
        lines.append(f"|{cell}|{old['action_unchanged_expected_increased']}|{pool['action_unchanged_expected_increased']}|{pool['high_probability_increased']}|{r['baseline_errors']}|{shown}|")
    lines += ['', '跨界距离为logit单位，只说明当前错误动作尚未进入最优集合，不能跨网络/seed当性能指标。方向改善不等于有限跨界；共享参数能否同时保护与纠错仍未知。', '',
              '## 原关键margin与新风险的交叉检查', '',
              '|已有视图|原关键pair margin下降次数|发生下降的状态出现数|其中期望结构regret增加|其中高regret概率增加|期望风险近零未决|高regret概率近零未决|', '|---|---:|---:|---:|---:|---:|---:|']
    for view in cfg['views']:
        q = summary['totals'][view]; c = q['counts']
        lines.append(f"|{view}|{q['protected_margin_declines']}|{c['margin_declined']}|{c['margin_declined_expected_increased']}|{c['margin_declined_high_probability_increased']}|{c['expected_unresolved']}|{c['high_probability_unresolved']}|")
    lines += ['', '原1/20结构regret阈值、精确argmax/平局、critical/region及1e-10绝对/1e-8相对诊断尺度保持。全部原始概率、期望与差值在states/，近零非恒等变化为数值未决。两套浮点实现一致不是严格概率区间证书。', '',
              '旧pool候选仍为No-Go。动作不变本身既不是有效纠错，也不能解释为随机探索无害；原关键margin下降15591次的凭证保持。不能以新后验指标降低旧门槛或重新验收。', '',
              '## 可信范围与固定数据', '',
              f"原7680条中单合法{summary['dataset']['single_legal']}条、多合法{summary['dataset']['multiple_legal']}条、全部合法G同值{summary['dataset']['all_legal_G_tied']}条；原critical标签真值数{summary['dataset']['original_critical']}。单合法/同值正确率不可掩盖多合法错误，也不定义为有效学习率。", '',
              '原Z/Y及DeltaX/DeltaU对G的精确重构与数值输入绑定核对；无新teacher/optimized exact O、环境或未来信息。18组原C/E完整索引继续使用前一轮baseline_sets.jsonl.gz。当前可信环境为登记R20研究背景及成熟R19组件范围，不扩写为完整冻结6G协议。', '',
              '## 对同一更新接口的直接要求', '',
              '后续只完善原结构指导到最终位移的接口：H硬合法性；正确动作保留teacher最优集合；逐状态结构regret不增；原critical状态的期望regret和高regret概率单独保护；固定原窗口内必须发生实际纠错。单步分布进展、拒绝更新和真正纠错分别记录。', '',
              '前瞻40个计划位置窗口仍未正式采纳，没有新增40步轨迹。原同batch完整目标、Adam半径及非退化要求继续单独处理。B4、BC和B6同接口比较，不能把监督对照共有的现象归为RL独有作用。', '',
              '下一项可执行前置是冻结一个明确的候选构造规格、数值未决处置与完整提交/回退事务。只拒绝不安全提议无法保证学得动；需要先确认共享参数、保护、跨界纠错及原目标能同时满足。旧8个局部LP可行点不构成该新合同证书，不重复旧LP、挑seed或改loss寻找正结果。', '',
              '候选构造器、严格概率误差界和Learner事务适配未实现，前瞻合同未替换旧门槛。没有已验证的新参数位移，不启动训练，不用teacher在线接管冒充student纠错。部署仍为原公开输入/H mask/网络，exact O在线调用0。', '',
              '## 工程恢复与复核', '']
    ex = read(OUT / 'execution_supervision.json'); rv = read(OUT / 'review_supervision.json')
    lines += [f"新授权续审执行累计{ex['cumulative_execution_seconds']:.3f}秒，独立复核监督耗时{rv['seconds']:.3f}秒，各低于180秒。实际缓存读取与循环内/外硬超时生效；无超时、重试或原文件变化。原213.752秒以上超时记录未删除或改判。",
              '', f"全量独立精确动作/Fraction G/math.exp/math.fsum复核一致，最大风险计算绝对差{review['max_risk_absolute_difference']:.4g}。首单元继承文件哈希一致，原mask/H/last/retry指标与历史记录保持。", '',
              '所有新前向、梯度、solver、参数提议、optimizer.step、环境重放、teacher/O查询与checkpoint保存计数为0。历史4N绑定例外继续披露，不宣称全部历史封存一致。', '',
              '## 正式状态', '',
              'G1～G7=true，G8_original=false、G8_claims_closure=true；Learning/Amortization/Closed-loop Benefit及RL独立必要性仍false。原方法及全部No-Go保留，无V3、正式8C-5或认证开发语义访问。', '',
              '本轮完成的是诊断与合同前置证据，不是方法收益或可靠更新证明。材料：配置/协议、summary.json、cells/、states/、review.json、decision.json、监督日志及delivery_manifest.json。只读核查：', '',
              '```text', 'python -m r20_6g_tsn.research.mainline_behavior_contract_review_v1_1.finalize --verify', '```', '']
    with (OUT / 'RESULTS.md').open('x', encoding='utf-8') as f: f.write('\n'.join(lines))
    files = [p for p in OUT.rglob('*') if p.is_file()]
    assert sum(p.stat().st_size for p in files) < cfg['output_bytes']
    write('delivery_manifest.json', dict(bindings={**manifest['bindings'], **{p.relative_to(ROOT).as_posix(): sha(p) for p in files}},
                                         mutable_navigation_excluded='CURRENT_DELIVERY.md', old_failure_preserved=True,
                                         full_diagnostic_complete=True, repair_implemented=False, training_permission=False))
    print('FULL DIAGNOSTIC DELIVERY SEALED', len(read(OUT / 'delivery_manifest.json')['bindings']), 'bindings')


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--verify', action='store_true'); main(p.parse_args().verify)
