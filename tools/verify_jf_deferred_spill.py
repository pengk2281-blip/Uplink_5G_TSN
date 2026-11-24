"""Check first-access broadcasts, delivery through CQF, and paired history gains."""
import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory

from r20_6g_tsn.research.jf_industrial_mixed_flow_v1 import build_workload, cqf_settle
from r20_6g_tsn.research.jf_deferred_spill_model_v1 import MAX_GAP, SpillModel
from tools.replay_jf_industrial_mixed import ROOT, canonical, file_hash, write_row, zipped_rows
from tools.verify_jf_deferred_first import check_arm, groups


DEST = ROOT / 'r20_6g_tsn/artifacts/jf_deferred_spill_v1'
OLD, STATIC, ONLINE = 'wait_old_clock', 'wait_clock', 'wait_history'
ARMS = (OLD, STATIC, ONLINE)
CONTRASTS = (('static_vs_old', OLD, STATIC), ('history_vs_static', STATIC, ONLINE))
LABELS = {OLD: '原时钟静态表', STATIC: '计入顺延的静态表', ONLINE: '公开历史与周期欠账'}
BUDGET = dict(all_rb=16048, open_rb=13584, protected_groups=616, periodic_grants=1757,
              periodic_result_entries=1757, signalling_slots=3009, guard_slots=1003,
              frame_configurations=1003, anonymous_summaries=1003, menu_bits=4012,
              added_identity_reports=0, added_grants=0, added_result_entries=0, retransmissions=0)
REASONS = dict(collision='同签名碰撞', sinr='解码信号不足', cqf_buffer_overflow='TSN 出口溢出',
               late='超过期限', expired_unsent='未发送已到期', on_time='按期')


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def verify_arm(name, rows, frames, run, source):
    arm = run['arms'][name]
    check_arm(name, rows, frames, arm)
    costs = arm['costs']
    require(all(costs.get(k) == v for k, v in BUDGET.items()), f'budget mismatch: {name}')
    require(costs['occupied_rb'] == costs['event_occupied_rb'] + costs['periodic_grants'],
            f'occupied resource mismatch: {name}')
    arrivals = ((source[r['mid']], r['arms'][name][5]) for r in rows
                if r['arms'][name][5] is not None)
    receipts = cqf_settle(arrivals)
    flows = defaultdict(lambda: dict(total=0, timely=0, max_ns=None))
    reasons, offered = Counter(), Counter()
    for row in rows:
        f, s, rb, _, wireless, ingress, end, why = row['arms'][name]
        m = source[row['mid']]
        receipt = receipts.get(m.mid)
        if receipt is None:
            require(ingress is None and end is None and why == wireless and wireless != 'decoded',
                    f'wireless outcome mismatch: {name}/{m.mid}')
        else:
            require(wireless == 'decoded' and (end, why) == (receipt.completion_ns, receipt.reason),
                    f'CQF outcome mismatch: {name}/{m.mid}')
        if m.kind == 'periodic':
            require(m.deadline_ns - m.generated_ns == 4_000_000, 'periodic deadline')
            require(m.ready_ns <= f * 1_000_000 + s * 125_000 and rb is not None, 'early grant')
            flow = flows[str(m.ue)]
            flow['total'] += 1
            flow['timely'] += why == 'on_time'
            if end is not None:
                flow['max_ns'] = max(flow['max_ns'] or 0, end - m.generated_ns)
        else:
            require(m.deadline_ns - m.generated_ns == 2_000_000, 'event deadline')
            reasons[why] += 1
            if rb is not None:
                offered[f, s] += 1
    require(dict(flows) == arm['flows'] and dict(reasons) == arm['event_reasons'],
            f'flow or event totals mismatch: {name}')
    return dict(event_total=sum(reasons.values()), timely_events=reasons['on_time'],
                periodic_total=sum(x['total'] for x in flows.values()),
                timely_periodic=sum(x['timely'] for x in flows.values()),
                event_attempts=costs['event_attempts'], occupied_rb=costs['occupied_rb'],
                open_groups=costs['open_rb']//4, high_load_groups=sum(n >= 15 for n in offered.values()),
                top_bin_groups=sum(n >= 20 for n in offered.values()),
                deferred_across_frame=costs.get('deferred_across_frame', 0),
                timely_deferred_across_frame=arm['crossed_frame_outcomes'].get('on_time', 0))


def compare(rows, run, key, left, right, changes, witnesses):
    counts = Counter(rescued=0, displaced=0)
    becomes_timely, loses_timely = Counter(), Counter()
    for row in rows:
        if row['kind'] != 'event':
            continue
        a, b = row['arms'][left], row['arms'][right]
        if (a[7] == 'on_time') == (b[7] == 'on_time'):
            continue
        direction = 'rescued' if b[7] == 'on_time' else 'displaced'
        counts[direction] += 1
        if direction == 'rescued':
            becomes_timely[a[7]] += 1
        else:
            loses_timely[b[7]] += 1
        entry = dict(family=run['family'], seed=run['seed'], radio=run['radio'], contrast=key,
                     direction=direction, mid=row['mid'], ue=row['ue'], generated_ns=row['generated_ns'],
                     deadline_ns=row['deadline_ns'], reference=a, candidate=b)
        write_row(changes, entry)
        if key == 'history_vs_static' and run['family'] == 'beta':
            witnesses.setdefault(direction, entry)
    return dict(**counts, net=counts['rescued'] - counts['displaced'],
                rescued_from=dict(becomes_timely), displaced_to=dict(loses_timely))


def check_calendars(frames, run, fixed_hashes, frozen_layouts, slope, model):
    require([r['frame'] for r in frames] == list(range(1003)), 'frame ordering')
    for name in (STATIC, OLD):
        layout = [r['arms'][name]['grants'] for r in frames]
        digest = sha256(canonical(layout).encode()).hexdigest()
        k = (run['family'], name)
        require(fixed_hashes.setdefault(k, digest) == digest, f'non-static calendar: {k}')
        require(layout == frozen_layouts[run['family']][name], f'published calendar mismatch: {k}')
    counts = Counter()
    forecasts, gap, served = {}, 0, 0
    for r in frames:
        online = r['arms'][ONLINE]
        expected_prior = {int(k):v for k,v in online['previous_expected_decodes'].items()}
        require(expected_prior.keys() == forecasts.keys() and
                all(isclose(v, forecasts[k], abs_tol=1e-9) for k,v in expected_prior.items()), 'open-history estimates')
        obs = online['prior']
        residual = (sum(obs.values()) - sum(forecasts.values())) / (1.0 + sum(forecasts.values()))
        scale = min(2.0, max(0.5, 1.0 + slope * residual))
        require(isclose(scale, online['scale'], abs_tol=1e-9) and
                isclose(residual, online['residual'], abs_tol=1e-9), 'public scale and residual')
        require(gap == online['gap_before'] and served == online['served_before'], 'public prefix')
        own = online['grants']
        fixed = r['arms'][STATIC]['grants']
        closed = {tile//4 for tile, _ in own}
        forecasts = {}
        gaps = {}
        for s in range(4):
            if s in closed:
                gap = min(MAX_GAP, gap + 1)
            else:
                gaps[s] = gap
                forecasts[s] = model.expected_decoded(r['frame']*4 + s, gap)
                gap = 0
        require(gaps == {int(k):v for k,v in online['actual_open_gaps'].items()}, 'closure streak incorrect')
        served += len(own)
        counts['frames'] += 1
        counts['changed_from_static_calendar'] += own != fixed
        counts['changed_at_same_prefix'] += own != online['same_prefix_clock_grants']
        counts['different_group_count'] += len({t//4 for t, _ in own}) != len({t//4 for t, _ in fixed})
        counts['feedback_scale_changed'] += abs(online['scale'] - 1.0) > 1e-10
    return counts


def status(record):
    f, s, _, _, _, _, end, reason = record
    text = REASONS.get(reason, reason)
    if f is not None:
        text = f'第 {f} 帧位置 {s}，{text}'
    return text if end is None else f'{text}（{end / 1e6:.6f} ms）'


def make_report(audit, margins=None):
    res, family = audit['comparisons'], audit['family_totals']
    main = res['beta']['history_vs_static']
    verdict = ('通过本轮有限自主 VQ-PPO 的投入判据' if audit['eligible'] else
               '本配置暂缓自主 VQ-PPO 对照')
    lines = ['# 十条周期流与等待首发：计入顺延拥挤的静态表与在线规则', '',
             f'**{verdict}。** 在 8 对突发业务的 80,000 条事件上，在线规则相对计入顺延的静态表救回 '
             f'{main["rescued"]:,} 条，挤掉 {main["displaced"]:,} 条，净差 {main["net"]:+,} 条，'
             f'{main["positive"]}/8 个种子净增。本轮评价使用新配对开发种子。', '',
             '十条周期流在定下下一帧前有已知的生成与交付日历。终端首选位置被保护时，在本机保留事件，'
             '直至下一次广播开放时尝试一次。两种新排法都估计若干批消息集中到同一开放位置会交付多少。'
             '静态表在业务运行前排好。在线规则还根据自己此前保护了哪些位置、周期服务进度和上一帧已公布的匿名接收统计定下当前一帧。'
             '实际终端积压、将来的信道与 TSN 结果只在结算端使用。旧时钟表在同一组新种子上保留作参照。', '',
             '## 完整回合与逐种子结果', '',
             '| 业务 | 排表 | 2 ms 内事件 / 生成 | 4 ms 内周期 / 生成 | 实际事件发送次数 | 实占 RB×时位 |',
             '|---|---|---:|---:|---:|---:|']
    for fam, zh in [('beta', '突发'), ('poisson', '平稳')]:
        for name in ARMS:
            cell = family[fam][name]
            lines.append(f'| {zh} | {LABELS[name]} | {cell["timely_events"]:,} / {cell["event_total"]:,} | '
                         f'{cell["timely_periodic"]:,} / {cell["periodic_total"]:,} | '
                         f'{cell["event_attempts"]:,} | {cell["occupied_rb"]:,} |')
    lines += ['', '按顺延规则升级静态排表后，两类业务的效果分别见下表。在线增量使用同一顺延模型的新静态表作基准。', '',
              '| 业务 | 比较 | 救回 | 挤掉 | 净差 | 种子正 / 平 / 负 |', '|---|---|---:|---:|---:|---:|']
    for fam, zh in [('beta', '突发'), ('poisson', '平稳')]:
        for k, label in [('static_vs_old', '新静态表相对旧表'), ('history_vs_static', '在线相对新静态表')]:
            t = res[fam][k]
            lines.append(f'| {zh} | {label} | {t["rescued"]:,} | {t["displaced"]:,} | {t["net"]:+,} | '
                         f'{t["positive"]} / {t["even"]} / {t["negative"]} |')
    lines += ['', '| 业务种子 / 无线种子 | 旧表按期 | 新静态表按期 | 在线按期 | 在线救回 | 在线挤掉 | 在线净差 |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for row in audit['seeds']:
        t = row['history_vs_static']
        n = row['timely_events']
        lines.append(f'| {row["seed"]} / {row["radio"]} | {n[OLD]:,} | {n[STATIC]:,} | {n[ONLINE]:,} | '
                     f'{t["rescued"]:,} | {t["displaced"]:,} | {t["net"]:+,} |')
    lines += ['', '## 历史改变了什么', '']
    for fam, zh in [('beta', '突发'), ('poisson', '平稳')]:
        c = audit['decisions'][fam]
        t = res[fam]['history_vs_static']
        lines.append(f'{zh}业务 {c["frames"]:,} 次定案中，从各自运行起点比较，在线实际授权与预先排好的静态表有 '
                     f'{c["changed_from_static_calendar"]:,} 帧不同。将在线策略固定在当时相同的历史前缀，'
                     f'去掉本帧的观测修正，{c["changed_at_same_prefix"]:,} 帧会改变本帧授权。'
                     f'前者包括此前分歧的后续影响。')
        for field, phrase in [('rescued_from', '救回事件原先的结局'), ('displaced_to', '被挤掉事件在新安排中的结局')]:
            categories = '、'.join(f'{REASONS.get(k,k)} {v:,} 条' for k,v in sorted(t[field].items()))
            lines.append(f'{phrase}为{categories}。' if categories else f'{phrase}无对应消息。')
        lines.append('')
    if margins is not None:
        m = margins['results']['beta']
        lines += [f"事后用同一份静态估价重算在线策略改选的两种排法，并计入各自后续的最优静态安排。突发业务 "
                  f"{m['changed']:,} 次同前缀改选中，{m['clock_exact_ties']:,} 次在登记的评分精度下恰好同分；"
                  f"最大差距只有 {max(m['clock_gap_range_micropackets']) / 1e6:.6f} 条预期按期事件。"
                  "这说明微小的反馈修正就能改变实际排表，逐消息的真实得失仍须看整回合。"
                  "[事后评分核查](action_margins.json)", ""]
    if audit['examples']:
        lines += ['下表取突发业务逐消息记录中最先遇到的救回与挤掉各一条。两行分别展示同一事件在两种完整排表下的去向。', '',
                  '| 种子 / 消息 | 判定 | 期限 ms | 新静态表 | 在线 |', '|---|---|---:|---|---|']
        for label in ['rescued', 'displaced']:
            x = audit['examples'].get(label)
            if x:
                word = '救回' if label == 'rescued' else '挤掉'
                lines.append(f'| {x["seed"]} / {x["mid"]} | {word} | {x["deadline_ns"]/1e6:.3f} | '
                             f'{status(x["reference"])} | {status(x["candidate"])} |')
        lines.append('')
    lines += ['## 逐流保护与投入判断', '',
              '| 周期设备 | 每种排表生成数（12 回合） | 旧表按期 | 新静态表按期 | 在线按期 | 在线最慢已交付 ms |',
              '|---|---:|---:|---:|---:|---:|']
    for ue in sorted(audit['flows'][ONLINE], key=int):
        fs = [audit['flows'][n][ue] for n in ARMS]
        slow = fs[-1]['max_ns']
        tail = '无到达' if slow is None else f'{slow/1e6:.6f}'
        lines.append(f'| {ue} | {fs[-1]["total"]:,} | {fs[0]["timely"]:,} | '
                     f'{fs[1]["timely"]:,} | {fs[2]["timely"]:,} | {tail} |')
    if audit['periodic_misses']:
        lines += ['', '失期的周期消息按种子与策略单列。', '',
                  '| 种子 | 排表 | 消息 | 失期结局 |', '|---|---|---|---|']
        for seed, arm, mid, why in audit['periodic_misses']:
            lines.append(f'| {seed} | {LABELS[arm]} | {mid} | {REASONS.get(why,why)} |')
    lines += ['', '每回合共同预算为 616 个保护组、1,757 次周期授权、13,584 个事件开放 RB×时位、'
              '3,009 个信令时位及 1,003 个保护时位。每帧已有一次反馈汇总和一次配置广播，菜单按每帧 4 bit 计。'
              '模型计入终端真实发送和无线占用；实际空口编码、广播解码能耗及调度器的实时执行时延仍属未测项。', '',
              '旧数据中，15–19 次发送的开放组没有直接标定样本，20 次及以上合为一档，仅有一组。两臂共用这个近似；当顺延把负载堆到少数开放位置时，估价最不确定。'
              f'突发业务中，新静态表有 {family["beta"][STATIC]["high_load_groups"]:,} / '
              f'{family["beta"][STATIC]["open_groups"]:,} 个开放位置实际至少 15 台发送，在线规则为 '
              f'{family["beta"][ONLINE]["high_load_groups"]:,} / {family["beta"][ONLINE]["open_groups"]:,}。最终交付均按实际并发、无线译码和 TSN 服务结算。', '',
              '登记线为突发业务每万条至少净增 10 条、至少 6/8 个种子为正、共同预算一致，且两种主排表逐种子逐流满足 4 ms。'
              '在同一组新开发种子实际达到的按期差额及其跨种子波动，是本轮去留判断的依据。'
              '本次不估计 PPO 的收益。', '',
              '[事前登记](registration.json) · [全部消息与端点结果](messages.jsonl.gz) · [全部翻转身份](changed_ids.jsonl.gz) · '
              '[逐帧决策](frames.jsonl.gz) · [逐项核查](audit.json)', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEST)
    out = parser.parse_args().output
    data = json.loads((out/'results.json').read_bytes())
    runs = data['runs']
    registration = json.loads((DEST/'registration.json').read_bytes())
    require([{k:r[k] for k in ('family', 'seed', 'radio')} for r in runs] == registration['pairs'],
            'registered evaluation roster')
    calibration = json.loads((out/'calibration.json').read_bytes())
    require(file_hash(out/'static_calendars.json') == calibration['calendars_sha256'], 'frozen layouts changed')
    frozen_layouts = json.loads((out/'static_calendars.json').read_bytes())
    service_curve = json.loads((DEST.parent/'jf_crossframe_budget_v1/calibration.json').read_bytes())
    models = {f:SpillModel(f, 1003, service_curve) for f in ('beta', 'poisson')}
    require(Counter(r['family'] for r in runs) == {'beta':8, 'poisson':4}, 'incomplete families')
    require(len({r['seed'] for r in runs}) == len({r['radio'] for r in runs}) == len(runs), 'duplicated seeds')
    for n,h in data['trace_hashes'].items():
        require(file_hash(out/n) == h, 'trace changed: ' + n)
    old = json.loads((DEST.parent/'jf_deferred_first_access_v1/results.json').read_bytes())['results']
    require(not {r['seed'] for r in runs} & {r['seed'] for r in old} and
            not {r['radio'] for r in runs} & {r['radio'] for r in old}, 'seed overlap with prior trial')
    family_totals = defaultdict(lambda:defaultdict(Counter))
    decisions = defaultdict(Counter)
    comparisons = defaultdict(dict)
    flows = defaultdict(dict)
    seeds, layout_hashes, examples, periodic_misses = [], {}, {}, []
    with TemporaryDirectory(dir=out) as temp:
        staged = Path(temp)
        with zipped_rows(staged/'changed_ids.jsonl.gz') as changes:
            for run, (sm, rows), (sf, frames) in zip(runs, groups(out/'messages.jsonl.gz'),
                                                       groups(out/'frames.jsonl.gz'), strict=True):
                fam = run['family']
                require(sm == sf == run['seed'], 'unpaired seed histories')
                source = {m.mid:m for m in build_workload(fam, sm)}
                require(len(rows) == len(source) == len({r['mid'] for r in rows}), 'traffic identities')
                for row in rows:
                    m = source[row['mid']]
                    require((m.kind, m.ue, m.generated_ns, m.deadline_ns) ==
                            (row['kind'], row['ue'], row['generated_ns'], row['deadline_ns']), 'traffic timing')
                    if m.kind == 'periodic':
                        periodic_misses.extend((sm, n, m.mid, row['arms'][n][7])
                                               for n in ARMS if row['arms'][n][7] != 'on_time')
                stats = {n:verify_arm(n, rows, frames, run, source) for n in ARMS}
                decisions[fam].update(check_calendars(frames, run, layout_hashes, frozen_layouts,
                                                      calibration['history'][fam]['b'], models[fam]))
                for n, cell in stats.items():
                    family_totals[fam][n].update(cell)
                    for ue, f in run['arms'][n]['flows'].items():
                        acc = flows[n].setdefault(ue, dict(total=0, timely=0, max_ns=None))
                        acc['total'] += f['total']
                        acc['timely'] += f['timely']
                        if f['max_ns'] is not None:
                            acc['max_ns'] = max(acc['max_ns'] or 0, f['max_ns'])
                seed = dict(seed=sm, radio=run['radio'], family=fam, timely_events={
                    n:cell['timely_events'] for n,cell in stats.items()})
                for key,a,b in CONTRASTS:
                    c = compare(rows, run, key, a, b, changes, examples)
                    require(c['net'] == stats[b]['timely_events'] - stats[a]['timely_events'], 'paired identity sum')
                    seed[key] = c
                    t = comparisons[fam].setdefault(key, dict(rescued=0, displaced=0, net=0,
                        positive=0, even=0, negative=0, rescued_from=Counter(), displaced_to=Counter()))
                    sign = 'positive' if c['net']>0 else 'negative' if c['net']<0 else 'even'
                    t[sign] += 1
                    for f in ('rescued', 'displaced', 'net'):
                        t[f] += c[f]
                    for f in ('rescued_from', 'displaced_to'):
                        t[f].update(c[f])
                seeds.append(seed)
        primary = comparisons['beta']['history_vs_static']
        require(family_totals['beta'][ONLINE]['event_total'] == 80000, 'primary denominator')
        protected = all(f['total'] == f['timely'] for n in (STATIC, ONLINE) for f in flows[n].values())
        audit = dict(eligible=bool(primary['net'] >= 80 and primary['positive'] >= 6 and protected),
                     all_flows_meet=protected, fixed_budget=BUDGET, family_totals=family_totals, comparisons=comparisons,
                     decisions=decisions, flows=flows, seeds=seeds, examples=examples, periodic_misses=periodic_misses,
                     changed_ids_sha256=file_hash(staged/'changed_ids.jsonl.gz'))
        (staged/'audit.json').write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding='utf8')
        path = out/'action_margins.json'
        margins = json.loads(path.read_bytes()) if path.exists() else None
        if margins is not None:
            require(margins['frames_sha256'] == data['trace_hashes']['frames.jsonl.gz'], 'margin trace mismatch')
        (staged/'REPORT.md').write_text(make_report(audit, margins), encoding='utf8')
        for name in ('changed_ids.jsonl.gz', 'audit.json', 'REPORT.md'):
            (staged/name).replace(out/name)


if __name__ == '__main__':
    main()
