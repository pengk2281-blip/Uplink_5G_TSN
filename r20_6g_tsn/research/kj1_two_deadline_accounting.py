"""Read-only episode accounting and single-device time bounds for the 2/5 ms pair."""
import csv
import gzip
import json
from bisect import bisect_right
from collections import Counter

from r20_6g_tsn.research import kj1_two_deadline_dev_v1 as sim
from r20_6g_tsn.research.kj1_mixed_1500_accounting import empty_calendar

GROUPS = {'feedback':935, 'alarm':561, 'mixed':4, 'A0':500, 'A1':500, 'B0':250, 'B1':250}
EVENT = ('feedback', 'alarm', 'mixed')


def write_table(name, fields, rows):
    with (sim.OUT/name).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    state = json.loads((sim.OUT/'execution.json').read_bytes())
    reg = json.loads((sim.OUT/'registration.json').read_bytes())
    assert state['status']=='complete' and state['seconds'] <= reg['limit_seconds']
    assert set(state['complete']) == {f'{s}_{p}_{m}' for s in (0,1) for p in reg['phases'] for m in reg['methods']}
    calendars = {p:empty_calendar(p) for p in reg['phases']}
    episodes, changes, pairs = [], [], []
    for sample in (0,1):
        path = sim.OUT/f'source_{sample}.json'
        assert sim.previous.digest(path) == reg['inputs'][str(sample)]['file_sha256']
        source = {r[0]:r for r in json.loads(path.read_bytes())}
        for phase, calendar in calendars.items():
            methods = {}
            for name in reg['methods']:
                data = json.loads(gzip.decompress((sim.OUT/f'{sample}_{phase}_{name}.json.gz').read_bytes()))
                result, ends = data['result'], data['endpoints']
                assert result['summary']['tick']==sim.HORIZON and result['summary']['complete']
                assert result['source_receipt']['source_sha256']==reg['inputs'][str(sample)]['source_sha256']
                assert not result['training_updates'] and len(ends)==len(source)==3000
                assert {e['token'] for e in ends} == set(source)
                assert Counter(e['group'] for e in ends)==GROUPS
                timely, possible = Counter(), Counter()
                for e in ends:
                    _, ue, cls, role, birth, deadline, _ = source[e['token']]
                    group = role if cls=='E2' else cls
                    assert (group, ue, birth, deadline) == (e['group'],e['ue'],e['birth'],e['deadline'])
                    finish = e['finish']
                    assert e['timely']==(finish is not None and finish<=deadline)
                    assert finish is None or e['radio'] and e['radio'][0]<finish<=sim.HORIZON
                    timely[group] += int(e['timely'])
                    if group in ('feedback','alarm'):
                        first = e['first_sr']
                        assert first>=birth
                        points = sim.previous.POINTS
                        reach = any(t<=deadline for t in calendar[bisect_right(points,first):bisect_right(points,deadline)])
                        assert reach or not e['timely']
                        possible[group] += int(reach)
                assert sum(timely.values())==result['timely']
                assert sum(timely[k] for k in EVENT)==result['summary']['classes']['E2']['timely']
                widths=Counter(g['width'] for g in data['grants'])
                cost=result['runtime_costs']
                assert set(widths)<={2,12} and sum(widths.values())==cost['DCI']==result['grants']
                assert cost['DG_reserved_PRB_symbols']==sum(2*w*n for w,n in widths.items())
                assert cost['actual_positive_SR']==result['positive_sr']
                by_token = {e['token']:e for e in ends}
                for g in data['grants']:
                    if g['ue']>=4:
                        assert by_token[f"{sample}:E2:{g['ue']}"]['first_sr'] < sim.R.Grant(**g).control[0]
                switches = Counter()
                for alt in data['alternatives']:
                    u, v = alt['edf']['ue'], alt['window']['ue']
                    a, b = by_token[f'{sample}:E2:{u}'], by_token[f'{sample}:E2:{v}']
                    assert max(a['first_sr'], b['first_sr']) < alt['tick']
                    if a['group'] != b['group']:
                        switches[a['group']+'_to_'+b['group']] += 1
                episodes.append(dict(sample=sample,phase_us=phase/30.72,method=name,**timely,
                    short_solo_possible=possible['feedback'],long_solo_possible=possible['alarm'],
                    narrow=widths[2],wide=widths[12],dynamic_prb_symbols=cost['DG_reserved_PRB_symbols'],
                    periodic_prb_symbols=cost['CG_reserved_PRB_symbols'],positive_sr=result['positive_sr'],
                    cce=cost['CCE'],grant_decision_p95_us=round(result['decision_median_p95_us'][1],2),
                    changed_local_choices=len(data['alternatives']),feedback_to_alarm=switches['feedback_to_alarm'],
                    alarm_to_feedback=switches['alarm_to_feedback'],seconds=round(result['seconds'],2)))
                methods[name]=by_token
            won,lost=Counter(),Counter()
            for token, a in methods['EDF'].items():
                b = methods['WINDOW'][token]
                if a['group'] in ('feedback','alarm'):
                    assert a['first_sr']==b['first_sr']
                if a['timely']==b['timely']:
                    continue
                delta=1 if b['timely'] else -1
                (won if delta==1 else lost)[a['group']] += 1
                changes.append(dict(sample=sample,phase_us=phase/30.72,token=token,ue=a['ue'],
                    group=a['group'],delta=delta,birth=a['birth'],deadline=a['deadline'],
                    first_sr_edf=a['first_sr'],first_sr_window=b['first_sr'],
                    edf_radio=a['radio'][0] if a['radio'] else None,
                    window_radio=b['radio'][0] if b['radio'] else None,
                    edf_finish=a['finish'],window_finish=b['finish']))
            pairs.append(dict(sample=sample,phase_us=phase/30.72,won=won,lost=lost,
                net={g:won[g]-lost[g] for g in GROUPS}))
    write_table('episodes.csv', episodes[0].keys(), episodes)
    write_table('message_changes.csv', list(changes[0]) if changes else
                ['sample','phase_us','token','ue','group','delta'], changes)
    sim.previous.save(sim.OUT/'verification.json',dict(pairs=pairs,episodes=episodes))
    print(json.dumps(pairs))


if __name__=='__main__':
    main()
