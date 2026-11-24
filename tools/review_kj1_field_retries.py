"""Read-only accounting of physical OAI retries and the existing K-J1 SRS episodes."""
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from tools import check_industrial_oai_trace as oai
from tools import check_kj1_event_harq as old
from tools import review_kj1_srs_contention as s


def read_oai():
    source = json.loads((old.OUT/'source_counts.json').read_text('utf8'))
    totals, kinds, spacing = Counter(), Counter(), Counter()
    times = defaultdict(list)
    for i, ref in enumerate(source):
        raw = (s.run.ROOT/'.research_scratch/kj1_event_harq_sources'/f'bs_{i}.lseq').read_bytes()
        assert hashlib.sha256(raw).hexdigest() == ref['sha256']
        assert old.source_counts(raw) == ref['counts']
        totals.update(ref['counts'])
        pending, epoch = {}, {}
        for line in raw.splitlines():
            fields = line.split(None, 3)
            if len(fields) != 4:
                continue
            event = fields[2].decode()
            kinds[event] += 1
            if event not in ('pusch.sched','phy.ok','phy.nok'):
                continue
            sec, us = fields[0].split(b'.')
            now = int(sec)*1000000+int(us)
            v = dict(kv.split(b'=') for kv in fields[3].split(b','))
            ue, pid, size = (int(v[k]) for k in (b'rnti',b'hpid',b'tbs'))
            slot = int(v[b'sfn'])*20+int(v[b'slot'])
            key = (ue,pid,slot,size)
            if event == 'pusch.sched':
                attempt = int(v[b'round'])
                item = dict(slot=slot,size=size,round=attempt,issue=now,mcs=int(v[b'midx']))
                if attempt==1:
                    prior = epoch.get((ue,pid))
                    if (prior and prior['round']==0 and prior['size']==size and
                        prior.get('ok') is False and 0 <= now-prior['result'] < 5120000):
                        item['prior']=prior
                pending[key]=item
                epoch[ue,pid]=item
            else:
                item=pending.pop(key,None)
                if not item or not 0<=now-item['issue']<5120000:
                    continue
                item.update(ok=event=='phy.ok',result=now)
                if item['round']==0 and size==s.run.PROFILE.event_tbs:
                    totals['sized_first']+=1
                    totals['sized_first_fail']+=not item['ok']
                    totals['sized_first_at_mcs7']+=item['mcs']==7
                if 'prior' in item:
                    first=item['prior']
                    distance=(slot-first['slot'])%oai.SFN_SLOTS
                    assert 0<distance<10240
                    spacing[distance]+=1
                    times['nack_to_reschedule_us'].append(item['issue']-first['result'])
                    times['first_result_to_second_result_us'].append(now-first['result'])
                    totals['strict_pairs']+=1
                    totals['strict_ok']+=item['ok']
                    if first['size']==s.run.PROFILE.event_tbs:
                        totals['size_subset']+=1
                        totals['size_ok']+=item['ok']
                        totals['size_mcs7']+=first['mcs']==7
    assert totals['strict_pairs']==totals['linked_second']
    for key in ('sized_first','size_subset','size_mcs7'):
        totals.setdefault(key,0)
    return dict(counts=totals,log_types=kinds,air_spacing_half_ms=spacing,
                microseconds={k:np.quantile(a,[0,.5,.95,1]).tolist() for k,a in times.items()})


def bounds(slot,lag):
    b, off = divmod(slot,2)
    release = b*5000+4500+500*off+lag
    nxt = release//5000+1
    # No queue in this optimistic endpoint. Confirm strict causality.
    assert (nxt-1)*5000<=release<nxt*5000
    return nxt, s.policy.air.wire_finish((nxt+1)*5000000,False)


def read_episodes():
    summary=json.loads((s.OUT/'summary.json').read_text('utf8'))
    groups=defaultdict(Counter)
    for seed in s.SEEDS:
        path=s.OUT/'development'/f'{seed}.jsonl.gz'
        assert s.run.checksum(path)==summary['files'][path.name]
        radio=s.World(seed)
        with gzip.open(path,'rt',encoding='utf8') as fp:
            next(fp)
            for ep in map(json.loads,fp):
                if ep['force'] or ep['arm']!='look':
                    continue
                lag=ep['lag']
                attempts=defaultdict(list)
                for x in ep['attempts']:
                    if x[5]:
                        assert radio.fails(x[1],x[0],x[5]) != bool(x[7])
                        attempts[x[1],x[6]].append(x)
                for ue,n,born,due,end,on,_ in ep['rows']:
                    if ue<12 or (ue,n) not in attempts:
                        continue
                    first,*rest=attempts[ue,n]
                    slot=first[0]
                    assert first[5]==1 and len(rest)<=1
                    measured,pr=radio.soundings.at(slot//2*5000)
                    band=('missing' if ue not in measured else 'weak' if pr[ue]<=.5 else 'other')
                    for label in ('all',band):
                        c=groups[f'{lag}_{label}']
                        c['first']+=1
                        if first[7]:
                            assert not rest
                            continue
                        c['first_fail']+=1
                        if first[2]:
                            c['new_head_on_regrant_closed']+=1
                            assert not rest
                            continue
                        nxt, earliest=bounds(slot,lag)
                        fits=nxt<s.STEPS and earliest<=due*1000
                        c['can_fit_by_clock']+=fits
                        c['late_by_clock']+=not fits
                        if fits and not on:
                            # A generous match: same UE offered as the retry target, even
                            # before checking whether it would actually serve this message.
                            # Both data slots use the same optimistic empty-egress bound.
                            candidates=[r for r in ep['records'] if r['r']==ue and r['batch']>=nxt
                                        and s.policy.air.wire_finish((r['batch']+1)*5000000,False)<=due*1000]
                            c['missed_fit_with_recorded_retry_candidate']+=bool(candidates)
                            c['missed_fit_with_close_retry_candidate']+=any(r['close'] for r in candidates)
                            c['missed_fit_with_look_choosing_new']+=any(r['choices'][1]==0 for r in candidates)
                            c['missed_fit_with_history_favoring_retry_over_look']+=any(
                                r['choices'][1:]==[0,1] for r in candidates)
                        if rest:
                            retry=rest[0]
                            assert retry[0]//2>=nxt and retry[2] and retry[5]==2
                            assert end is None or end>=earliest
                            assert not on or fits
                            c['retried']+=1
                            c['retry_decoded']+=retry[7]
                            c['timely']+=on
                            c['decoded_late']+=bool(retry[7]) and not on
                            c['could_fit_retried_late']+=fits and not on
                        else:
                            assert end is None and not on
                            c['could_fit_no_retry']+=fits
    return groups


if __name__=='__main__':
    result=dict(oai=read_oai(),short_lookahead=read_episodes(),
        minimum_exit_ms_from_batch={f'{off}_{lag}':bounds(off,lag)[1]/1e6
                                    for off in (0,1) for lag in s.run.CLOCKS})
    print(json.dumps(result,indent=2))
