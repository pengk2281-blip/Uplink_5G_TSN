"""Post-pilot descriptive audit, no source/config/training changes."""
from fractions import Fraction
import math
import statistics
from r20_6g_tsn.experiments.stage8_vq_guidance import OUT,protocol,read,load_records,STRESS
from r20_6g_tsn.verification.stage7_integrity import write


def main():
    p=protocol();evaluation=read(OUT/'evaluation/review.json');metrics=evaluation['metrics']
    training={};groups={};tails={}
    for seed in p['training_seeds']:
        for v in p['variants']:
            key=f'{v}:{seed}';m=read(OUT/'training'/v/f'seed{seed}'/'manifest.json')
            updates=[u for row in m['rows'] for u in row['updates']]
            training[key]=dict(episodes=m['episodes'],updates=len(updates),
                all_finite=all(math.isfinite(x) for u in updates for x in u.values()),
                actual_reward_sequence=[r['actual_reward'] for r in m['rows']],
                cost_sequence=[r['constraint_cost'] for r in m['rows']],
                choice_entropy_sequence=[r['choice_entropy'] for r in m['rows']],
                actions={a:sum(int(row['actions'].get(a,0)) for row in m['rows']) for a in ('0','1','2','3','4')},
                active_guidance_updates=sum(abs(u.get('constraint_loss',0))>1e-8 for u in updates),
                max_abs_constraint_loss=max((abs(u.get('constraint_loss',0)) for u in updates),default=0),
                max_cost_advantage=max((u.get('max_abs_cost_advantage',0) for u in updates),default=0),
                min_shared_scale=min((u['shared_advantage_scale'] for u in updates if 'shared_advantage_scale' in u),default=None))
            groups[key]={};all_delays=[];terminal=[];peak=[];proxy_mismatch=0;overflow=0;attempts=retry=0
            for s,record in load_records(STRESS):
                report=read(OUT/'evaluation/replays'/(s.name+'_'+v+'_'+str(seed)+'.json'))
                entry=metrics[s.name][key];definition=record['definition']
                groups[key].setdefault(definition,[]).append(entry)
                all_delays.extend(report['metrics']['delivery_delays_ticks'].values())
                terminal.extend(float(Fraction(z)) for z in entry['terminal_Z'].values());peak.append(entry['max_debt'])
                overflow+=report['metrics']['cqf_overflow'];attempts+=report['metrics']['radio_attempts'];retry+=report['metrics']['retransmission_count']
                for row in report['proxy_settlements']:
                    true={pid for pid in row['packet_ids'] if not report['packets'][pid]['on_time']}
                    proxy_mismatch+=len(true ^ set(row['proxy_miss_ids']))
            groups[key]={name:dict(on_time=sum(r['metrics']['on_time'] for r in rows),
                generated=sum(r['metrics']['generated'] for r in rows),
                worst_flow_miss=statistics.mean(r['flow']['worst_flow_miss'] for r in rows),
                Jain=statistics.mean(r['flow']['Jain_on_time'] for r in rows)) for name,rows in groups[key].items()}
            all_delays.sort()
            tails[key]=dict(delivered_p95_ticks=all_delays[math.ceil(.95*len(all_delays))-1] if all_delays else None,
                delivered_max_ticks=max(all_delays,default=None),max_Z=max(peak,default=0),
                mean_terminal_Z=statistics.mean(terminal) if terminal else 0,
                proxy_disagreement=proxy_mismatch,cqf_overflow=overflow,radio_attempts=attempts,retransmissions=retry,
                interpretation='Latency conditional on delivered; missed/undelivered retained separately; finite episode debt is not rate stability')
    result=dict(training=training,stress_groups=groups,stress_tail_and_debt=tails,
        conclusion='Descriptive supplementary outcomes, no endpoint/budget/search change',G8=False)
    write(OUT/'supplementary.json',result)
    print('wrote supplementary.json for '+str(len(training))+' runs')


if __name__=='__main__':main()
