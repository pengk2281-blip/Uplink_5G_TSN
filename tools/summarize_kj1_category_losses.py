"""Independently check the slow-feedback census and summarize frozen interventions."""
from collections import Counter,defaultdict
import gzip
import json
import numpy as np
from tools import trace_kj1_category_losses as t

w=t.w


def totals(counter,branch,target=None):
    gained,lost=map(len,(branch['gained'],branch['lost']))
    net=gained-lost
    counter.update({'positions':1,'positive':int(net>0),'neutral':int(net==0),
                    'negative':int(net<0),'net':net,'saves':gained,'losses':lost,
                    'empty':branch['empty_dg'],'actual':branch['dg_actual_prb_symbols'],
                    'locked':branch['dg_reserved_prb_symbols'],'unchanged_actual':int(branch['dg_actual_prb_symbols']==0)})
    if target is not None:
        counter['target_saved']+=target in branch['gained']


def zero():
    return dict(gained=[],lost=[],empty_dg=0,dg_actual_prb_symbols=0,dg_reserved_prb_symbols=0)


def summarize():
    run=json.loads((t.OUT/'run.json').read_text('utf8'))
    for file,h in run['hashes'].items():
        assert w.base.checksum(w.base.ROOT/file)==h
    count=defaultdict(Counter)
    actions=defaultdict(Counter)
    repair={}
    examples={}
    ids=set()
    losses=set()
    gains=set()
    for seed in w.HELD:
        expected=t.read_expected(seed)
        for rep in w.base.REPLICAS:
            path=t.OUT/f'{seed}_{rep}.json.gz'
            assert w.base.checksum(path)==run['files'][path.name]
            with gzip.open(path,'rt') as f:
                d=json.load(f)
            assert (seed,rep)==(d['seed'],d['rep'])
            def on(k):
                return {tuple(v[:2]) for v in expected[k]['events'] if v[-1]}
            los={tuple(i['id']) for i in d['losses']}
            gain={tuple(i['id']) for i in d['gained']}
            assert los==on(0)-on(rep) and gain==on(rep)-on(0)
            assert d['original']['cost']==expected[rep]['cost'] and d['ref_cost']==expected[0]['cost']
            assert len(d['empty'])==d['original']['cost'].get('empty_dg',0)
            assert len(d['ref_empty'])==d['ref_cost'].get('empty_dg',0)
            losses.update((seed,*k) for k in los)
            gains.update((seed,*k) for k in gain)
            sig=f'{rep}'
            count['rep_'+sig].update({'lost':len(los),'gained':len(gain),'empty':len(d['empty']),
                                    'ref_empty':len(d['ref_empty']),'forks':len(d['branch'])})
            count['exposures'].update(d['event_grant_exposures'])
            empty_points={(e['ctx']['b'],e['ctx']['m']) for e in d['empty']}
            empty_batches={b for b,_ in empty_points}
            for item in d['losses']:
                mode=item['mode']
                key=item['id']
                batch=item['ref_slot']//2
                focus=item.get('ctx')
                joint=count['empty_loss_overlap']
                joint['same_batch']+=int(batch in empty_batches)
                if focus and (batch,focus['m']) in empty_points:
                    joint['same_microstep']+=1
                    joint[mode]+=1
                if mode=='terminal':
                    change=d['branch'][item['branches']['exact']]
                    if change['dg_actual_prb_symbols']==0:
                        count['terminal_resource_match']['same_actual']+=1
                        count['terminal_resource_match']['positive']+=len(change['gained'])>len(change['lost'])
                if mode=='slot':
                    success=next(a for a in item['ref_attempts'] if a[7])
                    other=next((a for a in item['own_attempts'] if a[0]==(item['ref_slot']^1)),None)
                    count['slot_checks']['attempt_in_other_slot']+=int(other is not None)
                    count['slot_checks']['same_round_failed']+=int(other is not None and not other[7] and other[5]==success[5])
                count['modes'][mode]+=1
                count['mode_'+sig][mode]+=1
                count['endpoints'][item['endpoint']]+=1
                count['mode_endpoint'][mode+'/'+item['endpoint']]+=1
                count['first_ever'][str(bool(item['first_legal_points']))]+=1
                if mode=='category':
                    orig=w.KEYS[item['ctx']['a']][0];dest=w.KEYS[item['ref_action']][0]
                    count['category_choices'][f'{orig}->{dest}']+=1
                if mode=='target_inflight':
                    x=item['prior_attempt']
                    k= 'empty' if x[5]==0 else 'same_message' if x[6]==key[1] else 'other_message'
                    count['prior_outcome'][k+('/ok' if x[-1] else '/fail')]+=1
                    cutoff=item['ref_batch_start']['b']*5000
                    count['prior_crc_at_or_after_freeze_us'][str(item['prior_crc_available_us']-cutoff)]+=1
                if mode=='missing_request':
                    previous=[x for x in item['own_attempts'] if x[0]//2<item['ref_slot']//2]
                    count['missing_request_prior']['prior_failed' if previous and not previous[-1][-1] else
                                                   'prior_ok' if previous else 'no_prior_attempt_for_target']+=1
                for dial,branch_id in item['branches'].items():
                    if dial=='avoid_prior' and item['prior_choice']['alt'] is None:
                        continue
                    branch=d['branch'][branch_id] if branch_id else zero()
                    totals(actions[mode+'/'+dial],branch,target=key)
                    if (mode=='target_inflight' and dial=='avoid_prior' or dial=='exact') and key in branch['gained']:
                        tag=f"{mode}/{'plus' if len(branch['gained'])>len(branch['lost']) else 'other'}"
                        if tag not in examples:
                            examples[tag]=dict(seed=seed,rep=rep,id=key,ref_slot=item['ref_slot'],
                                ref_action=item['ref_action'],due_us=item['due'],own_attempts=item['own_attempts'],
                                focal=item.get('ctx',item.get('prior_choice',{}).get('ctx',{})),
                                prior_attempt=item.get('prior_attempt'),prior_crc=item.get('prior_crc_available_us'),
                                branch=branch)
            for item in d['empty']:
                assert not item['target_older']
                c=count['empty_facts']
                c['total']+=1
                c['retry']+=int(item['retry']);c['shared']+=int(item['shared'])
                c['known_expired_at_freeze']+=item['latest_due']<=5000*item['ctx']['b']
                c['known_expired_at_tx']+=item['latest_due']<=item['start']
                c['known_late_at_exit']+=item['latest_due']<item['wire']
                c['other_prior_inflight']+=item['older_events']>0
                c['other_current_granted']+=item['same_batch_events']>0
                c['same_target_inflight']+=item['target_older']
                for dial,k in item['branches'].items():
                    if k:
                        totals(actions['empty/'+dial],d['branch'][k])
                        actual=w.KEYS[item['alternatives'][dial]][0]
                        count['empty_alt_class'][f'{dial}/{actual}']+=1
                        if 'empty' not in examples:
                            examples['empty']=dict(seed=seed,rep=rep,item=item,branch=d['branch'][k],dial=dial)
            a=d['public_repair']
            row=dict(net=len(a['gained'])-len(a['lost']),gained=len(a['gained']),lost=len(a['lost']),
                changed=a['changes'],empty=a['empty_dg'],actual=a['dg_actual_prb_symbols'],
                locked=a['dg_reserved_prb_symbols'],flex=a['flex'],
                relative_to_look=len(gain)-len(los)+len(a['gained'])-len(a['lost']))
            repair[seed,rep]=row
            ids.update((seed,rep,k) for k in d['branch'])
    assert len(ids)==run['unique_forks']
    rng=np.random.default_rng(4096)
    boot=rng.integers(0,len(w.HELD),(10000,len(w.HELD)))
    paired={}
    for k in next(iter(repair.values())):
        arr=np.array([[repair[s,r][k] for r in w.base.REPLICAS] for s in w.HELD])
        means=arr.mean(1)
        paired[k]=dict(total=int(arr.sum()),rep_totals=arr.sum(0).tolist(),mean=float(means.mean()),
                       ci=np.quantile(means[boot].mean(1),[.025,.975]).tolist())
    w.base.save(t.OUT/'audit.json',dict(count=count,actions=actions,public_repair=paired,examples=examples,
        distinct_lost=len(losses),distinct_gained=len(gains),forks=len(ids),seconds=run['seconds']))
    print('verified',len(run['files']),'paired receipts;',len(ids),'unique single-grant branches.')


if __name__=='__main__':
    summarize()
