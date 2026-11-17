"""Rebuild and audit the paired H10 intervention endpoints and public predictions."""
import csv
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

from tools import replay_kj1_window_last_grant as study

run, audit, OUT = study.run, study.audit, study.OUT
FEATURES = ('retry', 'late_slot', 'now', 'next_early', 'next_late', 'urgency', 'matched',
            'retry_x_inflight', 'retry_x_ready_inflight', 'retry_x_required', 'retry_x_waiting',
            'urgency_x_inflight', 'urgency_x_required', 'urgency_x_waiting')
COSTS = ('on','flex','locked','actual','grants','cce','empty','tb_retry','on_open')


def projected_service(values, mandatory):
    dp = {(0,0):0.}
    for early, late in values:
        other = dict(dp)
        for (a,b),score in dp.items():
            for key,gain in (((a+1,b),early),((a,b+1),late)):
                e,l = key
                if gain<=0 or max(e,l)>2 or e+l+mandatory>4:
                    continue
                if (33-15*e)//9+(33-15*l)//9 < mandatory:
                    continue
                other[key] = max(other.get(key,0.),score+gain)
        dp=other
    return max(dp.values())


def visible_scores(c):
    batch = c['batch']
    ends = c['ends']
    fresh = {int(u):v for u,v in c['fresh'].items()}
    retry = {int(u):v for u,v in c['retry'].items()}
    committed = {rec[0]:rec[1:] for rec in c['committed']}
    waiting = (set(fresh)|set(retry))-set(committed)
    next_cutoff = (batch+1)*5000
    def feedback(slot):
        return slot//2*5000+4500+slot%2*500+c['lag']
    ready = sum(feedback(v[0])<next_cutoff for v in committed.values())
    p1,p2 = study.RATES
    protected = c['next_required']
    def pending_retry(bound, slot):
        if feedback(slot)>=next_cutoff:
            return (0.,0.)
        start = slot//2*5000+4000+slot%2*500
        req = run.AIR.Request(bound[1], *bound)
        head = study.policy.dyn.harq.possible_head(req,start,20000)
        if head is None:
            return (0.,0.)
        return tuple(p1*(1-p2)*x for x in study.fraction(study.bounds(head),ends)[2:])
    background = [pending_retry((lo,hi),slot) for slot,repeat,lo,hi in committed.values() if not repeat]
    waiting_values = {}
    for u in waiting:
        rows = []
        for bank,rate in ((fresh,p1),(retry,p2)):
            if u in bank:
                rows.append([(1-rate)*x for x in study.fraction(bank[u],ends)[2:]])
        waiting_values[u] = tuple(map(max,zip(*rows)))
    features = {}
    for a in c['options']:
        u = study.ue_of(a)
        repeat = study.mode(a)=='retry'
        pos=a%2
        bound=(retry if repeat else fresh)[u]
        f=study.fraction(bound,ends)
        now=f[pos]
        urgency=now-f[2]
        remaining=[val for v,val in waiting_values.items() if v!=u]+background
        if not repeat:
            remaining.append(pending_retry(bound,2*batch+pos))
        matched = (1-(p2 if repeat else p1))*now+projected_service(remaining,protected)
        inflight=len(committed)
        features[a]=np.asarray((float(repeat),pos,now,f[2],f[3],urgency,matched,
                                repeat*inflight,repeat*ready,repeat*protected,repeat*len(waiting),
                                urgency*inflight,urgency*protected,urgency*len(waiting)),dtype=float)
    return features


def fit(records):
    used=[x for x in records if x['split']=='development' and x['scope']=='fourth']
    frequency=Counter(x['seed'] for x in used)
    x=np.asarray([r['features'] for r in used])
    y=np.asarray([r['net'] for r in used])
    weights=np.asarray([1/frequency[r['seed']] for r in used])
    scale=np.sqrt(np.average(x*x,weights=weights,axis=0))
    scale[scale<1e-12]=1
    z=x/scale
    beta=np.linalg.solve(z.T@(z*weights[:,None])+np.eye(x.shape[1]),z.T@(weights*y))
    return beta/scale, dict(features=FEATURES,beta=(beta/scale).tolist(),pairs=len(used),
                            source_counts=frequency,penalty=1)


def rates(block,source,radio):
    block.setdefault('policy_counts',{})
    m,flows,_ = audit.metrics(block,source,radio)
    assert all(n==100 for u,n in enumerate(flows) if u not in study.policy.FLEX)
    for u in study.policy.FLEX:
        assert flows[u]>=90
    return {k:m[k] for k in COSTS}


def differences(left,right):
    # left is the retry arm, right the fresh arm.
    wins, losses = [0,0],[0,0]
    changes=[]
    for x,y in zip(left['messages'],right['messages'],strict=True):
        assert x[:4]==y[:4]
        if x[5]==y[5]:
            continue
        assert x[0]>=12 or x[0] in study.policy.FLEX
        tag=int(x[0]<12)
        (wins if y[5] else losses)[tag]+=1
        changes.append([x[0],x[1],x[2],x[3],x[4],y[4],y[5]-x[5]])
    return wins,losses,changes


def summarize(rows,split,scope):
    return [r for r in rows if r['split']==split and r['scope']==scope]


def choose(diff,orig):
    if abs(diff)<=1e-10:
        return orig if orig in ('fresh','retry') else 'fresh'
    return 'fresh' if diff>0 else 'retry'


def arm(result,which):
    return result['f'] if which=='fresh' else result['r']


def source_stats(rows,differences):
    values=defaultdict(list)
    for r,x in zip(rows,differences,strict=True):
        values[r['seed']].append(x)
    if not values:
        return dict(mean=None,ci95=None,sources=0)
    v=np.array([np.mean(x) for x in values.values()])
    rng=np.random.default_rng(761016)
    draws=rng.choice(v,size=(12000,len(v)),replace=True).mean(axis=1)
    return dict(mean=float(v.mean()),ci95=np.quantile(draws,[.025,.975]).tolist(),sources=len(v),
                source_signs=[int((v>0).sum()),int((v==0).sum()),int((v<0).sum())])


def evaluate(rows):
    n=len(rows)
    tally=Counter()
    for r in rows:
        tally['fresh_rescued']+=r['saved_event']
        tally['retry_rescued']+=r['lost_event']
        tally['fresh_states']+=r['saved_state']
        tally['retry_states']+=r['lost_state']
        tally['fresh_wins']+=r['net']>0
        tally['ties']+=r['net']==0
        tally['retry_wins']+=r['net']<0
        tally['same_slot']+=r['same_slot']
    results={}
    for method in ('original','always_fresh','always_retry','urgency','matched','ridge'):
        gains={k:[] for k in ('original','always_fresh','always_retry','urgency')}
        c=Counter()
        for r in rows:
            tag = r['orig_mode'] if method=='original' else r['predictions'][method]
            m = r['base'] if method=='original' else arm(r,tag)
            for other,val in [('original',r['base']),('always_fresh',r['f']),('always_retry',r['r']),
                              ('urgency',arm(r,r['predictions']['urgency']))]:
                gains[other].append(m['on']-val['on'])
            c['correct']+=((tag=='fresh' and r['net']>0) or (tag=='retry' and r['net']<0))
            c['wrong']+=((tag=='fresh' and r['net']<0) or (tag=='retry' and r['net']>0))
            c['selected_fresh']+=tag=='fresh'
            c['selected_retry']+=tag=='retry'
            c['switch']+=tag!=r['orig_mode']
            for k in COSTS:
                c['delta_'+k]+=m[k]-r['base'][k]
        results[method]=dict(counts=c,source_comparisons={k:source_stats(rows,v) for k,v in gains.items()})
    return dict(n=n,sources=len({r['seed'] for r in rows}),tally=tally,methods=results)


def analyze(out=OUT, scopes=('fourth','earlier_last'), pretrained=None):
    receipt=json.loads((out/'run.json').read_text('utf8'))
    census=json.loads((out/'census.json').read_text('utf8'))
    assert receipt['status']=='complete' and receipt['branches']==run.checksum(out/'branches.jsonl.gz')
    assert receipt['census']==run.checksum(out/'census.json')
    assert census['public']==run.checksum(out/'public_cases.jsonl.gz') and census['mothers']==run.checksum(out/'mothers.jsonl.gz')
    if (out/'analysis.json').exists():
        raise FileExistsError('use a fresh result directory')
    branches=iter(study.items(out/'branches.jsonl.gz'))
    records=[]; allpairs=defaultdict(Counter); scope_counts=Counter(); checks=Counter()
    all_cases=study.items(out/'public_cases.jsonl.gz')
    mothers=study.items(out/'mothers.jsonl.gz')
    with (out/'pairs.csv').open('x',encoding='utf8',newline='') as fp, gzip.open(
            out/'message_changes.csv.gz','xt',encoding='utf8',newline='') as fe:
        writer=csv.writer(fp); events=csv.writer(fe)
        ident='seed lag_us rep batch micro scope orig fresh retry nominated'.split()
        writer.writerow(ident+'fresh_only retry_only state_fresh_only state_retry_only net flex locked actual grants cce empty true_retries gated_minus_open_net fresh_attempt retry_attempt'.split())
        events.writerow(ident+'ue seq born_us due_us retry_gate_end_ns fresh_gate_end_ns fresh_minus_retry'.split())
        for (key,cases),(base_key,base) in zip(all_cases,mothers,strict=True):
            assert key==base_key
            seed,lag,rep=key
            msg,_,radio=run.inputs(seed,lag)
            source=[[m.ue,m.seq,m.born,m.due] for m in msg]
            base_m=rates(base,source,radio)
            checks['mothers']+=1
            split='development' if seed in run.HELD else 'validation'
            for c in cases:
                opts=c['options']
                scope=c['scope'];orig=c['orig'];b,m=c['batch'],c['micro']
                assert set(opts)=={i for i in c['menu'] if study.mode(i) in ('fresh','retry')}
                f0,r0=c['nominations']; features=visible_scores(c)
                assert np.isfinite(np.asarray(list(features.values()))).all()
                obs=study.mode(orig)
                scope_counts[split,scope,lag,rep,obs]+=1
                arms={}; measure={}; tries={}
                for a in opts:
                    if a==orig:
                        block,metrics=base,base_m
                    else:
                        k2,b2,m2,a2,diff=next(branches)
                        assert (k2,b2,m2,a2)==(key,b,m,a)
                        block=study.expand_delta(base,diff)
                        metrics=rates(block,source,radio)
                        checks['branches']+=1
                    arms[a]=block;measure[a]=metrics
                    tries[a]=study.target_receipt(block,c,a)
                for f in (a for a in opts if study.mode(a)=='fresh'):
                    for r in (a for a in opts if study.mode(a)=='retry'):
                        fm,rm=measure[f],measure[r]
                        wins,losses,changed=differences(arms[r],arms[f])
                        net=wins[0]-losses[0]
                        assert fm['on']-rm['on']==net and fm['flex']-rm['flex']==wins[1]-losses[1]
                        nominated=(f,r)==(f0,r0)
                        prefix=[seed,lag,rep,b,m,scope,orig,f,r,int(nominated)]
                        writer.writerow(prefix+[*[wins[0],losses[0],wins[1],losses[1]],
                             *[fm[k]-rm[k] for k in COSTS[:-1]],net-(fm['on_open']-rm['on_open']),tries[f][5],tries[r][5]])
                        events.writerows([prefix+x for x in changed])
                        ap=allpairs[split,scope]
                        ap['pairs']+=1; ap['saved']+=wins[0];ap['lost']+=losses[0]
                        ap['positive']+=net>0;ap['tie']+=net==0;ap['negative']+=net<0
                        ap['same_slot']+=f%2==r%2
                        checks['pairs']+=1
                        if nominated:
                            feat=features[f]-features[r]
                            records.append(dict(seed=seed,lag=lag,rep=rep,b=b,m=m,split=split,scope=scope,orig=orig,
                                orig_mode=obs,fresh=f,retry=r,f=fm,r=rm,base=base_m,net=net,
                                saved_event=wins[0],lost_event=losses[0],saved_state=wins[1],lost_state=losses[1],
                                same_slot=f%2==r%2,features=feat.tolist(),actual_retry_round=tries[r][5],
                                named_inflight=len(c['committed']),required=c['next_required']))
    assert next(branches,None) is None
    assert checks['pairs']==census['counts']['pairs'] and checks['branches']==receipt['counts']['branches']
    assert len(records)==sum(census['counts'][s] for s in scopes)
    if pretrained is None:
        beta,model=fit(records)
    else:
        assert tuple(pretrained['features'])==FEATURES
        beta,model=np.asarray(pretrained['beta']),pretrained
    with gzip.open(out/'positions.jsonl.gz','xt',encoding='utf8') as f:
        for r in records:
            x=np.array(r['features'])
            r['predictions']={k:choose(v,r['orig_mode']) for k,v in (
                ('urgency',x[5]),('matched',x[6]),('ridge',x@beta))}
            r['predictions'].update(always_fresh='fresh',always_retry='retry')
            study.write_line(f,r)
    results={}
    for split in ('development','validation'):
        for scope in scopes:
            rows=summarize(records,split,scope)
            def summary(tag,entries):
                results['/'.join((split,scope,tag))]=evaluate(entries)
            summary('all',rows)
            for z in ('fresh','retry','state','stop'):
                summary('orig_'+z,[r for r in rows if r['orig_mode']==z])
            summary('same_slot',[r for r in rows if r['same_slot']])
            summary('true_retransmission',[r for r in rows if r['actual_retry_round']==2])
            for lag in run.CLOCKS:
                for rep in run.REPLICAS:
                    summary(f'{lag}_{rep}',[r for r in rows if r['lag']==lag and r['rep']==rep])
    run.save(out/'analysis.json',dict(checks=checks,allpairs=[[list(k),v] for k,v in allpairs.items()],
         strata=[[list(k),v] for k,v in scope_counts.items()],forecast=model,results=results,
         analysis_script=run.checksum(Path(__file__)),inputs=run.checksum(out/'run.json'),
         outputs={n:run.checksum(out/n) for n in ('positions.jsonl.gz','pairs.csv','message_changes.csv.gz')}))
    print('verified',dict(checks),'nominated positions',len(records),flush=True)


if __name__=='__main__':
    analyze()

