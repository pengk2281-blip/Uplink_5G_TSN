"""Frozen-weight replay of individual event deadline windows and one-position swaps."""
from collections import Counter, defaultdict
from contextlib import ExitStack
import csv
import gzip
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from scipy.stats import rankdata
from tools.run_kj1_industrial_aux_ppo import ART,Net,old,p,labels


def windows(b,pos):
    tx=b*5000+4000+500*pos
    # Integer source microseconds, finish in ns. Equality at deadline is timely.
    def end(batch,offset):
        return (p.air.wire_finish((batch+1)*p.air.CYCLE+offset*p.air.SLOT,False)+999)//1000
    return tx,end(b,pos),end(b+1,0)


def mass(lo,hi,left,right):
    return max(0,min(hi,right)-max(lo,left)+1)/(hi-lo+1)


class Swap:
    def __init__(self,model,queues,batch,plan):
        self.normal=p.Controller(model,queues=queues)
        self.batch,self.plan=batch,plan
    def choose(self,s):
        if s.tick//p.air.CYCLE!=self.batch:
            return self.normal.choose(s)
        menu={p.action_id(g):g for g in s.legal_actions()}
        k=len(s.issued)
        return menu[self.plan[k]] if k<len(self.plan) else None


def evaluate_swap(model,arm,ep,j,messages,b,plan,old_action,new_action):
    revised=[new_action if a==old_action else a for a in plan]
    branch=p.Episode(p.PROFILE,messages,Swap(model,arm=='vq',b,revised),p.CLOCK)
    while not branch.complete:
        branch.step()
    alt=branch.result()
    at=b*p.air.CYCLE+p.air.CONTROL
    assert [g for g in branch.grant_log if g[0]<at]==[g for g in ep.grant_log if g[0]<at]
    actual=[2*(ue-12)+int(interval[0]%p.air.CYCLE==4500*p.air.US)
            for t,ue,_,interval,_,_ in branch.grant_log if t==at]
    assert actual==revised
    assert all(alt[m]==j[m] for m in messages if m.periodic)
    return [dict(ue=m.ue,seq=m.seq,born=m.born,due=m.due,before=j[m][0],after=alt[m][0],
                 saved=alt[m][1]) for m in sorted(messages) if j[m][1]!=alt[m][1]]


def analyze(d,models,score_file,window_file):
    seed,rep,arm=d['seed'],d['replica'],d['arm']
    net=models.get((rep,arm))
    ctrl=p.Controller(net,queues=arm=='vq')
    msgs=p.source(seed)
    ep,j=p.rollout(msgs,ctrl)
    assert [x.action for x in ctrl.decisions]==[s[0] for _,steps in d['batches'] for s in steps]
    assert sorted([m.ue,m.seq,m.born,m.due,ep.runtime.sent.get(m),ep.runtime.decoded.get(m),
                   end,ep.runtime.egress.always_open.get(m),ok] for m,(end,ok) in j.items())==d['messages']
    y=labels(ep,j,ctrl.decisions)
    selected=[i for i,t in enumerate(y) if t>=0]
    probabilities={}
    if net:
        rows=[ctrl.decisions[i] for i in selected]
        raw,_,_,a=p.packed(rows,False)
        with torch.no_grad():
            for name,mdl in [('final',net),('bc',models[rep,'bc'])]:
                probabilities[name]=mdl.predict(raw,a).softmax(1).numpy()
    physical={(m.ue,s):m for m,s in ep.runtime.sent.items() if not m.periodic}
    def bounds(row,a):
        return tuple(row.batch*5000-round(float(row.raw[a,i])*40000)+20000 for i in (8,9))
    for idx,i in enumerate(selected):
        row=ctrl.decisions[i]
        b,a=row.batch,row.action
        ue,pos=12+a//2,a%2
        tx,end,_=windows(b,pos)
        head=ep.runtime.sr_heads[b-2][ue]
        sent=physical.get((ue,2*b+pos))
        lo,hi=bounds(row,a)
        assert lo<=head.due<=hi
        if sent:
            assert sent.due>tx and (sent.due>=end)==j[sent][1]
        if net:
            score_file.writerow([seed,rep,arm,b,ue,pos,head.seq,head.due,lo,hi,tx,end,
                None if not sent else sent.seq,y[i],mass(lo,hi,tx+1,end-1),
                *probabilities['final'][idx],*probabilities['bc'][idx]])
    counts=Counter()
    unique=set()
    missed=set()
    chosen={}
    branches=[]
    for row in ctrl.decisions:
        if row.micro:
            continue
        b=row.batch
        plan=[a for a,_,_ in d['batches'][b][1] if a!=p.STOP]
        options={}
        for a in np.flatnonzero(row.mask[:p.STOP]).tolist():
            ue,pos=12+a//2,a%2
            _,end,nxt=windows(b,pos)
            head=ep.runtime.sr_heads[b-2][ue]
            lo,hi=bounds(row,a)
            assert lo<=head.due<=hi
            urgent=end<=head.due<nxt
            risk=mass(lo,hi,end,nxt-1)
            assert abs(risk-float(row.queues[a,1]))<1e-6
            options[a]=risk
            group='certain' if risk==1 else 'impossible' if risk==0 else 'mixed'
            counts[group]+=1
            counts[group+'_urgent']+=urgent
            if urgent:
                unique.add(head)
                if not j[head][1]:
                    missed.add(head)
            window_file.writerow([seed,rep,arm,b,ue,head.seq,pos,lo,hi,head.due,end,nxt,risk,
                                  int(urgent),int(a in plan),int(j[head][1])])
        # A direct same-slot substitution leaves every other grant intact.
        for ref in plan:
            for a,v in sorted(options.items(),key=lambda pair:(-pair[1],pair[0])):
                if a%2!=ref%2 or a//2 in {x//2 for x in plan} or v<.5 or options[ref]>=v:
                    continue
                kind='certain' if v==1 else 'half_or_more'
                counts['swap_positions_'+kind]+=1
                if kind not in chosen:
                    chosen[kind]=(b,plan,ref,a,v,options[ref])
                break
    for kind,(b,plan,ref,a,v,rv) in chosen.items():
        diff=evaluate_swap(net,arm,ep,j,msgs,b,plan,ref,a)
        branches.append(dict(kind=kind,batch=b,old=ref,new=a,prob_old=rv,prob_new=v,events=diff))
    counts['unique_urgent']=len(unique)
    counts['unique_originally_missed']=len(missed)
    return counts,branches


def score_summary(file):
    grouped=defaultdict(list)
    with gzip.open(file,'rt') as f:
        for row in csv.DictReader(f):
            grouped[row['rep']+'/'+row['arm']].append(row)
    output={}
    for key,rows in grouped.items():
        y=np.array([int(r['label']) for r in rows])
        late=y==1
        def auc(scores):
            ranks=rankdata(scores)
            n=late.sum()
            return float((ranks[late].sum()-n*(n+1)/2)/(n*(len(y)-n)))
        def summarize(cols):
            probs=np.array([[float(r[col]) for col in cols] for r in rows])
            return dict(median_given_late=np.median(probs[late],axis=0).tolist(),
                        pred_given_late=np.bincount(probs[late].argmax(1),minlength=3).tolist(),
                        late_score_auc=auc(probs[:,1]))
        gaps=np.array([int(r['hi'])-int(r['lo'])+1 for r in rows])[late]
        output[key]=dict(labels=np.bincount(y,minlength=3).tolist(),
            empty_median_given_empty=float(np.median([float(r['empty']) for r in rows if int(r['label'])==0])),
            empty_pred_given_nonempty=sum(float(r['empty'])>max(float(r['late']),float(r['timely'])) for r in rows if int(r['label'])>0),
            final=summarize(['empty','late','timely']),bc_same_grants=summarize(['bc_empty','bc_late','bc_timely']),
            known_late=sum(float(r['interval_late'])==1 for r in rows if int(r['label'])==1),
            possible_late=sum(float(r['interval_late'])>0 for r in rows if int(r['label'])==1),
            support_width_median=float(np.median(gaps)),public_interval_auc=auc([float(r['interval_late']) for r in rows]))
    return output


class PriorityRule:
    """One public swap per batch in the original two-batch plan."""
    def __init__(self):
        self.batch=-1
        self.swaps=0
    def choose(self,state):
        from r20_6g_tsn.research.kj1_industrial_rules_v1 import two_batch_plan
        menu={p.action_id(g):g for g in state.legal_actions()}
        if not menu:
            return None
        b=state.tick//p.air.CYCLE
        if self.batch!=b:
            self.batch=b
            self.plan=list(map(p.action_id,two_batch_plan(state,service_ties=True)))
            fractions={}
            for a,g in menu.items():
                _,end,nxt=windows(b,a%2)
                req=state.pending[g.ue]
                fractions[a]=mass(req.low_us+20000,req.high_us+20000,end,nxt-1)
            used={a//2 for a in self.plan}
            for k,ref in enumerate(self.plan):
                eligible=[a for a in menu if a%2==ref%2 and a//2 not in used and
                          fractions[a]>=.5 and fractions[a]>fractions[ref]]
                if eligible:
                    self.plan[k]=min(eligible,key=lambda a:(-fractions[a],a))
                    self.swaps+=1
                    break
        return next((menu[a] for a in self.plan if a in menu),None)


def repeated(d):
    ctrl=PriorityRule()
    ep=p.Episode(p.PROFILE,p.source(d['seed']),ctrl,p.CLOCK)
    while not ep.complete:
        ep.step()
    result=ep.result()
    assert all(ok for m,(_,ok) in result.items() if m.periodic)
    before={(r[0],r[1]) for r in d['messages'] if r[0]>=12 and r[-1]}
    after={(m.ue,m.seq) for m,(_,ok) in result.items() if not m.periodic and ok}
    return dict(swaps=ctrl.swaps,saved=sorted(after-before),lost=sorted(before-after),
                grants=len(ep.grant_log),empty=ep.runtime.resource['empty_dg'])


def main():
    torch.set_num_threads(1)
    models={}
    run=json.loads((ART/'run.json').read_text())
    for rep in old.REPLICAS:
        for name in ('bc','no_vq','vq'):
            path=ART/f'{name}_{rep}.pt'
            assert old.sha(path)==run['weights'][path.name]
            model=Net()
            model.load_state_dict(torch.load(path,weights_only=True))
            models[rep,name]=model.eval()
    summaries=defaultdict(Counter)
    branches={}
    repeat={}
    score=ART/'deadline_scores.csv.gz'
    with ExitStack() as stack:
        def writer(path,header):
            out=csv.writer(stack.enter_context(gzip.open(path,'wt',encoding='utf8',newline='')))
            out.writerow(header.split())
            return out
        sw=writer(score,'seed rep arm batch ue position head_seq head_due lo hi tx exit sent_seq label interval_late empty late timely bc_empty bc_late bc_timely')
        ww=writer(ART/'deadline_windows.csv.gz','seed rep arm batch ue seq position due_lo due_hi actual_due exit_now earliest_next public_fraction last_batch selected eventually_timely')
        raw=stack.enter_context(gzip.open(ART/'heldout_traces.jsonl.gz','rt'))
        for line in raw:
            d=json.loads(line)
            if d['arm'] not in ('rule','vq','no_vq'):
                continue
            c,branch=analyze(d,models,sw,ww)
            key=f"{d['replica']}/{d['arm']}"
            summaries[key].update(c)
            branches[f"{d['seed']}/{key}"]=branch
            if d['arm']=='rule':
                repeat[d['seed']]=repeated(d)
    old.write_json(ART/'deadline_diagnosis.json',dict(scores=score_summary(score),windows=summaries,branches=branches,repeated_on_rule=repeat))


if __name__=='__main__':
    main()
