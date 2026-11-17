from collections import Counter
from fractions import Fraction as F
from time import monotonic

from .run import OUT as SOURCE, PRE, TAPES, PROTO, base, prior, load, dump, specifications, bindings, same, check_prefix, KEYS
from .runtime import trial
from ..g8_three_arm_mvp_v1.core import BASE, ROOT, read, write, sha
from ..g8_three_arm_mvp_v1.run import verify, seal
from ..g8_relation_table_v1_2.run import restore
from ..g8_public_contract_rule_v1.run import rational
from ..stage8c4n.structure import safety
from ...structured_rl.contracts import make_contract
from ...model.config import load_model_config

OUT=BASE/'artifacts/g8_actual_continuation_review_v1'


def independent(tr,end,left=0):
    avg=time=F(0)
    rates=[]
    total=good=sat=0
    amounts={}
    for fid in ('A0','A1','B0','B1'):
        c=make_contract(fid,fid[0])
        pp=[p for p in tr['packet_outcomes'] if p['flow']==fid]
        cohort=[p for p in pp if left<p['deadline']<=end]
        n=len(cohort)
        missed=sum(p['delivery'] is None or p['delivery']>p['deadline'] for p in cohort)
        rate=F(missed,n)
        rates.append(rate)
        avg+=max(F(0),rate-c.epsilon)/4
        ok=rate<=c.epsilon
        if c.has_time:
            events=[]
            for p in pp:
                ontime=p['delivery'] is not None and p['delivery']<=p['deadline']
                assert ontime==p['on_time']
                if ontime and p['delivery']<=end:events.append((p['delivery'],0))
                if not ontime and p['deadline']<=end:events.append((p['deadline'],1))
            cursor=0
            first=None
            u=0
            for tick,kind in sorted(events)+[(end,2)]:
                if first is not None:u+=max(0,tick-max(cursor,left,first+c.survival_ticks+1))
                cursor=tick
                if kind==0:first=None
                elif kind==1 and first is None:first=tick
            amounts[fid]=u
            time+=max(F(0),F(u,end-left)-c.eta)/2
            ok=ok and F(u,end-left)<=c.eta
        total+=n
        good+=n-missed
        sat+=ok
    return dict(business_J=avg+time,average_excess=avg,time_excess=time,worst_flow_miss=max(rates),
                on_time_ratio=F(good,total),satisfied_ratio=F(sat,4)),amounts


def audit(tr,tape,model,spec):
    assert tr['full_FLUSH'] and tr['decisions']==len(tr['actions'])==128
    assert len(tr['packet_outcomes'])==len(tape['packets'])==78
    attempts={(a['packet_id'],a['number']):a for a in tr['radio_attempts']}
    assert len(attempts)==len(tr['actual_decodes'])==tr['metrics']['attempts']
    for event in tr['actual_decodes']:
        assert event['success']==tape['private_TB_outcomes'][event['packet_id']][event['attempt']-1]
        assert event['success']==attempts[event['packet_id'],event['attempt']]['success']
    generations={q['packet_id']:q['generation_tick'] for q in tape['packets']}
    decisions=0
    for j,row in enumerate(tr['actions']):
        obs,ctx=restore(row['observation'],row['context'])
        view=safety(model,obs,ctx,use_dominance=False)
        assert list(view.actions)==row['actions'] and list(view.h_mask)==row['legal']
        legal=[a for a,ok in zip(row['actions'],row['legal']) if ok]
        assert row['action'] in legal
        assert all(v.watermark<=ctx.tick for v in obs.flows)
        assert all(q['generation']<=ctx.tick and generations[q['packet_id']]==q['generation'] for q in row['history'])
        for f in ctx.feedback_history:
            assert f.tick<=ctx.tick
            a=attempts[f.packet_id,f.attempt]
            assert f.tick==a['feedback_tick'] and f.success==a['success']
        if len(legal)==1:expected=legal[0]
        else:
            vv=row['vectors']
            deadlines={q.packet_id:q.deadline_tick for q in ctx.candidates}
            idx=min((k for k,ok in enumerate(row['legal']) if ok),
                    key=lambda k:(F(vv[k][0])+F(vv[k][1]),deadlines.get(row['actions'][k],10**30),row['actions'][k]))
            expected=row['actions'][idx]
        assert row.get('baseline_action',row['action'])==expected
        if spec['kind']=='factorial':
            delta=j-spec['decision']
            if delta==0:expected=spec['first_action']
            elif 0<delta<12 and spec['tail']=='EDF12':
                deadlines={q.packet_id:q.deadline_tick for q in ctx.candidates}
                expected=min(legal,key=lambda a:(deadlines.get(a,10**30),a))
            assert row['action']==expected
        elif not 0<=j-spec['decision']<spec['length']:
            assert row['action']==expected
        decisions+=1
    check_prefix(tr,base(spec['index']),spec['decision'])
    return len(attempts),decisions


def main():
    assert not OUT.exists() and read(SOURCE/'decision.json')['execution_passed']
    frozen=dict(read(SOURCE/'delivery_manifest.json')['bindings'])
    verify(frozen)
    write(OUT/'entry.json',dict(bindings=frozen,training=False,G8_original=False))
    start=monotonic()
    roots,specs,plans=specifications()
    lookup={s['id']:s for s in specs+plans}
    rows=read(SOURCE/'outcomes.json')
    assert len(rows)==len(lookup)==498 and len({r['id'] for r in rows})==498
    model=load_model_config(require_verified_gates=False)
    tapes=read(TAPES)
    decodes=histories=0
    cached={}
    results=[]
    for no,row in enumerate(rows):
        spec=lookup[row['id']]
        path=ROOT/row['path']
        assert sha(path)==row['sha256']
        # Reused baseline traces are checked once; each root's cutoff remains checked.
        if row['reused']:
            if row['index'] not in cached:
                tr=base(row['index'])
                n,h=audit(tr,tapes[row['index']],model,spec)
                decodes+=n;histories+=h
                cached[row['index']]=tr
            tr=cached[row['index']]
            check_prefix(tr,tr,spec['decision'])
        else:
            tr=load(path)
            n,h=audit(tr,tapes[row['index']],model,spec)
            decodes+=n;histories+=h
        full,u=independent(tr,tr['metrics']['accounting_tick'])
        prefix,_=independent(tr,spec['end'])
        post,_=independent(tr,tr['metrics']['accounting_tick'],32*30720)
        for part,value in (('full',full),('prefix',prefix),('post32ms',post)):
            assert value=={k:F(v) for k,v in row[part].items() if k in KEYS}, (row['id'],part)
        for fid,amount in u.items():
            assert amount==next(v for v in tr['metrics']['flows'] if v['flow']==fid)['U_ticks']
        if spec['kind']=='plan' and spec['length']==4:same(tr,prior(spec['index']))
        results.append(dict(id=row['id'],passed=True))
        if (no+1)%100==0:print(dict(checked=no+1,total=498,seconds=round(monotonic()-start,3)),flush=True)
    chosen=[]
    for i,offset,tail,baseline in ((0,0,'recent',False),(39,8,'EDF12',True)):
        chosen.append(next(s for s in specs if s['index']==i and s['offset']==offset and s['tail']==tail
                           and (s['first_action']==s['root']['action'])==baseline))
    twelve=[s for s in plans if s['length']==12]
    chosen += [twelve[0],twelve[-1]]
    for spec in chosen:
        replay=trial(tapes[spec['index']],spec)
        row=next(r for r in rows if r['id']==spec['id'])
        same(replay,load(ROOT/row['path']))
        dump(OUT/'replays'/f'{spec["id"]}.json.gz',replay)
    write(OUT/'checks.json',results)
    write(OUT/'decision.json',dict(review_passed=True,cells=498,unique_complete_trajectories=418,
                                  actual_decodes_checked=decodes,causal_decisions=histories,
                                  fixed_full_replays=len(chosen),seconds=monotonic()-start,training=False,G8_original=False))
    seal(OUT,frozen)
    print(read(OUT/'decision.json'),flush=True)


if __name__=='__main__':main()
