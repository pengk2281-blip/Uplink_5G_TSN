"""Freeze pure projections before evaluating any counterfactual objective."""
from collections import Counter, defaultdict
from fractions import Fraction as F
from pathlib import Path
from time import monotonic, perf_counter_ns
from unittest.mock import patch
import hashlib
import json

from ..g8_three_arm_mvp_v1.core import BASE, ROOT, read, write, sha
from ..g8_three_arm_mvp_v1.run import verify, seal
from ..g8_relation_table_v1_2.run import restore
from ..g8_public_contract_rule_v1 import run as ec
from ..g8_public_arrival_lookahead_v1 import model as am
from ..g8_public_arrival_lookahead_v1.run import PRE, past_metadata
from ..g8_public_arrival_lookahead_v1.review import receiver_laws
from ..g8_within_run_drift_v1.close import OUT as PARENT
from ...model.config import load_model_config

OUT=BASE/'artifacts/g8_action_sensitivity_v1'
PROTO=BASE/'docs/G8_ACTION_SENSITIVITY_V1_PROTOCOL.md'
FINDINGS=BASE/'docs/G8_ACTION_SENSITIVITY_FINDINGS_20261015.md'
MODES=('baseline','rate_half','rate_double','A_share_25','A_share_50','A_share_75',
       'cluster','spread','active_0','active_1','hindsight_arrivals')


def key(r):return r['group'],r['world'],r['tape'],r['index']


def causal_counts(history,now,flows,window):
    assert all(p['generation']<=now for p in history),'future arrival in causal history'
    assert len({p['packet_id'] for p in history})==len(history)
    cc={v.contract.flow_id:v.contract for v in flows}
    assert all(p['flow_id'] in cc for p in history)
    count=Counter(p['flow_id'] for p in history if max(0,now-window)<p['generation']<=now)
    total=sum(count.values());a=sum(n for f,n in count.items() if cc[f].has_time)
    return dict(window_ticks=min(now,window),counts={f:count[f] for f in sorted(cc)},
                total=total,A_share=str(F(a,total)) if total else None,
                recently_active_flows=len(count),registered_flows=len(cc))


def projections(r,model,trace):
    obs,ctx=restore(r['observation'],r['context'])
    p=am.Lookahead(model,obs,ctx,r['history'],8,True)
    now=ctx.tick;last=p.ops[7].start_tick;cc={v.contract.flow_id:v.contract for v in obs.flows}
    base=[(q['flow_id'],q['generation']) for q in p.forecasts]
    pairs={'baseline':base}
    for name,mul in (('rate_half',F(2)),('rate_double',F(1,2))):
        vv=[]
        for source in p.forecast_sources:
            gap=F(source['interval'])*mul;assert gap.denominator==1
            gap=int(gap);g=source['observations'][-1]+gap
            while g<=now:g+=gap
            while g<=last:vv.append((source['flow'],g));g+=gap
        pairs[name]=sorted(set(vv),key=lambda q:(q[1],q[0]))
    aa=sorted(f for f,c in cc.items() if c.has_time);bb=sorted(set(cc)-set(aa))
    times=sorted(g for _,g in base)
    for percentage in (25,50,75):
        n=(len(times)*percentage+50)//100;counts=Counter();vv=[]
        # Balanced deterministic class assignment, exact nearest feasible total.
        for j,g in enumerate(times):
            pool=aa if (j+1)*n//max(1,len(times))>j*n//max(1,len(times)) else bb
            cls='A' if pool==aa else 'B';fid=pool[counts[cls]%len(pool)];counts[cls]+=1;vv.append((fid,g))
        pairs[f'A_share_{percentage}']=vv
    pairs['cluster']=[(f,now+1) for f,_ in base]
    pairs['spread']=[(f,now+max(1,(j+1)*(last-now)//max(1,len(base)))) for j,(f,_) in enumerate(base)]
    pairs['active_0']=[q for q in base if q[0] in ('A0','B0')]
    pairs['active_1']=[q for q in base if q[0] in ('A1','B1')]
    pairs['hindsight_arrivals']=[(q['flow'],q['generation']) for q in trace['packet_outcomes'] if now<q['generation']<=last]
    result={}
    for mode in MODES:
        vv=sorted(pairs[mode],key=lambda q:(q[1],q[0]))
        result[mode]=[dict(packet_id=f'projection/{j:03d}/{f}/{g}',flow_id=f,generation=g,
                           deadline=g+cc[f].deadline,payload=cc[f].payload) for j,(f,g) in enumerate(vv)]
        assert all(now<q['generation']<=last for q in result[mode])
        assert len({q['packet_id'] for q in result[mode]})==len(result[mode])
    assert all(len(result[m])==len(base) for m in ('cluster','spread','A_share_25','A_share_50','A_share_75'))
    # IDs are model tie-break inputs. Baseline retains exact prior IDs; all modes
    # use a common canonical ID for identical (flow,time,occurrence) packets.
    for mode,vv in result.items():
        seen=Counter()
        for q in vv:
            f,g=q['flow_id'],q['generation'];ordinal=seen[f,g];seen[f,g]+=1
            q['packet_id']=f'forecast/{f}/{g}' if ordinal==0 else f'forecast/{f}/{g}/copy{ordinal}'
    return result,dict(end=p.end,last_start=last,sources=p.forecast_sources)


def problem(model,r,forecast):
    obs,ctx=restore(r['observation'],r['context'])
    with patch.object(am,'predict',return_value=(forecast,[])):
        p=am.Lookahead(model,obs,ctx,[],8,True)
    return p,ctx


def signature(actions,legal,vectors):
    costs=[F(v[0])+F(v[1]) for v in vectors];ids=[j for j,x in enumerate(legal) if x]
    return [(actions[a],actions[b],(costs[a]>costs[b])-(costs[a]<costs[b])) for z,a in enumerate(ids) for b in ids[z+1:]]


def review(model,inputs,rows):
    indexed={(tuple(row['key']),row['mode']):row for row in rows};checks=leaves=0;counts=0
    # Fixed first/last state in each predeclared sample group, all modes.
    selected=set()
    for group in ('warning','broad'):
        rr=[r for r in inputs if r['group']==group]
        selected.update((key(rr[0]),key(rr[-1])))
    for r in inputs:
        obs,ctx=restore(r['observation'],r['context']);h=r['history'];now=ctx.tick
        s=causal_counts(h,now,obs.flows,8*model.ticks_per_ms)
        assert s==r['causal_summary']
        direct=[p for p in h if max(0,now-8*model.ticks_per_ms)<p['generation']<=now]
        assert s['total']==len(direct)
        try:causal_counts([*h,dict(h[0],packet_id='future',generation=now+1)],now,obs.flows,8*model.ticks_per_ms)
        except AssertionError:counts+=1
        else:raise AssertionError('future rejection absent')
        for mode in MODES:
            row=indexed[key(r),mode]
            if row['status']!='complete':continue
            p,ctx=problem(model,r,r['projections'][mode]);v=tuple(tuple(map(F,x)) for x in row['vectors'])
            assert row['action']==am.choose_action(p,v,ctx)
            assert row['signature']==ec.rational(signature(row['actions'],row['legal'],v))
            if key(r) in selected:
                laws=p.calculate(keep_laws=True);ref,n=receiver_laws(p)
                assert laws==ref;leaves+=n
                # Independent terminal positive-part integration.
                for j,law in enumerate(ref):
                    avg=tim=F(0)
                    for w,x,u in law:
                        for i,f in enumerate(obs.flows):
                            N=f.N+p.q[i];M=f.M+p.q[i]-x[i]
                            avg+=w*max(F(0),F(M,N)-f.contract.epsilon)/len(obs.flows) if N else 0
                            if f.contract.has_time:
                                prior=f.U
                                if f.first_missed_deadline is not None:
                                    prior+=max(0,ctx.tick-max(f.watermark,f.first_missed_deadline+f.contract.survival_ticks+1))
                                U=prior+u[i] if p.view.time_masks[i] else f.U+ctx.tick-f.watermark
                                tim+=w*max(F(0),F(U,p.end)-f.contract.eta)/sum(v.contract.has_time for v in obs.flows)
                    assert (avg,tim)==v[j][:2]
                checks+=1
    return dict(independent_distributions=checks,receiver_terminal_branches=leaves,
                all_saved_choices_and_ranks_verified=True,future_rejection_checks=counts)


def main():
    assert not OUT.exists()
    frozen=dict(read(PARENT/'delivery_manifest.json')['bindings']);verify(frozen)
    for path in (PARENT/'delivery_manifest.json',PROTO,*sorted(Path(__file__).parent.glob('*.py'))):
        frozen[path.relative_to(ROOT).as_posix()]=sha(path)
    write(OUT/'entry.json',dict(bindings=frozen,protocol_sha256=sha(PROTO),training=False,G8_original=False))
    start=monotonic()
    try:
        model=load_model_config(require_verified_gates=False);inputs=[];traces={}
        def tr(world,tape):
            k=world,tape
            if k not in traces:traces[k]=read(ec.OUT/'runs'/world.replace('/','_')/'EC'/f'tape{tape}.json')
            return traces[k]
        for r in read(PRE/'public_inputs.json'):inputs.append(dict(r,group='warning'))
        absent=[]
        for tape in range(40):
            trace=tr('1/10',tape)
            for lo,hi in ((8,32),(32,56)):
                for index,row in enumerate(trace['actions']):
                    if not lo*model.ticks_per_ms<=row['tick']<hi*model.ticks_per_ms:continue
                    fid={p['packet_id']:p['flow_id'] for p in row['context']['candidates']}
                    if len({fid[a] for a,ok in zip(row['actions'],row['legal']) if ok and a!='idle'})<2:continue
                    obs,_=restore(row['observation'],row['context'])
                    inputs.append(dict(group='broad',world='1/10',tape=tape,index=index,
                                       observation=row['observation'],context=row['context'],history=past_metadata(trace,obs,model)))
                    break
                else:absent.append(dict(tape=tape,bin=[lo,hi]))
        for r in inputs:
            obs,ctx=restore(r['observation'],r['context'])
            r['projections'],r['forecast_metadata']=projections(r,model,tr(r['world'],r['tape']))
            r['causal_summary']=causal_counts(r['history'],ctx.tick,obs.flows,8*model.ticks_per_ms)
            r['candidate_UE_lower_bound']=len({p.ue_id for p in ctx.candidates})
        write(OUT/'inputs.json',inputs)
        write(OUT/'input_freeze.json',dict(sha256=sha(OUT/'inputs.json'),objectives_started=False,
              counts=dict(Counter(r['group'] for r in inputs)),empty_public_selection_bins=absent,modes=MODES))
        rows=[]
        for n,r in enumerate(inputs):
            for mode in MODES:
                begin=perf_counter_ns()
                try:
                    p,ctx=problem(model,r,r['projections'][mode]);vv=p.calculate();action=am.choose_action(p,vv,ctx)
                    row=dict(key=key(r),mode=mode,status='complete',action=action,actions=p.view.actions,
                             legal=p.view.h_mask,vectors=ec.rational(vv),signature=ec.rational(signature(p.view.actions,p.view.h_mask,vv)),
                             forecast_count=len(p.forecasts),packets=len(p.pp),nodes=p.calls)
                except AssertionError as exc:
                    if str(exc) not in ('complete forecast packet budget','complete forecast node budget'):raise
                    row=dict(key=key(r),mode=mode,status='unknown_limit',error=str(exc))
                row['elapsed_ns']=perf_counter_ns()-begin;rows.append(row)
            if n%16==0:print('Completed frozen states',n+1,'/',len(inputs),flush=True)
        write(OUT/'rows.json',ec.rational(rows));assert sha(OUT/'inputs.json')==read(OUT/'input_freeze.json')['sha256']
        result={};lookup={(tuple(x['key']),x['mode']):x for x in rows}
        for group in ('warning','broad'):
            result[group]={}
            for mode in MODES:
                totals=Counter();examples=[]
                for r in inputs:
                    if r['group']!=group:continue
                    old=lookup[key(r),'baseline'];new=lookup[key(r),mode]
                    if old['status']!='complete' or new['status']!='complete':totals['unknown']+=1;continue
                    totals['complete']+=1
                    changed=old['action']!=new['action'];totals['choice_changes']+=changed
                    costs={a:F(v[0])+F(v[1]) for a,v in zip(new['actions'],new['vectors'])}
                    strict=costs[old['action']]>costs[new['action']];totals['strict_choice_changes']+=strict
                    inverted=any(a[2]*b[2]<0 for a,b in zip(old['signature'],new['signature']))
                    totals['strict_pair_inversions']+=inverted
                    totals['any_rank_changes']+=old['signature']!=new['signature']
                    totals['projected_packet_count']+=new['forecast_count']
                    if changed:examples.append(dict(key=key(r),old=old['action'],new=new['action'],
                         model_cost_gain=str(costs[old['action']]-costs[new['action']]),strict=strict))
                result[group][mode]=dict(**totals,examples=examples)
        write(OUT/'analysis.json',result)
        reviewed=review(model,inputs,rows);write(OUT/'review.json',reviewed)
        # Prior A8 base agreement is an additional, independent old-result link.
        prior=read(BASE/'artifacts/g8_public_arrival_lookahead_probe_v1/selections.json');matches=0
        for r in inputs:
            if r['group']!='warning':continue
            s=next(v for v in prior if (v['world'],v['tape'],v['mode'])==(r['world'],r['tape'],'A8'))
            row=lookup[key(r),'baseline'];assert row['action']==s['action'] and row['vectors']==s['expected_vectors'];matches+=1
        write(OUT/'decision.json',dict(completed=True,states=len(inputs),queries=len(rows),
             complete=sum(r['status']=='complete' for r in rows),unknown=sum(r['status']!='complete' for r in rows),
             distinct_public_states=len({hashlib.sha256(json.dumps([r['observation'],r['context']],sort_keys=True).encode()).hexdigest() for r in inputs}),
             prior_A8_root_matches=matches,seconds=monotonic()-start,new_environment_executions=0,
             new_training=False,G8_original=False,**reviewed))
        print(read(OUT/'decision.json'),flush=True)
    except BaseException as exc:write(OUT/'failure.json',dict(error=repr(exc)));raise
    finally:seal(OUT,frozen)


if __name__=='__main__':main()
