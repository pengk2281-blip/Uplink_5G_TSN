"""Fixed-policy joint opportunity features vs exact teacher; never train RL.

O is expected service under a forced action followed by a *fixed* H-protected
EDF rule. No Bellman maximum is used in the feature generator. Coordinates in
each row come from ONE common causal policy; they are not independent maxima.
"""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
import sys
from time import perf_counter
import tracemalloc

ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'artifacts/stage8c_guidance'
sys.path.insert(0,str(ROOT/'research/stage8c2'))
from exact_control import ExactWindow,Packet,frozen_inputs


def h_values(w,k,state,j):
    p=w.packets[j];a,r,ok=state[j]
    if ok:return (0,0)
    def maximum(first):
        best=0
        for l in range(first,len(w.ops)):
            s,d=w.ops[l]
            if a>=w.timing.max_attempts or s<r or w.timing.delivery(s,d)>p.deadline:continue
            h=1;next_ready=s+d+w.timing.decode+w.timing.feedback+w.timing.preparation
            if a+1<w.timing.max_attempts and any(s2>=next_ready and w.timing.delivery(s2,d2)<=p.deadline for s2,d2 in w.ops[l+1:]):h=2
            best=max(best,h)
        return best
    return maximum(k),maximum(k+1)


def tier(w,k,state,j):
    now,skip=h_values(w,k,state,j)
    return 0 if now>0 and skip==0 else 1 if now==2 and skip<2 else 2


def protected(w,k,state):
    legal=w.legal(k,state)
    if not legal:return (None,)
    least=min(tier(w,k,state,j) for j in legal)
    return tuple(j for j in legal if tier(w,k,state,j)==least) if least<2 else (*legal,None)


class Opportunity:
    def __init__(self,w,horizon=4):
        self.w,self.horizon=w,horizon;self.nodes=0
        @lru_cache(None)
        def follow(k,state,end):
            self.nodes+=1
            if k==end:return w.service(state)
            candidates=[j for j in protected(w,k,state) if j is not None]
            a=min(candidates,key=lambda j:(w.packets[j].deadline,w.packets[j].packet_id)) if candidates else None
            return forced(k,state,a,end)
        @lru_cache(None)
        def forced(k,state,a,end):
            if a is None:return follow(k+1,state,end)
            good=follow(k+1,w.branch(k,state,a,True),end)
            bad=follow(k+1,w.branch(k,state,a,False),end)
            p=w.timing.failure
            return tuple((1-p)*x+p*y for x,y in zip(good,bad))
        self.follow,self.forced=follow,forced

    def row(self,k,state,a):return self.forced(k,state,a,min(len(self.w.ops),k+self.horizon))
    def select(self,k,state,weights):
        opts=protected(self.w,k,state)
        vals=[(sum(z*x for z,x in zip(weights,self.row(k,state,a))),a) for a in opts]
        best=max(v for v,a in vals)
        return next(a for v,a in vals if v==best)


def teacher(w,weights,use_H=False):
    @lru_cache(None)
    def visit(k,state):
        if k==len(w.ops):return sum(z*x for z,x in zip(weights,w.service(state)))
        return max(values(k,state).values())
    def values(k,state):
        options=protected(w,k,state) if use_H else (*w.legal(k,state),None)
        p=w.timing.failure
        return {a:visit(k+1,state) if a is None else
                (1-p)*visit(k+1,w.branch(k,state,a,True))+p*visit(k+1,w.branch(k,state,a,False)) for a in options}
    return visit,values


def raw(w,k,state,weights,H=False):
    legal=[j for j in (protected(w,k,state) if H else w.legal(k,state)) if j is not None]
    return min(legal,key=lambda j:(-weights[w.packets[j].flow],w.packets[j].deadline,w.packets[j].packet_id)) if legal else None


def value_of_rule(w,weights,select):
    @lru_cache(None)
    def visit(k,state):
        if k==len(w.ops):return sum(z*x for z,x in zip(weights,w.service(state)))
        a=select(k,state)
        if a is None:return visit(k+1,state)
        p=w.timing.failure
        return (1-p)*visit(k+1,w.branch(k,state,a,True))+p*visit(k+1,w.branch(k,state,a,False))
    return visit(0,w.initial)


def named(w,a):return 'idle' if a is None else w.packets[a].packet_id


def analyse(w,weights,label,full=False):
    oracle,values=teacher(w,weights);hv,hvalues=teacher(w,weights,True);O=Opportunity(w)
    optimal=oracle(0,w.initial);root=values(0,w.initial);hoptimal=hv(0,w.initial)
    selections=dict(raw_Z=raw(w,0,w.initial,weights),Z_plus_H=raw(w,0,w.initial,weights,True),
                    Z_plus_H_plus_O=O.select(0,w.initial,weights))
    rows={}
    for name,a in selections.items():
        v=root[a]
        rows[name]=dict(action=named(w,a),optimal_action_member=v==optimal,first_action_regret=str(optimal-v),
            H_oracle_optimal_member=a in hvalues(0,w.initial) and hvalues(0,w.initial)[a]==hoptimal)
        if full:
            select=(lambda k,s:raw(w,k,s,weights)) if name=='raw_Z' else (lambda k,s:raw(w,k,s,weights,True)) if name=='Z_plus_H' else (lambda k,s:O.select(k,s,weights))
            score=value_of_rule(w,weights,select)
            rows[name].update(full_policy_value=str(score),full_policy_regret=str(optimal-score))
    return dict(label=label,weights=list(map(str,weights)),deadlines=[p.deadline for p in w.packets],
        initial_attempts=[p.attempts for p in w.packets],opportunities=len(w.ops),exact_value=str(optimal),
        H_constrained_exact_value=str(hoptimal),teacher_states=oracle.cache_info().currsize,
        first_action_values={named(w,a):str(v) for a,v in root.items()},rules=rows,
        O_joint_service_rows={named(w,a):list(map(str,O.row(0,w.initial,a))) for a in protected(w,0,w.initial)},
        H={p.packet_id:list(h_values(w,0,w.initial,j)) for j,p in enumerate(w.packets)})


def main():
    t=frozen_inputs();checks=[]
    def check(n,b):
        checks.append(dict(name=n,passed=bool(b)))
        if not b:raise AssertionError(n)
    strict_w=ExactWindow(t,[Packet('A',0,deadline=61440),Packet('B',1,deadline=56400),Packet('C',2,deadline=56400)],t.opportunities(60000))
    weights=(F(11,10),F(1),F(1));strict=analyse(strict_w,weights,'strict_C1',full=True)
    check('strict H identical across packets',all(h==[2,2] for h in strict['H'].values()))
    check('strict raw/H first choose A',strict['rules']['raw_Z']['action']==strict['rules']['Z_plus_H']['action']=='A')
    check('fixed EDF joint opportunity explains strict B/C choice',strict['rules']['Z_plus_H_plus_O']['action'] in ('B','C'))
    # Source of the coordinate separation, not a claim of a new debt queue.
    check('B/C share three nominal slots but need four disjoint reserve slots',
          sum(t.delivery(*op)<=56400 for op in strict_w.ops)==3)
    horizon=[]
    for L in (1,2,3,4):
        O=Opportunity(strict_w,L);a=O.select(0,strict_w.initial,weights)
        horizon.append(dict(opportunities=L,action=named(strict_w,a),rows={named(strict_w,j):list(map(str,O.row(0,strict_w.initial,j))) for j in protected(strict_w,0,strict_w.initial)}))
    print(json.dumps(dict(phase='strict_and_horizon',strict_rules=strict['rules'],horizon=[(r['opportunities'],r['action']) for r in horizon])),flush=True)
    rows=[]
    for n in (2,3):
        for L in (3,4):
            ops=t.opportunities(60000)[:L]
            for cuts in product(range(1,L+1),repeat=n):
                for high in (0,1):
                    z=tuple(F(11,10) if j==high else F(1) for j in range(n))
                    for initial_attempt in (0,1):
                        pp=[Packet(chr(65+j),j,deadline=t.delivery(*ops[cuts[j]-1]),attempts=initial_attempt if j==0 else 0) for j in range(n)]
                        w=ExactWindow(t,pp,ops)
                        rows.append(analyse(w,z,f'n{n}-L{L}-cuts{cuts}-high{high}-attempt{initial_attempt}'))
            print(json.dumps(dict(phase='enumeration',flows=n,opportunities=L,completed=len(rows))),flush=True)
    summary={}
    for rule in ('raw_Z','Z_plus_H','Z_plus_H_plus_O'):
        summary[rule]=dict(states=len(rows),optimal_action_agreement=sum(r['rules'][rule]['optimal_action_member'] for r in rows),
            H_oracle_action_agreement=sum(r['rules'][rule]['H_oracle_optimal_member'] for r in rows),
            mean_first_action_regret=str(sum(F(r['rules'][rule]['first_action_regret']) for r in rows)/len(rows)),
            max_first_action_regret=str(max(F(r['rules'][rule]['first_action_regret']) for r in rows)))
    check('bounded fixed opportunity improves agreement over Z+H',summary['Z_plus_H_plus_O']['optimal_action_agreement']>summary['Z_plus_H']['optimal_action_agreement'])
    check('bounded fixed opportunity reduces regret over Z+H',F(summary['Z_plus_H_plus_O']['mean_first_action_regret'])<F(summary['Z_plus_H']['mean_first_action_regret']))
    check('feature is actual joint policy vector, not per-flow maximum',
          all(sum(F(x) for x in rr)<=len(strict_w.ops) for rr in strict['O_joint_service_rows'].values()))
    # Complexity records use all same deadlines and no stochastic samples.
    complexity=[]
    for n in (1,2,3,4,5):
        for L in (2,4,6):
            ops=t.opportunities(100000)[:L];dd=t.delivery(*ops[-1]);w=ExactWindow(t,[Packet(str(j),j,deadline=dd) for j in range(n)],ops)
            z=tuple(F(1) for _ in range(n))
            tracemalloc.start();start=perf_counter();tv,_=teacher(w,z);val=tv(0,w.initial)
            seconds=perf_counter()-start;_,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
            O=Opportunity(w);tracemalloc.start();start=perf_counter();a=O.select(0,w.initial,z)
            oseconds=perf_counter()-start;_,opeak=tracemalloc.get_traced_memory();tracemalloc.stop()
            complexity.append(dict(flows=n,opportunities=L,root_actions=n+1,DP_states=tv.cache_info().currsize,DP_seconds=seconds,DP_peak_bytes=peak,
                O_nodes=O.nodes,O_seconds=oseconds,O_peak_bytes=opeak,exact_value=str(val),O_action=named(w,a)))
        print(json.dumps(dict(phase='complexity',flows=n,DP_states=[r['DP_states'] for r in complexity if r['flows']==n])),flush=True)
    check('DP state growth quantified, not RL superiority proof',complexity[-1]['DP_states']>complexity[0]['DP_states'])
    result=dict(id='STAGE8C3-OPPORTUNITY-EVIDENCE-v1',passed=True,checks=checks,check_count=len(checks),
        strict=strict,horizon_probe=horizon,enumeration=rows,summary=summary,complexity=complexity,
        state_count=len(rows),training=False,teacher_used_to_generate_O=False,
        O_definition='forced first action + fixed causal H-protected EDF continuation, max four opportunities, expected model branches',
        feature_dim='one expected service coordinate per known flow per candidate action; no full polytope',
        grid_pre_registered=True,weights_not_searched=True,feedback_known_before_next_step=True,
        oracle_comparison='root action values use common exact optimal causal continuation; ties count as agreement; full policy only strict case',
        limitation='finite known-packet states, absent background CQF contention; not held-out performance or global novelty')
    (OUT/'opportunity_evidence.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(passed=True,checks=len(checks),states=len(rows),summary=summary)),flush=True)

if __name__=='__main__': main()
