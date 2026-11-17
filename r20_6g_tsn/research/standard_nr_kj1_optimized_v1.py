"""Decision-preserving implementation reductions for the frozen K-J1 actors.

No action truncation: globally occupied rectangles are rejected once, and a
lexicographic rule computes continuation values only for its maximum first-key
ties. The underlying algorithms, input root and two-ms horizon stay unchanged.
"""
import math
import time
from functools import lru_cache
import tracemalloc
from r20_6g_tsn.research import standard_nr_kj1_controllers_v1 as A
from r20_6g_tsn.research import standard_nr_kj1_public_model_v1 as M
from r20_6g_tsn.research.standard_nr_kj1_minimal_preflight_v1 import MS,PREP,EDGES,Grant,span


class OptimizedPublicModel(M.Kj1PublicModel):
    @lru_cache(maxsize=512)
    def actions(self,state,end):
        if state.tick>=end:return ()
        f=state.token[0]
        if self._has_due(state,state.tick):
            return (A.Action(f'drain_public:{state.tick}:{len(f.pending)}','advance',payload=(('next_tick',state.tick),)),)
        option=self._occasion(state.tick);result=[]
        if option and f.used<8:
            epoch,name,_=option;existing=M._public_grants(state)
            shapes=[(epoch,sl,s,rb,w) for sl,s,rb,w in self.shapes]
            shapes.extend((epoch+1,0,3,rb,w) for rb,w in [(36,12)]+[(x,2) for x in range(36,48,2)])
            usable=[]
            for te,sl,s,rb,w in shapes:
                start,finish=span(te,sl,s);k2=2*te+sl-2*epoch
                if finish+M.DECODE>end or start-span(epoch,0,{'first':0,'middle':8,'late':12}[name])[1]<PREP or k2 not in (0,1,2):continue
                if sl==1 and s==2 and (rb==0 or(rb==12 and te%2==0)):continue
                if any(max(x.interval[0],start)<min(x.interval[1],finish) and
                       max(x.rb,rb)<min(x.rb+x.width,rb+w) for x in existing):continue
                usable.append((te,sl,s,rb,w,k2))
            for c in state.cohorts:
                if c.status=='complete':continue
                if c.status=='recovery' and not c.birth_support:raise M.UnsupportedPublicBelief('ambiguous failed TB existence has no registered posterior')
                for te,sl,s,rb,w,k2 in usable:
                    tbs=5 if w==2 else 32
                    if c.status=='recovery' and tbs!=c.recovery_tbs:continue
                    for ue in c.ue_ids:
                        pid=c.pid
                        if c.status!='recovery':
                            busy={x.pid for x in existing if x.ue==ue and x.interval[1]>state.tick}
                            choices=[p for p in range(1 if ue<4 else 0,16) if p not in busy]
                            if not choices:continue
                            pid=choices[0]
                        previous=[x for x in existing if x.ue==ue and x.pid==pid]
                        ndi=1-previous[-1].ndi if previous and c.status!='recovery' else c.ndi
                        ident=f'{state.tick}:{ue}:{te}:{sl}:{s}:{rb}:{w}:{pid}'
                        g=Grant(ident,ue,te,sl,s,rb,w,pid,ndi,epoch,name,k2)
                        if self._legal(state,g):break
                    else:continue
                    mode='retx' if c.status=='recovery' else'new'
                    payload=tuple((k,v) for k,v in g.__dict__.items() if k!='ue')+(('mode',mode),('rv',0))
                    result.append(A.Action(ident,'small' if w==2 else('recovery' if mode=='retx' else'full'),(g.ue,),payload))
        result.append(A.Action(f'advance:{state.tick}:{f.used}','advance',payload=(('next_tick',self._next_event(state,end)),)))
        return tuple(result)


def _primary(rule,feature):
    if rule.name=='R-H':return feature.expected_timely/feature.resource_fraction if feature.resource_fraction>0 else feature.expected_timely
    return feature.expected_timely+feature.expiry_pressure-feature.future_control_cost


def ranked_action(rule,model,state,end,meter,branches,terminal):
    menu=A._actions(model,state,end,meter)
    first=-math.inf;ties=[]
    for action in menu:
        feature=A._features(model,state,action,end,meter);key=_primary(rule,feature)
        if key>first:first=key;ties=[(action,feature)]
        elif key==first:ties.append((action,feature))
    best=None;rank=None;value=None
    for action,feature in ties:
        one=math.fsum(b.probability*(b.reward+terminal(b.next_state)) for b in branches(state,action))
        candidate=rule._rank(feature,one)
        if rank is None or candidate>rank:best,rank,value=action,candidate,one
    return best,rank,value,len(menu),len(ties)


class _FastRule:
    base=None
    def select(self,model,state,*,end_tick=None,budget=None):
        end=A._end(state,end_tick);meter=A._Meter(budget or A.SearchBudget());rule=self.base()
        def branches(s,a):
            values=A._branches(model,s,a,end,meter)
            for _ in values:meter.transition()
            return values
        def terminal(s):return A._terminal(model,s,end,meter)
        try:
            action,rank,value,count,ties=ranked_action(rule,model,state,end,meter,branches,terminal)
            return A.Decision(action,value,True,'COMPLETE_SHARED_MENU_RULE_EVALUATION',meter.finish(
                controller=rule.name,ranking=rank,optimality_claim=False,
                lossless_lexicographic_tie_evaluation=True,root_menu_count=count,first_key_ties=ties))
        except A.BudgetExhausted as error:
            return A.Decision(None,None,False,'INCOMPLETE_ENGINEERING_BUDGET',rule._incomplete_meter(meter,error,False))
        except BaseException:
            if meter.owns_trace and tracemalloc.is_tracing():tracemalloc.stop()
            raise


class OptimizedRH(_FastRule):base=A.RHController
class OptimizedRE(_FastRule):base=A.REController


class OptimizedP2:
    def select(self,model,state,*,end_tick=None,budget=None):
        end=A._end(state,end_tick);meter=A._Meter(budget or A.SearchBudget());rule=A.REController()
        memo={};policy={};cache={};tc={};active=set();best=None;bestvalue=None;fallback=None;completed=0;menu=()
        def terminal(s):
            if s not in tc:tc[s]=A._terminal(model,s,end,meter)
            return tc[s]
        def branches(s,a):
            key=s,a
            if key not in cache:
                cache[key]=A._branches(model,s,a,end,meter)
                for _ in cache[key]:meter.transition()
            return cache[key]
        def value(s):
            meter.check()
            if s in memo:return memo[s]
            if s.tick==end:return terminal(s)
            if s in active:raise A.ModelContractError('cyclic public rollout')
            active.add(s)
            try:
                a,_,_,_,_=ranked_action(rule,model,s,end,meter,branches,terminal);policy[s]=a
                result=math.fsum(b.probability*(b.reward+value(b.next_state)) for b in branches(s,a))
                memo[s]=result;return result
            finally:active.remove(s)
        try:
            menu=A._actions(model,state,end,meter);fallback=menu[0] if menu else None
            for action in menu:
                candidate=math.fsum(b.probability*(b.reward+value(b.next_state)) for b in branches(state,action))
                completed+=1
                if bestvalue is None or candidate>bestvalue:best,bestvalue=action,candidate
            return A.Decision(best,bestvalue,True,'COMPLETE_ALL_ROOT_CONTINGENT_ROLLOUT',meter.finish(
                controller='P2',root_action_count=len(menu),completed_root_actions=completed,
                global_policy_optimality_claim=False,lossless_implementation_reductions=True))
        except A.BudgetExhausted as error:
            stats=rule._incomplete_meter(meter,error,best is not None or fallback is not None)
            stats.update(controller='P2',root_action_count=len(menu),completed_root_actions=completed,
                         search_lower_bound=bestvalue,search_upper_bound=None,
                         global_policy_optimality_claim=False,fallback_is_solved_policy=False,
                         lossless_implementation_reductions=True)
            return A.Decision(best or fallback,bestvalue,False,'INCOMPLETE_ENGINEERING_BUDGET',stats)
        except BaseException:
            if meter.owns_trace and tracemalloc.is_tracing():tracemalloc.stop()
            raise


CONTROLLERS={'R-H':OptimizedRH,'R-E':OptimizedRE,'P2':OptimizedP2}
