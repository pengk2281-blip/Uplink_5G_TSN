"""Typed public-demand/CQF allocation probe. No learning or default deployment.

The virtual deficit is a diagnostic public assignment shortfall, not an actual
message queue or SLA certificate. Original expected completion scores remain
the weighted objective. Confirmed work and potential reservations stay distinct.
"""
from collections import Counter
import copy
from dataclasses import asdict
import heapq
import math
import time

from r20_6g_tsn.research import kj1_cqf_window_debt_v1 as W
from r20_6g_tsn.research import kj1_demand_liveness_rank_v1 as D
from r20_6g_tsn.artifacts.kj1_strong_rule_headroom_efficiency_v1_20261103.fast import QueryView

M,R,K=W.M,W.R,W.K
IDENTITY='KJ1_PUBLIC_DEMAND_WINDOW_V1'


def assignment(weights, groups, capacities, limit):
    """Successive shortest augmenting paths; original 1e-12 solver tolerance."""
    if not weights or not groups or limit<=0:return []
    n,m=len(weights),len(groups)
    windows=sorted(set(groups));position={w:i for i,w in enumerate(windows)}
    source=n+m+len(windows);sink=source+1;graph=[[] for _ in range(sink+1)]
    def edge(a,b,cap,cost):
        graph[a].append([b,len(graph[b]),cap,cost]);graph[b].append([a,len(graph[a])-1,0,-cost])
    for i in range(n):
        edge(source,i,1,0.)
        for j,p in enumerate(weights[i]):
            if p>0:edge(i,n+j,1,1.-p)
    for j,w in enumerate(groups):edge(n+j,n+m+position[w],1,0.)
    for w in windows:edge(n+m+position[w],sink,max(0,int(capacities.get(w,0))),0.)
    potentials=[0.]*len(graph)
    for _ in range(min(limit,n,m)):
        distances=[math.inf]*len(graph);distances[source]=0.;previous={};queue=[(0.,source)]
        while queue:
            dist,u=heapq.heappop(queue)
            if dist>distances[u]+1e-12:continue
            for index,(v,rev,cap,cost) in enumerate(graph[u]):
                if not cap:continue
                candidate=dist+cost+potentials[u]-potentials[v]
                if candidate<distances[v]-1e-12:
                    distances[v]=candidate;previous[v]=(u,index);heapq.heappush(queue,(candidate,v))
        if sink not in previous:break
        if distances[sink]+potentials[sink]-potentials[source]>=1.-1e-12:break
        for v,d in enumerate(distances):
            if math.isfinite(d):potentials[v]+=d
        node=sink
        while node!=source:
            u,index=previous[node];item=graph[u][index];item[2]-=1;graph[node][item[1]][2]+=1;node=u
    return [(i,item[0]-n) for i in range(n) for item in graph[i]
            if n<=item[0]<n+m and item[2]==0]


def overlap(a,b):
    return (max(a.interval[0],b.interval[0])<min(a.interval[1],b.interval[1])
            and max(a.rb,b.rb)<min(a.rb+a.width,b.rb+b.width))


class DemandGraph:
    def __init__(self,public,view=None):
        self.public=public;self.view=view or QueryView.from_public(public)
        v=self.view;self.tick,self.serial=v.tick,v.serial
        epoch=v.tick//R.MS
        occasion={R.span(epoch,0,s)[0]:n for n,s in (('first',0),('middle',8),('late',12))}[v.tick]
        self.limit=max(0,8-v.ledger.controls[epoch,occasion])
        self.rows=tuple(row for row in v.rows() if row[4]==12)
        self.ues=[];self.weights=[];self.grants=[];self.roles=Counter();self.details=[]
        self.forced=any(len(v.ues[u].request_times)>=v.profile['mac_and_bearer']['sr_trans_max']-1 for u in v.candidates())
        self.roles['pending_UEs_separate_reservations']=len({g.ue for g in v.active})
        for ue in v.candidates():
            state=v.ues[ue]
            grants=[v.grant(ue,row) for row in self.rows]
            legal=[g is not None and v.legal(g) for g in grants]
            scores=[v.score(g) if ok else 0. for g,ok in zip(grants,legal)]
            if state.completed:role='public_event_complete__requests_retained'
            elif ue<4:
                entry=getattr(public,'debt',None)
                confirmed=state.positive_bsr or entry is not None and ue in entry.entries
                role='mixed_event_confirmed__separate_periodic' if confirmed else 'mixed_SR_ambiguous'
            elif any(p>0 for p in scores):role='prediction_eligible_ungranted_event'
            else:
                witnesses=[D.classify(v,g) for g,ok in zip(grants,legal) if ok]
                if not witnesses:role='no_current_legal_full_action'
                elif not any(c['event_possible'] for c in witnesses):role='event_excluded_by_public_necessary_bound__maintenance_retained'
                else:role='event_not_excluded_but_predictor_zero'
            self.roles[role]+=1
            self.details.append(dict(ue=ue,role=role,public=asdict(state),
                legal_full=sum(legal),positive_full=sum(p>0 for p in scores),
                has_protocol_requests=bool(state.request_times),
                urgent_maintenance=len(state.request_times)>=v.profile['mac_and_bearer']['sr_trans_max']-1,
                periodic_action_roles=dict(Counter(D.classify(v,g)['periodic_role']
                    for g,ok in zip(grants,legal) if ok)) if ue<4 else {}))
            if role=='prediction_eligible_ungranted_event':
                self.ues.append(ue);self.grants.append(grants);self.weights.append(scores)
        self.groups=[];self.capacities={};self.confirmed_capacities={};self.projection=None
        self.valid=False;self.invalid_reason='no_prediction_eligible_event'
        self._plans={}
        if not self.ues or not self.rows or not self.limit:return
        representatives=[next((gs[j] for gs,ws in zip(self.grants,self.weights) if ws[j]>0),None)
                         for j in range(len(self.rows))]
        present=[g for g in representatives if g is not None]
        if any(overlap(a,b) for i,a in enumerate(present) for b in present[i+1:]):
            self.invalid_reason='overlapping_radio_rectangles';return
        latest=max(g.interval[1] for g in present)
        projection=W.WindowDebt(public,latest);self.projection=projection
        if projection.base._drops or projection.base._pending:
            self.invalid_reason='unresolved_public_reservation_projection';return
        confirmed=copy.copy(projection)
        confirmed.future=tuple((t,k) for t,k in projection.future if projection.roles[k].startswith('confirmed'))
        confirmed.base=confirmed._project(None)
        if confirmed.base._drops or confirmed.base._pending:
            self.invalid_reason='unresolved_confirmed_projection';return
        potential_used=Counter(projection.base._finishes.values())
        confirmed_used=Counter(confirmed.base._finishes.values())
        for j,row in enumerate(self.rows):
            end=R.span(row[0],row[1],row[2])[1]
            finish=v.forecast_finish(end) if representatives[j] is not None else -1
            self.groups.append(finish if finish is not None else -1)
            if finish is not None and finish>=0:
                self.capacities[finish]=max(0,projection.capacity-potential_used[finish])
                self.confirmed_capacities[finish]=max(0,projection.capacity-confirmed_used[finish])
        self.valid=True;self.invalid_reason=''

    def plan(self,kind,cardinality=False):
        key=(kind,cardinality)
        if key in self._plans:return self._plans[key]
        weights=[[float(p>0) for p in row] for row in self.weights] if cardinality else self.weights
        if not self.valid:plan=[]
        elif kind=='MATCH':plan=M.maximum_weight_matching(weights,self.limit)
        else:
            caps=self.confirmed_capacities if kind=='CONFIRMED' else self.capacities
            plan=assignment(weights,self.groups,caps,self.limit)
        self._plans[key]=plan
        return plan

    def value(self,plan):return sum(self.weights[i][j] for i,j in plan)

    def forced_value(self,grant):
        if not self.valid or grant is None or grant.ue not in self.ues:return None
        i=self.ues.index(grant.ue)
        j=next((j for j,g in enumerate(self.grants[i]) if g==grant),None)
        if j is None or self.weights[i][j]<=0 or self.capacities.get(self.groups[j],0)<=0:return None
        weights=[[p if ii!=i and jj!=j else 0. for jj,p in enumerate(row)]
                 for ii,row in enumerate(self.weights)]
        caps=dict(self.capacities);caps[self.groups[j]]-=1
        plan=assignment(weights,self.groups,caps,self.limit-1)
        return self.weights[i][j]+sum(weights[ii][jj] for ii,jj in plan)

    def choice(self,kind,baseline):
        if not self.valid or self.forced or baseline is None or baseline.width!=12 or baseline.ue<4:
            return baseline
        if self.view.score(baseline)<=0:return baseline
        finish=self.view.forecast_finish(baseline.interval[1])
        # A non-displacing graph must not relabel a legitimate displacement
        # action as physically illegal; preserve the common choice there.
        if self.capacities.get(finish,0)<=0:return baseline
        if kind=='SCARCITY':
            choices=[]
            for i,row in enumerate(self.weights):
                windows={self.groups[j] for j,p in enumerate(row) if p>0}
                for j,p in enumerate(row):
                    if p>0:
                        g=self.grants[i][j]
                        choices.append((len(windows),-p,self.view.ues[g.ue].hi,g.interval[0],g.ue,j,g))
            return min(choices,key=lambda x:x[:-1])[-1] if choices else baseline
        plan=self.plan(kind)
        if not plan:return baseline
        i,j=min(plan,key=lambda ij:(self.grants[ij[0]][ij[1]].interval,ij))
        return self.grants[i][j]

    def export(self):
        plans={k:self.plan(k) for k in ('MATCH','WINDOW','CONFIRMED')}
        cards={k:len(self.plan(k,True)) for k in ('MATCH','WINDOW','CONFIRMED')}
        return dict(tick=self.tick,serial=self.serial,roles=dict(self.roles),demands=self.details,
            event_ues=self.ues,radio_rows=self.rows,weights=self.weights,window_finishes=self.groups,
            residual_with_potential=self.capacities,residual_confirmed_only=self.confirmed_capacities,
            valid=self.valid,invalid_reason=self.invalid_reason,forced=self.forced,remaining_DCI=self.limit,
            plans=plans,values={k:self.value(p) for k,p in plans.items()},cardinalities=cards,
            unassigned_deficits={k:len(self.ues)-n for k,n in cards.items()},
            reservation_roles=dict(Counter(self.projection.roles.values())) if self.projection else {})


def decide(public,kind):
    view=QueryView.from_public(public)
    baseline=M.CausalPolicy('DEADLINE').choose(view)
    if kind=='SCORE':return baseline,baseline,None
    if (baseline is None or baseline.width!=12 or baseline.ue<4 or view.score(baseline)<=0
        or any(len(view.ues[u].request_times)>=view.profile['mac_and_bearer']['sr_trans_max']-1 for u in view.candidates())):
        return baseline,baseline,None
    graph=DemandGraph(public,view)
    return graph.choice(kind,baseline),baseline,graph


class Policy:
    model_identity=M.S.IDENTITY
    def __init__(self,kind):
        if kind not in ('SCORE','SCARCITY','MATCH','WINDOW'):raise ValueError('unregistered policy')
        self.name=kind;self.metrics=Counter();self.decisions=[];self.triggers=[]
    def choose(self,public):
        start=time.perf_counter()
        chosen,baseline,graph=decide(public,self.name)
        self.metrics['calls']+=1;self.metrics['seconds']+=time.perf_counter()-start
        self.metrics['changed']+=chosen!=baseline
        forced=any(len(public.ues[u].request_times)>=public.profile['mac_and_bearer']['sr_trans_max']-1 for u in public.candidates())
        self.metrics['maintenance_grants']+=forced and chosen is not None
        self.decisions.append(dict(tick=public.tick,serial=public.serial,forced=forced,
            baseline=asdict(baseline) if baseline else None,grant=asdict(chosen) if chosen else None,
            changed=chosen!=baseline))
        if chosen!=baseline:
            assert public.legal_reference(chosen) and not forced
            self.triggers.append(dict(tick=public.tick,serial=public.serial,
                baseline=asdict(baseline),selected=asdict(chosen),graph=graph.export()))
        return chosen
