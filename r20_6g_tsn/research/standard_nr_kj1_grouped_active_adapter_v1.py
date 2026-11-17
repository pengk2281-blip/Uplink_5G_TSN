"""Exact reference argmax over geometry groups, with public activity indexes.

Full ordered permissions/features remain inherited. Only reference evaluation
is quotiented; no private runtime, queue or future source is an input.
"""
from bisect import bisect_left
from collections import Counter,defaultdict
from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as A
from r20_6g_tsn.research.standard_nr_kj1_indexed_incremental_adapter_v1 import IndexedIncrementalAdapter


class GroupedActiveAdapter(IndexedIncrementalAdapter):
    def __init__(self,**kwargs):
        self.group_counts=Counter()
        self._reset_activity()
        self._rank_values={};self._rank_ues={}
        super().__init__(**kwargs)

    def _reset_activity(self):
        self._idx_count=0
        self._idx_slot=Counter()
        self._idx_pid=defaultdict(dict)
        self._idx_recent=defaultdict(list)
        self._idx_unack=defaultdict(dict)
        self._idx_control=defaultdict(list)
        self._idx_prefix=defaultdict(list)
        self._idx_meta={}

    def _index_grant(self,g):
        start,finish=g.interval;cs,ce=g.control
        self._idx_meta[g.grant_id]=(start,finish,cs,ce)
        self._idx_slot[g.ue,g.epoch,g.slot]+=1
        p=self._idx_pid[g.ue];p[g.pid]=max(finish,p.get(g.pid,-1))
        self._idx_recent[g.ue].append(g)
        if g.grant_id not in self._acknowledged:self._idx_unack[g.ue][g.grant_id]=g
        controls=self._idx_control[g.ue];prefix=self._idx_prefix[g.ue]
        where=bisect_left(controls,ce)
        if where==len(controls):
            controls.append(ce);prefix.append(max(finish,prefix[-1] if prefix else -1))
        else:
            # Entries normally arrive in order. Prefix maxima also support
            # late registration without replacing an earlier group's maximum.
            if controls[where]!=ce:controls.insert(where,ce);prefix.insert(where,prefix[where-1] if where else -1)
            if finish>prefix[where]:
                prefix[where]=finish
                for j in range(where+1,len(prefix)):
                    if prefix[j]>=finish:break
                    prefix[j]=finish
        self._idx_count+=1

    def _ensure_activity(self):
        if self._idx_count!=len(self._entries):
            self._reset_activity()
            for g,_,_,_ in self._entries.values():self._index_grant(g)
            self.group_counts['index_rebuilds']+=1

    def _recent(self,ue):
        items=self._idx_recent.get(ue,())
        kept=[g for g in items if self._idx_meta[g.grant_id][1]+A.DECODE>=self.tick]
        if len(kept)!=len(items):self._idx_recent[ue]=kept
        return kept

    def _register(self,tick,entries):
        self._ensure_activity();entries=tuple(entries)
        fresh=list({e[0].grant_id:e[0] for e in entries if e[0].grant_id not in self._entries}.values())
        result=super()._register(tick,entries)
        for g in fresh:self._index_grant(g)
        return result

    def _receive(self,ready,record):
        self._ensure_activity();result=super()._receive(ready,record)
        if record['kind']=='PUSCH':self._idx_unack[record['ue']].pop(record.get('grant_id'),None)
        return result

    def observe(self,*args,**kwargs):
        self._ensure_activity()
        result=super().observe(*args,**kwargs)
        self._rank_values={};self._rank_ues={}
        return result

    def _inc_pid_choice(self,ue):
        self._ensure_activity();key=ue,self._inc_versions[ue]
        if key not in self._inc_pid:
            busy=self._idx_pid.get(ue,{})
            pid=next((pid for pid in range(1 if ue<4 else 0,16) if busy.get(pid,-1)<=self.tick),None)
            previous=self._by_pid.get((ue,pid)) if pid is not None else None
            self._inc_pid[key]=None if pid is None else (pid,1-previous.ndi if previous is not None else 0)
        return self._inc_pid[key]

    def _legal_values(self,ue,epoch,slot,start,finish,pid,cs,ce):
        if ue<4 and pid==0:return False
        cg=int(slot==1 and any(u==ue for u,_,_ in A.periodic_owner(epoch)))
        if self._idx_slot[ue,epoch,slot]+cg>=2:return False
        if cs<self._idx_pid.get(ue,{}).get(pid,-1):return False
        controls=self._idx_control.get(ue,());at=bisect_left(controls,ce)
        if at and start<self._idx_prefix[ue][at-1]:return False
        for g in self._recent(ue):
            old_start,old_finish,_,_=self._idx_meta[g.grant_id]
            if max(old_start,start)<min(old_finish,finish):return False
        return True

    def _legal(self,grant):
        self._ensure_activity()
        cs,ce=grant.control
        # Past-time diagnostic queries use the full archival predicate; the
        # active index intentionally discards intervals irrelevant to future.
        if cs<self.tick:return A.CausalAdapter._legal(self,grant)
        start,finish=grant.interval
        return self._legal_values(grant.ue,grant.epoch,grant.slot,start,finish,grant.pid,cs,ce)

    def _marginal_probability(self,ue,lo,hi,lower,upper):
        self._ensure_activity()
        owner=None if ue>=4 and not self._by_ue.get(ue) else (ue,self._inc_versions[ue])
        key=owner,lo,hi,lower,upper
        if key in self._inc_marginal:return self._inc_marginal[key]
        result=self._interval_probability(lo,hi,lower,upper)
        if ue>=4 and lower<=upper:
            intervals=[]
            for g in self._idx_unack.get(ue,{}).values():
                if self._tbs(g)!=32:continue
                origin=self._tb_origins[g.grant_id]
                left=max(lower,(self.shadow_finish(g.interval[1])-2*A.MS+A.MS-1)//A.MS)
                right=min(upper,(origin.interval[0]-A.PREP)//A.MS)
                if left<=right:intervals.append((left,right))
            merged=[]
            for left,right in sorted(intervals):
                if merged and left<=merged[-1][1]+1:merged[-1]=(merged[-1][0],max(merged[-1][1],right))
                else:merged.append((left,right))
            for left,right in merged:result-=self._interval_probability(lo,hi,left,right)
            result=max(0.,result)
        self._inc_marginal[key]=result
        return result

    def _rank_summary(self,ue,cohort):
        if ue not in self._rank_ues:
            state=self._states.get(ue);status=state.status if state else 'unknown'
            lo,hi=((state.born_low,state.born_high) if state else (max(0,self._last_negative_SR(cohort)+1),999))
            pending=len(self._recent(ue))
            full=[];small=[]
            for g in self._idx_unack.get(ue,{}).values():
                if self._tbs(g)==32:full.append((g.interval[1],self._tb_origins[g.grant_id].interval[0]))
                else:small.append(g.interval[1])
            self._rank_ues[ue]=(status,lo,hi,ue<4,pending,tuple(full),min(small) if small else None)
        return self._rank_ues[ue]

    def _rank_scalars(self,ue,cohort,row,origin_start,is_report):
        _,_,_,_,width,_,start,finish=row
        summary=self._rank_summary(ue,cohort)
        key=summary,start,finish,width,origin_start,is_report
        if key not in self._rank_values:
            status,lo,hi,_,pending,_,small=summary
            shadow=self.shadow_finish(finish)
            latest=(origin_start-A.PREP)//A.MS
            ready=self._interval_probability(lo,hi,0,latest)
            complete=self._marginal_probability(ue,lo,hi,(shadow-2*A.MS+A.MS-1)//A.MS,latest)
            probe=0.
            if is_report and status not in ('partial','complete'):
                later=self._later_full_finish(finish+A.DECODE)
                if later is not None:probe=self._marginal_probability(ue,lo,hi,(later-2*A.MS+A.MS-1)//A.MS,latest)
                if small is not None and small<=finish:probe=0.
            resource=width*2
            score=probe/(resource+24*ready) if is_report else complete/resource
            self._rank_values[key]=(score*24,complete,pending/2,(shadow-self.tick)/(2*A.MS))
            self.group_counts['score_signatures_evaluated']+=1
        else:self.group_counts['score_signatures_reused']+=1
        return self._rank_values[key]

    def _materialize(self,descriptor):
        ue,row,pid,ndi,mode,old=descriptor
        te,sl,sy,rb,width,k2,_,_=row;epoch,name,_=A._occasion(self.tick)
        base_pid=self._inc_pid_choice(ue)[0] if mode=='retx' else pid
        ident=f'{self.tick}:{ue}:{te}:{sl}:{sy}:{rb}:{width}:{base_pid}'
        if mode=='retx':ident+=f':retx:{old.pid}'
        g=A.Grant(ident,ue,te,sl,sy,rb,width,pid,ndi,epoch,name,k2)
        payload=tuple((k,v) for k,v in g.__dict__.items() if k!='ue')+(('mode',mode),('rv',0))
        self.group_counts['selected_actions_materialized']+=1
        return A.Action(ident,'recovery' if mode=='retx' else ('small' if width==2 else 'full'),(ue,),payload)

    def _new_descriptor(self,cohort,row,cs,ce):
        te,sl,_,_,_,_,start,finish=row
        for ue in cohort.ue_ids:
            choice=self._inc_pid_choice(ue)
            if choice is None:continue
            pid,ndi=choice
            if self._legal_values(ue,te,sl,start,finish,pid,cs,ce):return ue,row,pid,ndi,'new',None
        return None

    def rule_select(self,actions=None,feature_rows=None):
        if actions is not None:return super().rule_select(actions,feature_rows)
        self._ensure_activity();view=self.menu()
        groups={}
        for ri,row in enumerate(view.rows):
            te,sl,sy,_,width,k2,start,finish=row
            groups.setdefault((te,sl,sy,width,k2,start,finish),(ri,row))
        self.group_counts['selector_calls']+=1
        self.group_counts['geometry_groups_available']+=len(groups)
        self.group_counts['physical_rows_available']+=len(view.rows)
        if not groups:return view.advance
        epoch,name,_=view.occasion;cs,ce=A.span(epoch,0,{'first':0,'middle':8,'late':12}[name])
        covered={ue for ue,start in self._cleanup_new.values() if start>=self.tick}
        for _,ue in sorted((q[0],ue) for ue,q in self._cleanup_SR.items() if q and ue not in covered):
            cohort=view.by_owner.get(ue)
            if cohort is None:continue
            best=None
            for ri,row in groups.values():
                self._check();self.group_counts['geometry_groups_visited']+=1
                desc=self._new_descriptor(cohort,row,cs,ce)
                if desc is None:continue
                u,_,_,_,_,_=desc
                values=self._rank_scalars(u,cohort,row,row[6],row[4]==2)
                rank=values[0],values[1],-row[6],-row[4]*2,-ri
                if best is None or rank>best[0]:best=rank,desc
            if best is not None:
                self.group_counts['SR_reference_selections']+=1
                return self._materialize(best[1])
        best=((0.,0.,0.,0.,-len(view.cohorts),0,0),None)
        for ci,cohort in enumerate(view.cohorts):
            self._check();state=self._states.get(cohort.ue_ids[0])
            for ri,row in groups.values():
                self.group_counts['geometry_groups_visited']+=1
                new=self._new_descriptor(cohort,row,cs,ce)
                if new is None:continue
                ue,_,_,_,_,_=new
                variants=[new]
                if state is not None:
                    for old in state.recoveries.values():
                        if self._tbs(old)!=(5 if row[4]==2 else 32):continue
                        if self._legal_values(ue,row[0],row[1],row[6],row[7],old.pid,cs,ce):
                            variants.append((ue,row,old.pid,old.ndi,'retx',old))
                for mi,desc in enumerate(variants):
                    self.group_counts['rank_descriptors_visited']+=1
                    origin=row[6] if desc[4]=='new' else self._tb_origins[desc[5].grant_id].interval[0]
                    values=self._rank_scalars(ue,cohort,row,origin,row[4]==2)
                    rank=(*values[:2],-values[2],-values[3],-ci,-ri,-mi)
                    if rank>best[0]:best=rank,desc
        return view.advance if best[1] is None else self._materialize(best[1])

    def commit(self,action):
        result=super().commit(action)
        self._rank_values={};self._rank_ues={}
        return result
