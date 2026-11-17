"""Combine exact indexed queries with within-occasion incremental reuse.

No candidate/rule/probability change. Observe invalidates root caches; commits
version affected UEs, filter occupied rows and recompute report continuation.
"""
from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as A
from r20_6g_tsn.research.standard_nr_kj1_incremental_adapter_v1 import IncrementalAdapter
from r20_6g_tsn.research.standard_nr_kj1_indexed_adapter_v1 import IndexedFineAdapter, IndexedMenu


class IncrementalIndexedMenu(IndexedMenu):
    def __init__(self, owner):
        super().__init__(owner)
        self.available = {row[:6] for row in self.rows}

    def for_cohort(self, cohort):
        if not self.occasion:
            return ()
        owner=self.owner
        key=cohort.ue_ids,tuple(owner._inc_versions[u] for u in cohort.ue_ids)
        if key not in owner._inc_cohorts:
            epoch,name,_=self.occasion
            owner._inc_cohorts[key]=owner._inc_build_cohort(cohort,self.rows,epoch,name)
            owner._inc_counts['cohort_menu_built']+=1
        else:
            owner._inc_counts['cohort_menu_reused']+=1
        return tuple(action for row_key,action in owner._inc_cohorts[key]
                     if row_key in self.available)


class IndexedIncrementalAdapter(IndexedFineAdapter):
    def __init__(self, **kwargs):
        self._radio_tbs={}
        super().__init__(**kwargs)

    def menu(self):
        if self._cached_menu is None:
            self._cached_menu=IncrementalIndexedMenu(self)
            self.index_counts['views_built']+=1
        return self._cached_menu

    def _cohort(self, ue):
        # Class objects are immutable inside a menu; avoid rebuilding one per
        # feature row. A commit updates the class map on the next menu view.
        representative=ue if ue in self._states else self._member_tuples[self._geometry[ue]][0]
        return self.menu().by_owner[representative]

    def _tbs(self, grant):
        # The hash-bound Grant.tbs getter depends only on width, with fixed
        #18RE/PRB, Qm2 and R602. Call that exact getter once per width.
        if grant.width not in self._radio_tbs:
            self._radio_tbs[grant.width]=A.Grant.tbs.fget(grant)
            self._inc_counts['TBS_formula_evaluated']+=1
        else:
            self._inc_counts['TBS_formula_reused']+=1
        return self._radio_tbs[grant.width]

    def _inc_build_cohort(self, cohort, rows, epoch, name):
        # Frozen builder order, PID/NDI/legality and recovery matching; only
        # pure-width TBS lookup is shared rather than recomputed per row.
        state=self._states.get(cohort.ue_ids[0]);result=[]
        for te,sl,sy,rb,width,k2,_,_ in rows:
            row_key=te,sl,sy,rb,width,k2
            for ue in cohort.ue_ids:
                choice=self._inc_pid_choice(ue)
                if choice is None:continue
                pid,ndi=choice
                ident=f'{self.tick}:{ue}:{te}:{sl}:{sy}:{rb}:{width}:{pid}'
                grant=A.Grant(ident,ue,te,sl,sy,rb,width,pid,ndi,epoch,name,k2)
                if self._legal(grant):break
            else:continue
            payload=tuple((k,v) for k,v in grant.__dict__.items() if k!='ue')+(('mode','new'),('rv',0))
            result.append((row_key,A.Action(ident,'small' if width==2 else 'full',(ue,),payload)))
            if state is None:continue
            for old in state.recoveries.values():
                if self._tbs(old)!=(5 if width==2 else 32):continue
                rid=ident+f':retx:{old.pid}'
                retry=A.Grant(rid,ue,te,sl,sy,rb,width,old.pid,old.ndi,epoch,name,k2)
                if not self._legal(retry):continue
                rp=tuple((k,v) for k,v in retry.__dict__.items() if k!='ue')+(('mode','retx'),('rv',0))
                result.append((row_key,A.Action(rid,'recovery',(ue,),rp)))
        return tuple(result)

    def features(self, actions=None):
        actions=self.menu() if actions is None else actions
        result=[]
        for action in actions:
            self._check()
            if action.kind=='advance':
                result.append(A.CausalAdapter.features(self,(action,))[0]);continue
            ue=action.ue_ids[0];cohort=self._cohort(ue)
            key=action.action_id,self._inc_versions[ue],len(cohort.ue_ids)
            if key not in self._inc_features:
                # Exact dependency-sharing for first evaluation at this state.
                row=IndexedFineAdapter.features(self,(action,))[0]
                self._inc_features[key]=row
                self._inc_counts['feature_base_built']+=1
            else:
                self._action_class[action.action_id]=cohort
                try:
                    # Existing verified update of DCI field12 and resource-
                    # dependent probe/efficiency fields22/23. Selected UE's
                    # version and changed class cardinality force a new base.
                    row=IncrementalAdapter.features(self,(action,))[0]
                finally:self._action_class.pop(action.action_id,None)
            result.append(row)
        return tuple(result)
