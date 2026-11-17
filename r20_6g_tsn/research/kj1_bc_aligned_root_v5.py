"""Causal cohort representation repair, NOT equivalent old policy semantics.

Only each FREE cohort's representative31 row changes: first legal grant ->
best existing public one-step priority grant. Root cohort order, wait, all
conditional physical actions, public information and resource rights remain.
The best-summary traversal is a charged research computation, not free labels.
Retain the independently verified v4 exact feature batching/cache underneath.
"""
from collections import Counter
import time
from r20_6g_tsn.research import kj1_bc_root_batch_cache_v4 as fast
from r20_6g_tsn.research import kj1_bc_incremental_menu_v1 as previous
from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as A
from r20_6g_tsn.research import standard_nr_kj1_factorized_policy_v1 as factorized
from r20_6g_tsn.research import kj1_td_vq_public_v1 as public

def best_public_representatives(owner, view, guard=lambda:None):
    """Same complete geometry/NEW/recovery order as registered public teacher.

    Returns per-cohort descriptors and priorities, never a teacher target mask
    or private environment result. Physical RB duplicates share rank, so use
    their first physical representative exactly as original grouped teacher.
    """
    began=time.perf_counter();groups={};best={};work=Counter()
    if not (view.occasion and view.rows):return best,work,time.perf_counter()-began
    for ri,row in enumerate(view.rows):
        te,sl,sy,_,width,k2,start,finish=row
        groups.setdefault((te,sl,sy,width,k2,start,finish),(ri,row))
    ep,name,_=view.occasion;cs,ce=A.span(ep,0,{'first':0,'middle':8,'late':12}[name])
    for cohort in view.cohorts:
        guard();state=owner._states.get(cohort.ue_ids[0]);chosen=None
        for ri,row in groups.values():
            guard();work['geometry_visits']+=1
            new=owner._new_descriptor(cohort,row,cs,ce)
            if new is None:continue
            ue=new[0];variants=[new]
            if state is not None:
                for old in state.recoveries.values():
                    if owner._tbs(old)!=(5 if row[4]==2 else 32):continue
                    if owner._legal_values(ue,row[0],row[1],row[6],row[7],old.pid,cs,ce):
                        variants.append((ue,row,old.pid,old.ndi,'retx',old))
            for mi,desc in enumerate(variants):
                work['rank_descriptors']+=1
                origin=row[6] if desc[4]=='new' else owner._tb_origins[desc[5].grant_id].interval[0]
                values=owner._rank_scalars(ue,cohort,row,origin,row[4]==2)
                priority=(values[0],values[1],-values[2],-values[3])
                # Stable ties preserve original first geometry and NEW/recovery order.
                key=(*priority,-ri,-mi)
                if chosen is None or key>chosen[0]:chosen=(key,desc,priority)
        if chosen is not None:best[cohort.ue_ids]=(chosen[1],chosen[2])
    work['cohorts']=len(best)
    return best,work,time.perf_counter()-began

class AlignedRoot31(factorized.FreeRoot):
    def __init__(self,owner,*,guard=lambda:None):
        fast.install(owner);self.owner=owner;self.view=owner.menu();self.cohorts=[]
        chosen,self.work,self.summary_seconds=best_public_representatives(owner,self.view,guard)
        actions=[];priorities=[]
        for cohort in self.view.cohorts:
            if cohort.ue_ids not in chosen:continue
            descriptor,priority=chosen[cohort.ue_ids]
            actions.append(previous._materialize(owner,descriptor));self.cohorts.append(cohort);priorities.append(priority)
        actions.append(self.view.advance);priorities.append((0.,0.,0.,0.))
        self.public_priorities=tuple(priorities)
        begin=time.perf_counter();self.menu=fast.PackedRootListMenu31(owner,actions)
        self.feature_seconds=time.perf_counter()-begin
        self.geometry_seconds=self.summary_seconds
    conditional=previous.IncrementalFreeRoot31.conditional

# Exact selectors preserve logical factorization. With a split actor learner,
# dispatch requires a separately verified stage-aware learner; this module does
# not bypass the existing PPO snapshot/permission contracts.
_select_free=previous._bind(public.select_free,FreeRoot31=AlignedRoot31)
def select_free(learner,owner,*,deterministic=False):
    fast.install(owner)
    return _select_free(learner,owner,deterministic=deterministic)
_select=previous._bind(public.select,ListMenu31=fast.ListMenu31,select_free=select_free)
def select(learner,owner,*,deterministic=False):
    fast.install(owner)
    return _select(learner,owner,deterministic=deterministic)
