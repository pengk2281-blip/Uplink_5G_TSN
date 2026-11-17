"""Standard-native fine late DG overlay on the frozen K-J1 structural proxy.

Same SR/CG/radio budgets; new2PRB rows partition existing12PRB late blocks.
FIFO is a reference policy only. Every controller keeps the full legal menu.
"""
from functools import lru_cache

from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as A
from r20_6g_tsn.research import standard_nr_kj1_runtime_v1 as R
from r20_6g_tsn.research import standard_nr_kj1_sr_successor_v1 as S
from r20_6g_tsn.research.standard_nr_kj1_incremental_adapter_v1 import IncrementalAdapter
from r20_6g_tsn.research.standard_nr_kj1_paid_cleanup_v1 import PaidCleanupAdapter


class FineLedger(R.SharedLedger):
    def __init__(self,parent,profile):
        super().__init__(parent,profile)
        for block in parent['late_full_TBs']:
            for rb in range(block['start_PRB'],block['start_PRB']+block['PRBs'],2):
                self.late_shapes.add((block['slot'],block['start_symbol'],rb,2))

    def admit(self,grant):
        start,finish=grant.interval
        for _,_,rb in R.periodic_owner(grant.epoch):
            cg_start,cg_finish=R.span(grant.epoch,1,2)
            if max(start,cg_start)<min(finish,cg_finish) and max(grant.rb,rb)<min(grant.rb+grant.width,rb+12):
                raise R.RuntimeScopeExit('active_periodic_CG_reserved_including_partial_DG')
        return super().admit(grant)


class FineRuntime(S.SrRuntime):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.ledger=FineLedger(self.parent,self.profile)
        self.profile['directory_overlay']='KJ1_FINE_LATE_DG_V1__same_existing_PHY_and_budgets'


class FinePolicyMixin:
    def _receive(self,ready,record):
        super()._receive(ready,record)
        key=str(record.get('grant_id',''))
        if record['kind']=='PUSCH' and key.startswith('CG:'):
            epoch=int(key.split(':')[1]);ue=record['ue']
            if not any(owner==ue for owner,_,_ in R.periodic_owner(epoch)):
                raise A.CausalScopeExit('unbound_public_CG_attempt_owner')
            start,_=R.span(epoch,1,2)
            # A released existing CG attempt, not future CG credit or CRC
            # success. Original runtime already charged its reserved area.
            self._cleanup_watermark[ue]=max(start,self._cleanup_watermark.get(ue,-1))

    @lru_cache(maxsize=128)
    def _rows(self,epoch,name,end):
        result=[]
        for row in A.CausalAdapter._rows(self,epoch,name,end):
            result.append(row)
            te,sl,sy,rb,width,k2,start,finish=row
            if sl==1 and width==12:
                result.extend((te,sl,sy,r,2,k2,start,finish) for r in range(rb,rb+12,2))
        return tuple(result)

    def cleanup_options(self,actions):
        covered={ue for ue,start in self._cleanup_new.values() if start>=self.tick}
        owed={ue:times[0] for ue,times in self._cleanup_SR.items() if times and ue not in covered}
        owners={a.ue_ids[0] for a in actions if a.kind in ('small','full')
                and len(a.ue_ids)==1 and a.ue_ids[0] in owed and dict(a.payload).get('mode')=='new'}
        if not owners:return ()
        ue=min(owners,key=lambda u:(owed[u],u))
        return tuple(a for a in actions if a.kind in ('small','full') and a.ue_ids==(ue,)
                     and dict(a.payload).get('mode')=='new')

    def decision_menu(self,actions=None):
        """Reference FIFO algorithm's considered actions, not a permission mask."""
        actions=self.menu() if actions is None else actions
        return self.cleanup_options(actions) or tuple(actions)

    def shared_menu(self,actions=None):
        return self.menu() if actions is None else tuple(actions)

    def apply_shared(self,proposal,actions=None):
        actions=self.menu() if actions is None else actions
        if proposal not in actions:raise A.CausalScopeExit('fine_DG_proposal_not_in_physical_menu')
        return proposal

    def public_cleanup_state(self):
        return dict(tick=self.tick,SR=tuple((ue,tuple(q)) for ue,q in sorted(self._cleanup_SR.items())),
                    pending_new=tuple(sorted(self._cleanup_new.items())))

    def rule_select(self,actions=None,feature_rows=None):
        actions=self.menu() if actions is None else actions
        selected=self.cleanup_options(actions)
        if not selected:return A.CausalAdapter.rule_select(self,actions,feature_rows)
        if feature_rows is None:
            rows=self.features(selected)
        else:
            if len(actions)!=len(feature_rows):raise A.CausalScopeExit('fine_reference_menu_feature_mismatch')
            by_id={a.action_id:row for a,row in zip(actions,feature_rows)}
            rows=tuple(by_id[a.action_id] for a in selected)
        def rank(i):
            values=dict(selected[i].payload)
            start,_=A.span(values['epoch'],values['slot'],values['symbol'])
            # Existing one-step business score; ties pay for the earliest,
            # cheapest control cleanup. No fitted weights/urgency thresholds.
            return rows[i][-1],rows[i][21],-start,-values['width']*2,-i
        return selected[max(range(len(selected)),key=rank)]

    def cleanup_action(self,actions):
        options=self.cleanup_options(actions)
        return self.rule_select(options) if options else None

    def commit(self,action):
        physical=self.menu()
        if action not in physical or action.kind=='advance':
            raise A.CausalScopeExit('fine_DG_nonphysical_commit')
        ue=action.ue_ids[0];values=dict(action.payload)
        already=any(u==ue and start>=self.tick for u,start in self._cleanup_new.values())
        servicing=bool(self._cleanup_SR.get(ue)) and not already and values.get('mode')=='new'
        # Keep original admission/registration; bypass only the old mandatory
        # singleton-small mask and its constant4PRB-symbol cleanup counter.
        result=A.CausalAdapter.commit(self,action)
        if servicing:
            self.cleanup_counts['cleanup_DG_commits']+=1
            self.cleanup_counts['cleanup_'+action.kind+'_DG_commits']+=1
            self.cleanup_counts['cleanup_CCE_reserved']+=2
            self.cleanup_counts['cleanup_PRB_symbols_reserved']+=values['width']*2
            self.cleanup_audit.append(dict(tick=self.tick,ue=ue,kind=action.kind,
                PRB_symbols=values['width']*2,action_id=action.action_id))
        return result


class FineAdapter(FinePolicyMixin,IncrementalAdapter):
    pass


class FineReference(FinePolicyMixin,PaidCleanupAdapter):
    pass
