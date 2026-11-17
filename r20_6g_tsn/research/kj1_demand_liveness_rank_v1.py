"""Optional demand-typed successor to the frozen completed-event/CG rank rule.

Only its replacement pool is filtered. A public empty-CQF lower bound excludes
an event opportunity; periodic needs and compulsory protocol maintenance are
separate. No private deadline, byte service credit, model or menu change.
"""
from dataclasses import asdict
import time
import torch
from r20_6g_tsn.research import kj1_completed_cg_rank_v1 as BASE

N,M,R=BASE.N,BASE.M,BASE.R
FREE_SCOPE=BASE.FREE_SCOPE
RESOURCE_FIELDS=BASE.RESOURCE_FIELDS
IDENTITY='KJ1_DEMAND_LIVENESS_RANK_V1'


def classify(public,grant):
    """Pure public necessary bound; possible means not excluded, not promised."""
    state=public.ues[grant.ue]
    assembly=public.law.assembly(grant.interval[0]).tick
    phase=public.endpoint.gateway_phase_ticks
    upper=(state.hi+2)*R.MS
    cycle=M.S.CYCLE
    earliest=phase+((grant.interval[1]+R.DECODE+R.FORWARD-phase)//cycle+2)*cycle
    event_possible=not state.completed and earliest<=upper
    event_reason=('public_complete' if state.completed else
                  'deadline_upper_exhausted_at_decision' if public.tick>=upper else
                  'deadline_upper_exhausted_at_assembly' if assembly>=upper else
                  'empty_CQF_later_than_deadline_upper' if earliest>upper else
                  'public_bound_does_not_exclude')
    periodic='no_periodic_flow';calendar=None
    if grant.ue<4:
        if any(v!=0 for _,v in public.law.delays) or public.law.assembly_lead_ticks!=0:
            periodic='uncertain_preserve'
        else:
            cls,(_,period,offset)=next((c,v) for c,v in M.C.PERIODIC.items() if v[0]==grant.ue)
            epoch=min(999,assembly//R.MS)
            generation=epoch-(epoch-offset)%period
            if generation<offset:
                periodic='no_periodic_generated_by_assembly'
            else:
                start,end=R.span(generation,1,2)
                calendar=dict(class_id=cls,generation_epoch=generation,cg_start_tick=start,
                    cg_end_tick=end,dg_assembly_tick=assembly)
                periodic='earlier_CG_covers' if end<=assembly else 'may_need_periodic_service'
    keep=event_possible or periodic in ('uncertain_preserve','may_need_periodic_service')
    return dict(keep=keep,event_possible=event_possible,event_reason=event_reason,
        public_deadline_upper=upper,empty_CQF_finish=earliest,assembly_tick=assembly,
        periodic_role=periodic,periodic_calendar=calendar,
        protocol_role='compulsory_maintenance_bypasses_filter__requests_not_deleted')


def decision(public,options,menu,scope,original,logits):
    indices,witness=BASE.alternatives(public,options,scope,original)
    if not indices:return original,original,witness,()
    rank=lambda i:float(logits[int(menu.inverse[i])])
    baseline=max(indices,key=rank)
    rows=tuple((i,classify(public,options[i])) for i in indices)
    kept=tuple(i for i,c in rows if c['keep'])
    selected=max(kept,key=rank) if kept else original
    return baseline,selected,witness,rows


class ModelPolicy(BASE.ModelPolicy):
    def __init__(self,learner,*,enabled=False):
        super().__init__(learner,enabled=True)
        self.liveness_enabled=enabled

    def choose(self,public):
        start=time.perf_counter()
        options,menu,stamp,scope=N.build_menu(public,use_vq=self.learner.use_vq)
        self.metrics['menu_and_features_seconds']+=time.perf_counter()-start
        self.metrics['menus']+=1;self.metrics['physical_rows']+=menu.size
        self.metrics['unique_rows']+=len(menu.features)
        if menu.size==1:
            original=0;self.metrics['forced_actions']+=1
        else:
            original,_,_=self.learner.select_menu(menu,deterministic=True,record=False)
            self.metrics['learned_decisions']+=1
        baseline=selected=original
        indices,witness=BASE.alternatives(public,options,scope,original)
        self.metrics['covered_original_choices']+=witness is not None
        start=time.perf_counter()
        if indices:
            with torch.no_grad():logits=self.learner.model.actor(menu.features).squeeze(-1)
            baseline,proposal,again,rows=decision(public,options,menu,scope,original,logits)
            assert again==witness
            selected=proposal if self.liveness_enabled else baseline
            kept=sum(c['keep'] for _,c in rows)
            self.metrics['eligible_replacements']+=1
            self.metrics['excluded_candidates']+=len(rows)-kept
            self.metrics['potential_liveness_changes']+=proposal!=baseline
            self.metrics['fallback_to_actor']+=self.liveness_enabled and kept==0
            old,base,new=options[original],options[baseline],options[selected]
            assert public.legal_reference(new)
            assert all(getattr(old,k)==getattr(new,k) for k in RESOURCE_FIELDS)
            pool=[]
            for i,c in rows:
                g=options[i];state=public.ues[g.ue]
                pool.append(dict(index=i,grant=asdict(g),public=asdict(state),classification=c,
                    logit=float(logits[int(menu.inverse[i])]),
                    score=float(menu.features[int(menu.inverse[i]),11]),
                    vq=float(menu.features[int(menu.inverse[i]),21])))
            self.triggers.append(dict(tick=public.tick,serial=public.serial,scope=scope,
                enabled=self.liveness_enabled,original_index=original,baseline_index=baseline,
                proposal_index=proposal,selected_index=selected,original=asdict(old),baseline=asdict(base),
                selected=asdict(new),coverage=witness,kept_candidates=kept,pool=pool))
        self.metrics['ranking_seconds']+=time.perf_counter()-start
        changed=selected!=baseline
        self.metrics['applied_liveness_changes']+=changed
        self.metrics['applied_replacements']+=selected!=original
        self.metrics['untouched_baseline_choices']+=not changed
        assert stamp==(public.tick,public.serial)
        grant=options[selected]
        kind='end' if grant is None else 'small' if grant.width==2 else 'full'
        self.metrics[('forced_' if scope!=FREE_SCOPE else 'free_')+kind]+=1
        self.decisions.append(dict(tick=public.tick,serial=public.serial,scope=scope,
            original_index=original,baseline_index=baseline,selected_index=selected,
            changed=changed,grant=asdict(grant) if grant is not None else None))
        return grant


class LearningEpisode(BASE.LearningEpisode):
    def __init__(self,*args,liveness_enabled=False,**kwargs):
        super().__init__(*args,ranking_enabled=True,**kwargs)
        self.policy=ModelPolicy(self.learner,enabled=liveness_enabled)

    def result(self):
        result=super().result()
        result.update(liveness_identity=IDENTITY,liveness_enabled=self.policy.liveness_enabled)
        return result
