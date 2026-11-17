"""Opt-in frozen-actor ranking probe for the ideal, zero-delay E1 scenario.

Only redirect a free FULL grant from a publicly completed event's mixed UE
when its latest periodic record at assembly is covered by an earlier CG.
Calendar coverage is conditional on this scenario's ideal reception, strict
periodic priority and full-periodic-record CG capacity; it is not future ACK
knowledge or a rule for a lossy channel. No training/distribution is changed.
"""
from dataclasses import asdict
import time
import torch
from r20_6g_tsn.research import kj1_scenario_padding_bsr_v1 as N

M, R = N.Q.M, N.Q.R
IDENTITY = 'KJ1_COMPLETED_CG_RANK_V1'
FREE_SCOPE = 'complete_notified_new_grants_plus_end'
RESOURCE_FIELDS = ('epoch','slot','symbol','rb','width','pid','dci_epoch','occasion','k2')


def coverage(public, grant):
    """Public calendar witness only; no runtime, source, debt or gateway access."""
    if grant is None or grant.width != 12 or grant.ue not in range(4):
        return None
    state = public.ues.get(grant.ue)
    if state is None or not state.completed:
        return None
    # This candidate is explicitly restricted to the current timing contract.
    if any(v != 0 for _,v in public.law.delays) or public.law.assembly_lead_ticks != 0:
        return None
    assembly = public.law.assembly(grant.interval[0]).tick
    cls, (_, period, phase) = next((c, v) for c,v in M.C.PERIODIC.items() if v[0] == grant.ue)
    epoch = min(999, assembly//R.MS)
    generation = epoch-(epoch-phase)%period
    if generation < phase:
        return None
    cg_start, cg_end = R.span(generation, 1, 2)
    if cg_end > assembly:
        return None
    return dict(ue=grant.ue, class_id=cls, generation_epoch=generation,
        cg_start_tick=cg_start, cg_end_tick=cg_end, dg_assembly_tick=assembly,
        event_publicly_completed=True, basis='public_calendar_IDEAL_STRUCTURE_zero_delay')


def alternatives(public, options, scope, original):
    """Indices in the SAME complete menu, SAME resources and local PID number."""
    if scope != FREE_SCOPE or len(options) <= 1:
        return (), None
    old = options[original]
    witness = coverage(public, old)
    if witness is None:
        return (), None
    shape = tuple(getattr(old,k) for k in RESOURCE_FIELDS)
    result = []
    for index, grant in enumerate(options):
        if grant is None or grant.ue == old.ue:
            continue
        state = public.ues.get(grant.ue)
        if state is None or state.completed or not (state.request_times or state.positive_bsr):
            continue
        if tuple(getattr(grant,k) for k in RESOURCE_FIELDS) == shape:
            result.append(index)
    return tuple(result), witness


def revise(public, options, menu, scope, original, logits):
    indices, witness = alternatives(public, options, scope, original)
    if not indices:
        return original, witness, indices
    # Python max retains first original physical index on equal actor logits.
    index = max(indices, key=lambda i: float(logits[int(menu.inverse[i])]))
    return index, witness, indices


class ModelPolicy(N.Q.ModelPolicy):
    def __init__(self, learner, *, enabled=False):
        if not learner.frozen or learner.allow_updates:
            raise ValueError('this opt-in probe accepts frozen deterministic actors only')
        super().__init__(learner, collect=False, deterministic=True)
        self.enabled = enabled
        self.decisions, self.triggers = [], []

    def choose(self, public):
        start = time.perf_counter()
        options, menu, stamp, scope = N.build_menu(public,use_vq=self.learner.use_vq)
        self.metrics['menu_and_features_seconds'] += time.perf_counter()-start
        self.metrics['menus'] += 1
        self.metrics['physical_rows'] += menu.size
        self.metrics['unique_rows'] += len(menu.features)
        if menu.size == 1:
            original = 0
            self.metrics['forced_actions'] += 1
        else:
            original,_,_ = self.learner.select_menu(menu,deterministic=True,record=False)
            self.metrics['learned_decisions'] += 1
        selected = original
        # No second forward unless the very narrow public prerequisite holds.
        start = time.perf_counter()
        indices, witness = alternatives(public, options, scope, original)
        self.metrics['covered_original_choices'] += int(witness is not None)
        if indices:
            self.metrics['eligible_replacements'] += 1
            with torch.no_grad():
                logits = self.learner.model.actor(menu.features).squeeze(-1)
            candidate = max(indices,key=lambda i:float(logits[int(menu.inverse[i])]))
            if self.enabled:
                selected = candidate
            old, new = options[original], options[candidate]
            assert public.legal_reference(old) and public.legal_reference(new)
            assert all(getattr(old,k)==getattr(new,k) for k in RESOURCE_FIELDS)
            self.triggers.append(dict(tick=public.tick,serial=public.serial,scope=scope,
                applied=self.enabled,original_index=original,candidate_index=candidate,
                original=asdict(old),candidate=asdict(new),coverage=witness,
                alternative_count=len(indices),
                original_logit=float(logits[int(menu.inverse[original])]),
                candidate_logit=float(logits[int(menu.inverse[candidate])]),
                original_score=float(menu.features[int(menu.inverse[original]),11]),
                candidate_score=float(menu.features[int(menu.inverse[candidate]),11]),
                original_vq=float(menu.features[int(menu.inverse[original]),21]),
                candidate_vq=float(menu.features[int(menu.inverse[candidate]),21]),
                candidate_public=asdict(public.ues[new.ue])))
        self.metrics['ranking_seconds'] += time.perf_counter()-start
        self.metrics['applied_replacements'] += selected != original
        if selected == original:
            self.metrics['untouched_exact_original_choices'] += 1
        assert stamp == (public.tick, public.serial)
        grant = options[selected]
        kind = 'end' if grant is None else 'small' if grant.width == 2 else 'full'
        self.metrics[('forced_' if scope != FREE_SCOPE else 'free_')+kind] += 1
        self.decisions.append(dict(tick=public.tick,serial=public.serial,scope=scope,
            original_index=original,selected_index=selected,changed=selected!=original,
            grant=asdict(grant) if grant is not None else None))
        return grant


class LearningEpisode(N.LearningEpisode):
    def __init__(self,*args,ranking_enabled=False,**kwargs):
        if kwargs.get('collect',False) or not kwargs.get('deterministic',True):
            raise ValueError('ranking probe is inference-only; no altered PPO collection')
        super().__init__(*args,**kwargs)
        if self.learner is None:
            raise ValueError('explicit frozen model required')
        if self.runtime.qualification()['reception'] != 'IDEAL_STRUCTURE':
            raise ValueError('CG coverage requires the registered ideal receiver')
        self.policy = ModelPolicy(self.learner,enabled=ranking_enabled)

    def result(self):
        result = super().result()
        result.update(ranking_identity=IDENTITY,ranking_enabled=self.policy.enabled,
            ranking_work=dict(self.policy.metrics))
        return result
