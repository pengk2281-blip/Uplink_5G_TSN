"""Limited common small-grant follow-up control over the padding-BSR kernel.

Only an already reported event-only UE with one outstanding 5B grant gains a
later, different-PID 32B new-grant opportunity. Physical legality, original
urgent maintenance, feedback visibility, debt accounting and PPO are retained.
Columns22/23 now carry common public pending metadata: old weights/checkpoints
are not silently qualified for this explicit feature/control successor.
"""
from collections import Counter
import copy
from dataclasses import asdict
import pickle
import time

from r20_6g_tsn.research import kj1_scenario_padding_bsr_v1 as N

Q, E, M, R, L = N.Q, N.Q.E, N.Q.M, N.Q.R, N.Q.L
IDENTITY = 'KJ1_PENDING_SMALL_FOLLOWUP_V1'
FEATURE_NAMES = Q.FEATURE_NAMES[:22] + (
    'public_pending_small_indicator',
    'public_pending_small_strict_feedback_gap_over_deadline')
DEFAULT_RECIPE = Q.DEFAULT_RECIPE
source_namespace = Q.E.source_namespace


def ordinary_candidates(public):
    """The predecessor's exact candidate predicate, including pending removal."""
    return M.PublicState.candidates(public)


def ordinary_view(public):
    """Call-local view for unmodified ordinary/urgent predecessor selection."""
    candidates = ordinary_candidates(public)
    view = copy.copy(public)
    view.candidates = lambda: candidates
    return view


def pending_small_ues(public):
    """Public eligibility only; returned grants are observations of own control.

    This does not assert actual buffer contents, actual RLC progress or success.
    Submitting a full follow-up makes the UE ineligible until feedback retires
    its pending transmissions. No ACK or service credit is synthesized here.
    """
    if not getattr(public, 'followup_enabled', False):
        return {}
    active = {}
    for grant in public.active:
        active.setdefault(grant.ue, []).append(grant)
    eligible = {}
    for ue, grants in active.items():
        state = public.ues.get(ue)
        if (ue < 4 or state is None or state.completed or len(grants) != 1
                or grants[0].width != 2
                or not (state.request_times or state.positive_bsr)):
            continue
        eligible[ue] = grants[0]
    return eligible


class PublicState(Q.PublicState):
    @classmethod
    def promote(cls, public, *, followup_enabled):
        if type(followup_enabled) is not bool:
            raise ValueError('explicit follow-up interface arm required')
        if type(public) is not Q.PublicState or public.tick != 0 or public.ues:
            raise ValueError('follow-up successor requires fresh public state')
        public.__class__ = cls
        public.followup_enabled = followup_enabled
        return public

    def candidates(self):
        return tuple(sorted(set(ordinary_candidates(self)) | set(pending_small_ues(self))))


def _ordinary_urgent(public, ordinary=None):
    ordinary = ordinary_candidates(public) if ordinary is None else ordinary
    limit = public.profile['mac_and_bearer']['sr_trans_max']-1
    return any(len(public.ues[ue].request_times) >= limit for ue in ordinary)


def _followup_allowed(public, grant, previous):
    return (grant is not None and grant.width == 12 and grant.ue == previous.ue
            and grant.pid != previous.pid
            and grant.interval[0] >= previous.interval[1]
            and public.legal(grant))


def action_allowed(public, grant):
    """Common action-domain predicate; public.legal remains physical legality.

    None is available in a free menu; at an urgent point the sole predecessor
    action (possibly None) is retained exactly.
    """
    ordinary = ordinary_candidates(public)
    if _ordinary_urgent(public, ordinary):
        return grant == M.CausalPolicy('DEADLINE').choose(ordinary_view(public))
    if grant is None:
        return True
    # Match the actual current new-grant directory, including its selected PID,
    # NDI, identifier and finite-horizon/calendar boundary, before scope checks.
    if not any(public.grant(grant.ue, row) == grant for row in public.rows()):
        return False
    if grant.ue in ordinary:
        return public.legal(grant)
    previous = pending_small_ues(public).get(grant.ue)
    return previous is not None and _followup_allowed(public, grant, previous)


def _physical_menu(public):
    """Reuse ordinary compressed legality; explicitly build only allowed extras.

    The predecessor optimized builder inlines legal predicates. Therefore the
    new domain is NOT implemented by overriding candidates()/legal() alone.
    Additional buckets pass both the limited interface and physical legal().
    """
    view = ordinary_view(public)
    view.law = E.E.AssemblyView(public.law)
    options, scope = E.E._physical_menu(view)
    extra = pending_small_ues(public)
    if not extra or not isinstance(options, E.E.PhysicalMenu):
        return options, scope
    buckets = list(options.buckets)
    full_rows = tuple(row for row in view.rows() if row[4] == 12)
    for ue, previous in sorted(extra.items()):
        additions = []
        for row in full_rows:
            grant = view.grant(ue, row)
            if not _followup_allowed(view, grant, previous):
                continue
            key = (ue, grant.pid, grant.ndi, row[0], row[1], row[2], row[4])
            if additions and additions[-1][0] == key:
                additions[-1][1].append(row)
            else:
                additions.append((key, [row]))
        buckets.extend((ue, key[1], key[2], rows) for key, rows in additions)
    # Same UE/calendar/width/RB order as the full reference menu. Old buckets
    # retain their relative order and every ordinary physical row is retained.
    buckets.sort(key=lambda b: (b[0], R.span(b[3][0][0], b[3][0][1], b[3][0][2])[0],
                                -b[3][0][4], b[3][0][3]))
    return (E.E.PhysicalMenu(f'E1:{public.serial}', buckets),
            'complete_notified_new_grants_plus_pending_small_full_plus_end')


def physical_options(public):
    options, scope = _physical_menu(public)
    return tuple(options), scope


def _pending_rows(public, rows, ues):
    pending = pending_small_ues(public)
    result = []
    for row, ue in zip(rows, ues):
        if ue not in pending:
            result.append(row[:22]+(0., 0.))
            continue
        grant = pending[ue]
        # A ready==tick record is not yet public. +1 is the earliest integer
        # instant satisfying ready<tick, not a promise of another control point.
        gap = max(0, grant.interval[1]+R.DECODE+1-public.tick)/public.debt.D
        # Keep confirmed bytes/age and original VQ. The unknown in-flight bytes
        # are neither deducted from debt nor credited to completion features.
        result.append(row[:19]+(0., 0., row[21], 1., gap))
    return tuple(result)


def public_features(public, options, *, use_vq):
    rows = Q.public_features(public, options, use_vq=use_vq)
    return _pending_rows(public, rows, [g.ue if g is not None else None for g in options])


def build_menu(public, *, use_vq):
    if type(use_vq) is not bool:
        raise ValueError('explicit VQ arm required')
    if not pending_small_ues(public):
        # Exact numerical/order reference for the disabled or unchanged domain.
        return Q.build_menu(public, use_vq=use_vq)
    options, scope = _physical_menu(public)
    view = copy.copy(public)
    view.law = E.E.AssemblyView(public.law)
    if isinstance(options, E.E.PhysicalMenu):
        rows = E.bucket_features(view, options, False)
        ues = [ue for ue, _, _, _ in options.buckets]+[None]
        rows = Q.opportunity_rows(view, rows, ues, use_vq=use_vq)
        rows = _pending_rows(view, rows, ues)
        counts = [len(group) for _, _, _, group in options.buckets]+[1]
    else:
        # Urgent maintenance remains the predecessor action. Use the ordinary
        # view for its demand feature too; extras cannot alter a forced menu.
        view = ordinary_view(public)
        rows = public_features(view, options, use_vq=use_vq)
        counts = [1]*len(options)
    return options, E.NumericMenu(rows, counts), (public.tick, public.serial), scope


class DeadlinePolicy:
    """Frozen public DEADLINE ranking/cleanup on the common successor menu."""
    model_identity = IDENTITY
    name = 'DEADLINE'

    def __init__(self):
        self.metrics = Counter()
        self.last_decision = None

    def choose(self, public):
        options, scope = _physical_menu(public)
        extra = pending_small_ues(public)
        positive_extra = 0
        offered_extra = 0
        if not isinstance(options, E.E.PhysicalMenu):
            selected = options[0]
        else:
            best, selected, first_small = None, None, {}
            cache = {}
            for bucket, (ue, _, _, rows) in enumerate(options.buckets):
                grant = options.grant(bucket, 0)
                if ue in extra:
                    offered_extra += len(rows)
                if grant.width == 2:
                    first_small.setdefault(ue, grant)
                    continue
                state = public.ues[ue]
                cg_block = grant.slot == 0 and any(u == ue for u, _, _ in R.periodic_owner(grant.epoch))
                key = state.lo, state.hi, state.completed, grant.interval, cg_block
                if key not in cache:
                    cache[key] = public.score(grant)
                score = cache[key]
                if score <= 0:
                    continue
                if ue in extra:
                    positive_extra += len(rows)
                # Within one UE, bucket order preserves the original full-row
                # index ordering; all RB variants in a bucket have equal score.
                rank = score, -state.hi, -grant.interval[0], -ue, -bucket
                if best is None or rank > best:
                    best, selected = rank, grant
            if selected is None and first_small:
                ue = min(first_small, key=lambda u: (public.ues[u].first_sr, u))
                selected = first_small[ue]
        followup = selected is not None and selected.ue in extra
        entry = public.debt.entries.get(selected.ue) if selected is not None else None
        self.last_decision = dict(
            tick=public.tick, serial=public.serial, scope=scope,
            forced=scope == 'common_urgent_SR_maintenance',
            extra_eligible_ues=len(extra), offered_extra_physical_actions=offered_extra,
            positive_extra_physical_actions=positive_extra,
            selected_followup=followup,
            selected_kind='end' if selected is None else 'small' if selected.width == 2 else 'full',
            selected_ue=selected.ue if selected is not None else None,
            previous_small=asdict(extra[selected.ue]) if followup else None,
            confirmed_protocol_bytes=entry.octet_mask.bit_count() if entry is not None else 0,
            public_request_debt_normalized=(public.request_debt.normalized(selected.ue)
                                            if selected is not None else 0.),
            first_SR_age_ticks=(public.tick-public.ues[selected.ue].first_sr
                                if selected is not None and public.ues[selected.ue].first_sr >= 0 else None))
        self.metrics['decisions'] += 1
        self.metrics['selected_followup'] += followup
        self.metrics['offered_extra_physical_actions'] += offered_extra
        self.metrics['menus_with_extra_actions'] += offered_extra > 0
        self.metrics['menus_with_positive_extra_actions'] += positive_extra > 0
        self.metrics['positive_extra_physical_actions'] += positive_extra
        self.metrics['extra_eligible_ues'] += len(extra)
        return selected


class ScenarioPPO(Q.ScenarioPPO):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.feature_names = FEATURE_NAMES
        self.schema_identity = IDENTITY

    def select_menu(self, menu, *, deterministic=False, record=False):
        if self.feature_names != FEATURE_NAMES or self.schema_identity != IDENTITY:
            raise ValueError('explicit pending-small feature schema required')
        return L.SharedCandidatePPO.select_menu(self, menu, deterministic=deterministic, record=record)


class ModelPolicy(Q.ModelPolicy):
    def choose(self, public):
        if self.learner.feature_names != FEATURE_NAMES or self.learner.schema_identity != IDENTITY:
            raise ValueError('old weights/schema are not implicitly qualified for follow-up control')
        start = time.perf_counter()
        options, menu, stamp, scope = build_menu(public, use_vq=self.learner.use_vq)
        self.metrics['menu_and_features_seconds'] += time.perf_counter()-start
        self.metrics['menus'] += 1
        self.metrics['physical_rows'] += menu.size
        self.metrics['unique_rows'] += len(menu.features)
        nonzero = bool(menu.features[:, 21].abs().sum())
        self.metrics['menus_with_nonzero_VQ'] += int(nonzero)
        if menu.size == 1:
            index = 0
            self.metrics['forced_actions'] += 1
        else:
            start = time.perf_counter()
            index, _, _ = self.learner.select_menu(menu, deterministic=self.deterministic, record=self.collect)
            self.metrics['actor_and_record_seconds'] += time.perf_counter()-start
            self.metrics['learned_decisions'] += 1
            self.metrics['learned_menus_with_nonzero_VQ'] += int(nonzero)
            feature = menu.features[menu.inverse[index]]
            self.metrics['free_'+('end' if feature[0] else 'small' if feature[1] else 'full')] += 1
            self.metrics['free_positive_available'] += int(bool((menu.features[:, 11] > 0).any()))
            self.metrics['free_zero_score_with_positive_available'] += int(
                feature[11] <= 0 and bool((menu.features[:, 11] > 0).any()))
        if stamp != (public.tick, public.serial):
            raise ValueError('state changed during policy selection')
        return options[index]


class LearningEpisode(N.LearningEpisode):
    def __init__(self, *args, followup_enabled, **kwargs):
        if type(followup_enabled) is not bool:
            raise ValueError('explicit common follow-up interface arm required')
        learner = kwargs.get('learner')
        if learner is not None and (learner.feature_names != FEATURE_NAMES or learner.schema_identity != IDENTITY):
            raise ValueError('old learner checkpoint requires an explicit future adaptation protocol')
        super().__init__(*args, **kwargs)
        PublicState.promote(self.public, followup_enabled=followup_enabled)
        self.followup_enabled = followup_enabled
        self.policy = (DeadlinePolicy() if self.learner is None else
                       ModelPolicy(self.learner, collect=self.collect,
                                   deterministic=kwargs.get('deterministic', True)))

    def result(self):
        result = super().result()
        result.update(identity=IDENTITY, feature_schema=FEATURE_NAMES,
                      followup_enabled=self.followup_enabled,
                      policy_work=dict(self.policy.metrics),
                      old_learner_weights_qualified=False)
        return result

    def checkpoint_bytes(self):
        return pickle.dumps(dict(format=IDENTITY, wireless=N.W.IDENTITY,
            feature_schema=FEATURE_NAMES, followup_enabled=self.followup_enabled,
            endpoint=asdict(self.runtime.endpoints), timing=asdict(self.runtime.law),
            episode=self), protocol=5)

    @classmethod
    def restore_bytes(cls, data):
        bundle = pickle.loads(data)
        if (bundle.get('format') != IDENTITY or bundle.get('wireless') != N.W.IDENTITY
                or bundle.get('feature_schema') != FEATURE_NAMES):
            raise ValueError('explicit pending-small successor checkpoint required')
        episode = bundle['episode']
        if (not isinstance(episode, cls) or not isinstance(episode.public, PublicState)
                or not isinstance(episode.runtime, N.IndexedScenarioRuntime)
                or type(bundle.get('followup_enabled')) is not bool
                or bundle['followup_enabled'] != episode.followup_enabled
                or bundle['followup_enabled'] != episode.public.followup_enabled
                or bundle['endpoint'] != asdict(episode.runtime.endpoints)
                or bundle['timing'] != asdict(episode.runtime.law)):
            raise ValueError('follow-up checkpoint binding mismatch')
        return episode
