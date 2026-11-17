"""Single-public-pass labels for the explicitly authorized bounded BC repair.

This is an engineering successor to kj1_causal_teacher_bc_v1.  The teacher,
primary tie semantics, complete factorized menus and BC target are unchanged.
The free-rule traversal returns both its exact stable winner and each cohort's
best primary priority, replacing the predecessor's second full rank traversal.
No private runner/tape/endpoint, policy sampling, or optimizer is used here.
"""
from collections import Counter
import copy
import time

from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as A
from r20_6g_tsn.research.kj1_td_vq_public_v1 import PublicDebtAdapter
from r20_6g_tsn.research.kj1_bc_incremental_menu_v1 import (
    install, FreeRoot31, ListMenu31)
from r20_6g_tsn.research.standard_nr_kj1_empty_menu_shortcut_v1 import maintenance_options
from r20_6g_tsn.research.kj1_td_joint_learner_v1 import content_digest
from r20_6g_tsn.research.kj1_causal_teacher_bc_v1 import (
    _primary_rank, _masked_payload, representation_audit, common_initial_model,
    evaluate_bc, BoundedBC)


def _free_rule_and_priorities(owner, view, guard):
    """Original grouped rule's free branch, with a second output per cohort.

    Stable ordering is unchanged: view.cohorts, first physical row of each
    geometry, NEW then recovery insertion order, and rank (-ci,-ri,-mi).
    The per-cohort primary maximum ignores only those stable tie components.
    Legality and score routines are the original public adapter's routines.
    """
    groups = {}
    for ri, row in enumerate(view.rows):
        te, sl, sy, _, width, k2, start, finish = row
        groups.setdefault((te, sl, sy, width, k2, start, finish), (ri, row))
    work = Counter(physical_rows=len(view.rows), geometry_groups=len(groups),
                   full_rank_passes=1)
    primary = {}
    if not groups:
        return view.advance, primary, work
    epoch, name, _ = view.occasion
    cs, ce = A.span(epoch, 0, {'first': 0, 'middle': 8, 'late': 12}[name])
    best = ((0., 0., 0., 0., -len(view.cohorts), 0, 0), None)
    for ci, cohort in enumerate(view.cohorts):
        guard()
        state = owner._states.get(cohort.ue_ids[0])
        cohort_best = None
        for ri, row in groups.values():
            guard()
            work['geometry_groups_visited'] += 1
            new = owner._new_descriptor(cohort, row, cs, ce)
            if new is None:
                continue
            ue = new[0]
            variants = [new]
            if state is not None:
                for old in state.recoveries.values():
                    if owner._tbs(old) != (5 if row[4] == 2 else 32):
                        continue
                    if owner._legal_values(ue, row[0], row[1], row[6], row[7], old.pid, cs, ce):
                        variants.append((ue, row, old.pid, old.ndi, 'retx', old))
            for mi, desc in enumerate(variants):
                work['rank_descriptors_visited'] += 1
                origin = (row[6] if desc[4] == 'new' else
                          owner._tb_origins[desc[5].grant_id].interval[0])
                values = owner._rank_scalars(ue, cohort, row, origin, row[4] == 2)
                priority = values[0], values[1], -values[2], -values[3]
                if cohort_best is None or priority > cohort_best:
                    cohort_best = priority
                rank = (*priority, -ci, -ri, -mi)
                if rank > best[0]:
                    best = rank, desc
        if cohort_best is not None:
            primary[cohort.ue_ids] = cohort_best
    teacher = view.advance if best[1] is None else owner._materialize(best[1])
    return teacher, primary, work


def causal_teacher_label(owner, *, source, root_factory=FreeRoot31,
                         menu_factory=ListMenu31, guard=lambda: None):
    """Return exact action, JSON metadata, and v1-compatible complete sample.

    install() affects only disposable deterministic caches on this independent
    public owner.  Callers must never pass an old live worker's owner.  The
    caller verifies TRAIN provenance and freezes the shared budget; guard
    throttling and durable per-label output are deliberately caller-owned.
    """
    if not isinstance(owner, PublicDebtAdapter):
        raise TypeError('bound public debt adapter required')
    if source.get('role') != 'TRAIN' or not source.get('source_id'):
        raise ValueError('explicit registered TRAIN source required')
    guard()
    install(owner)
    owner._ensure_activity()
    begin = time.perf_counter()
    target_ue, options = maintenance_options(owner)
    maintenance_seconds = time.perf_counter() - begin
    rank_seconds = 0.
    work = Counter(full_rank_passes=0)
    build_begin = time.perf_counter()
    if options:
        mode = 'MAINTENANCE'
        menu = menu_factory(owner, options)
        before_rank = time.perf_counter()
        ranks = [_primary_rank(owner, action, maintenance=True) for action in menu.options]
        best = max(ranks)
        accepted = tuple(j for j, rank in enumerate(ranks) if rank == best)
        # Complete NEW maintenance options follow the original physical row
        # order. A rank tie selects the first row/RB exactly as -ri does in
        # GroupedActiveAdapter.rule_select's earliest-uncovered-SR branch.
        i = accepted[0]
        teacher = menu.options[i]
        rank_seconds = time.perf_counter() - before_rank
        child = None
        j, child_accepted, child_priority = None, (), None
        work.update(maintenance_options=len(options), maintenance_rank_passes=1)
    else:
        mode = 'FREE_FACTORIZED'
        view = owner.menu()
        before_rank = time.perf_counter()
        teacher, primary, work = _free_rule_and_priorities(owner, view, guard)
        rank_seconds = time.perf_counter() - before_rank
        root = root_factory(owner)
        menu = root.menu
        if teacher.kind == 'advance':
            i = len(root.cohorts)
        else:
            matches = [k for k, cohort in enumerate(root.cohorts)
                       if teacher.ue_ids[0] in cohort.ue_ids]
            if len(matches) != 1:
                raise ValueError('exact teacher is not uniquely represented by root cohort')
            i = matches[0]
        if any(cohort.ue_ids not in primary for cohort in root.cohorts):
            raise ValueError('single rank pass lacks a represented cohort priority')
        ranks = [primary[cohort.ue_ids] for cohort in root.cohorts]
        ranks.append((0., 0., 0., 0.))
        best = max(ranks)
        accepted = tuple(k for k, rank in enumerate(ranks) if rank == best)
        child = root.conditional(i)
        if child is None:
            if menu.action(i) != teacher:
                raise ValueError('advance teacher mapping mismatch')
            j, child_accepted, child_priority = None, (), None
        else:
            try:
                j = child.options.index(teacher)
            except ValueError as exc:
                raise ValueError('exact teacher absent from complete conditional menu') from exc
            # This is only the selected complete child, not a second global
            # pass. Rank scalar cache entries from the global pass are reused.
            child_ranks = [_primary_rank(owner, action) for action in child.options]
            child_priority = max(child_ranks)
            child_accepted = tuple(k for k, rank in enumerate(child_ranks)
                                   if rank == child_priority)
            if child_priority != ranks[i]:
                raise ValueError('single-pass and complete-child teacher priorities disagree')
    if i not in accepted or (child is not None and j not in child_accepted):
        raise ValueError('exact stable teacher absent from primary-equivalent targets')
    if teacher not in owner.menu():
        raise ValueError('public teacher generated a nonphysical action')
    sample = dict(mode=mode, source=copy.deepcopy(source), tick=owner.tick, used=owner.used,
                  action_id=teacher.action_id, action_kind=teacher.kind,
                  root_payload=_masked_payload(menu), root_index=i,
                  root_targets=accepted,
                  child_payload=None if child is None else _masked_payload(child),
                  child_index=j, child_targets=child_accepted)
    sample['identity'] = content_digest(sample)
    metadata = dict(source=copy.deepcopy(source), tick=owner.tick, used=owner.used,
                    mode=mode, action_id=teacher.action_id, action_kind=teacher.kind,
                    target_ue=target_ue, root_index=i, root_rows=menu.size,
                    root_target_count=len(accepted), root_priority=list(best),
                    child_index=j, child_rows=0 if child is None else child.size,
                    child_target_count=len(child_accepted),
                    child_priority=None if child_priority is None else list(child_priority),
                    exact_teacher_in_target=True, complete_physical_target_sets=True,
                    vq_masked=True, source_role='TRAIN', private_inputs=False,
                    teacher_rule_seconds=rank_seconds,
                    mapping_and_tie_seconds=time.perf_counter() - build_begin - rank_seconds,
                    maintenance_query_seconds=maintenance_seconds,
                    single_public_rank_pass=True, work=dict(work),
                    sample_identity=sample['identity'])
    return teacher, metadata, sample


def label(owner, source, guard=lambda: None):
    """Compact collector API; causal_teacher_label retains the v1 keywords."""
    return causal_teacher_label(owner, source=source, guard=guard)
