"""Exact public best-grant summary reuse; no policy/learning changes.

Cache scope is one observe interval. UE-local versions protect eligibility,
PID/recovery/marginal state. Every query rebuilds available geometry and its
public next-full opportunity. RB-independent summaries are rebound to the
current first legal RB. Stable original geometry/NEW/recovery ties are kept.
"""
from collections import Counter
from fractions import Fraction
import time

from r20_6g_tsn.research import kj1_bc_root_batch_cache_v4 as fast
from r20_6g_tsn.research import kj1_bc_incremental_menu_v1 as previous
from r20_6g_tsn.research import standard_nr_kj1_causal_adapter_v1 as A
from r20_6g_tsn.research import standard_nr_kj1_factorized_policy_v1 as factorized
from r20_6g_tsn.research import kj1_bc_stochastic_v11 as Q

FAMILY = Q.FAMILY


class SummaryCacheAdapter(fast.RootCacheAdapter):
    def _summary_reset(self):
        self._summary_entries_v16 = {}
        self._summary_queries_v16 = {}
        if not hasattr(self, 'summary_cost_v16'):
            self.summary_cost_v16 = Counter()
        self.summary_cost_v16['observe_resets'] += 1

    def _bc_reset(self):
        super()._bc_reset()
        self._summary_reset()


def install(owner):
    if type(owner) is SummaryCacheAdapter:
        return owner
    fast.install(owner)
    owner.__class__ = SummaryCacheAdapter
    owner._summary_reset()
    return owner


def _geometry_best(owner, cohort, row, cs, ce, work):
    """Original descriptor/ranking expressions, restricted to one geometry."""
    work['geometry_recomputations'] += 1
    new = owner._new_descriptor(cohort, row, cs, ce)
    if new is None:
        return None
    ue = new[0]
    state = owner._states.get(cohort.ue_ids[0])
    variants = [new]
    if state is not None:
        for old in state.recoveries.values():
            if owner._tbs(old) != (5 if row[4] == 2 else 32):
                continue
            if owner._legal_values(ue, row[0], row[1], row[6], row[7], old.pid, cs, ce):
                variants.append((ue, row, old.pid, old.ndi, 'retx', old))
    best = None
    for mi, desc in enumerate(variants):
        work['rank_descriptors'] += 1
        origin = row[6] if desc[4] == 'new' else owner._tb_origins[desc[5].grant_id].interval[0]
        values = owner._rank_scalars(ue, cohort, row, origin, row[4] == 2)
        priority = (values[0], values[1], -values[2], -values[3])
        if best is None or (*priority, -mi) > (*best[1], -best[2]):
            best = (desc, priority, mi)
    return best


def best_public_representatives(owner, view, guard=lambda: None):
    began = time.perf_counter(); groups = {}; best = {}; work = Counter()
    if not (view.occasion and view.rows):
        return best, work, time.perf_counter()-began
    for ri, row in enumerate(view.rows):
        te, sl, sy, _, width, k2, start, finish = row
        groups.setdefault((te, sl, sy, width, k2, start, finish), (ri, row))
    dependencies = {}
    for geometry, (_, row) in groups.items():
        guard()
        dependencies[geometry] = owner._later_full_finish(row[7]+A.DECODE) if row[4] == 2 else None
    signature = tuple((geometry, dependencies[geometry]) for geometry in groups)
    queries = owner._summary_queries_v16
    query_id = queries.setdefault(signature, len(queries))
    ep, name, _ = view.occasion
    cs, ce = A.span(ep, 0, {'first': 0, 'middle': 8, 'late': 12}[name])
    for cohort in view.cohorts:
        guard()
        local = (cohort.ue_ids, tuple(owner._inc_versions[u] for u in cohort.ue_ids))
        entry = owner._summary_entries_v16.get(local)
        if entry is None:
            entry = {'geometries': {}, 'query_id': None, 'winner': None}
            owner._summary_entries_v16[local] = entry
            work['cold_cohorts'] += 1
        if entry['query_id'] == query_id:
            winner = entry['winner']
            work['whole_winner_hits'] += 1
        else:
            winner = None; winner_key = None
            for geometry, (ri, row) in groups.items():
                guard(); work['geometry_visits'] += 1
                dep = dependencies[geometry]
                cached = entry['geometries'].get(geometry)
                if cached is not None and cached[0] == dep:
                    candidate = cached[1]
                    work['geometry_hits'] += 1
                else:
                    if cached is not None: work['report_invalidations'] += 1
                    candidate = _geometry_best(owner, cohort, row, cs, ce, work)
                    entry['geometries'][geometry] = (dep, candidate)
                if candidate is None: continue
                desc, priority, mi = candidate
                key = (*priority, -ri, -mi)
                if winner_key is None or key > winner_key:
                    winner_key = key; winner = (geometry, candidate)
            entry['query_id'] = query_id; entry['winner'] = winner
        if winner is not None:
            geometry, (desc, priority, _) = winner
            current_row = groups[geometry][1]
            if desc[1][3] != current_row[3]: work['first_rb_rebindings'] += 1
            current_desc = (desc[0], current_row, *desc[2:])
            best[cohort.ue_ids] = (current_desc, priority)
    work['cohorts'] = len(best)
    owner.summary_cost_v16.update(work)
    return best, work, time.perf_counter()-began


class AlignedRoot31(factorized.FreeRoot):
    def __init__(self, owner, *, guard=lambda: None):
        install(owner); self.owner = owner; self.view = owner.menu(); self.cohorts = []
        chosen, self.work, self.summary_seconds = best_public_representatives(owner, self.view, guard)
        actions = []; priorities = []
        for cohort in self.view.cohorts:
            if cohort.ue_ids not in chosen: continue
            descriptor, priority = chosen[cohort.ue_ids]
            actions.append(previous._materialize(owner, descriptor))
            self.cohorts.append(cohort); priorities.append(priority)
        actions.append(self.view.advance); priorities.append((0., 0., 0., 0.))
        self.public_priorities = tuple(priorities)
        begin = time.perf_counter(); self.menu = fast.PackedRootListMenu31(owner, actions)
        self.feature_seconds = time.perf_counter()-begin
        self.geometry_seconds = self.summary_seconds

    conditional = previous.IncrementalFreeRoot31.conditional


# Selectors/session below are copied verbatim from frozen v11 except explicitly
# named construction/import sites. The preparation script checks these copies.

def select_free(learner, owner, *, deterministic=False):
    from r20_6g_tsn.research.kj1_bc_summary_incremental_v16 import AlignedRoot31
    from r20_6g_tsn.research.kj1_td_vq_public_v1 import _pack
    start = time.perf_counter();root = AlignedRoot31(owner, guard=learner.guard)
    times = dict(root_build=time.perf_counter()-start)
    start = time.perf_counter()
    i, lp, value = learner.select_menu(root.menu, head='FREE_ROOT', deterministic=deterministic)
    times['root_network_sample'] = time.perf_counter()-start
    start = time.perf_counter();child = root.conditional(i)
    times['conditional_build'] = time.perf_counter()-start
    first, second, j = _pack(root.menu), None, None
    if child is None:
        action = root.menu.action(i)
    else:
        start = time.perf_counter()
        j, extra, _ = learner.select_menu(child, head='PHYSICAL', deterministic=deterministic)
        times['conditional_network_sample'] = time.perf_counter()-start
        action = child.action(j);lp += extra;second = _pack(child)
    if action not in owner.menu():
        raise RuntimeError('factorized nonphysical action')
    row = dict(mode='FREE_FACTORIZED',root_payload=first,root_index=i,child_payload=second,child_index=j,
               log_prob=lp,value=value,action_id=action.action_id,reward=0.,terminated=False,policy_family=FAMILY)
    return action,row,root,child,times


def select(learner, owner, *, deterministic=False):
    from r20_6g_tsn.research import kj1_bc_root_batch_cache_v4 as fast
    from r20_6g_tsn.research.standard_nr_kj1_empty_menu_shortcut_v1 import maintenance_options
    from r20_6g_tsn.research.kj1_td_vq_public_v1 import _pack
    install(owner);start=time.perf_counter();target,options=maintenance_options(owner)
    query=time.perf_counter()-start
    if options:
        start=time.perf_counter();menu=fast.ListMenu31(owner, options);build=time.perf_counter()-start
        i,lp,value=learner.select_menu(menu,head='PHYSICAL',deterministic=deterministic)
        action=menu.action(i)
        if action not in owner.menu():raise RuntimeError('maintenance nonphysical action')
        row=dict(mode='MAINTENANCE',root_payload=_pack(menu),root_index=i,child_payload=None,child_index=None,
                 log_prob=lp,value=value,action_id=action.action_id,target_ue=target,reward=0.,terminated=False,
                 policy_family=FAMILY)
        return action,row,None,menu,dict(maintenance_query=query,maintenance_build=build)
    result=select_free(learner,owner,deterministic=deterministic);result[-1]['maintenance_query']=query
    return result


class StochasticSession(Q.StochasticSession):
    def __init__(self, runner, learner, *, end_tick, binding, technical=False):
        if binding.get('policy_family') != FAMILY or not isinstance(learner, Q.StochasticJointLearner):
            raise ValueError('explicit stage-aware session binding required')
        super().__init__(runner, learner, end_tick=end_tick, binding=binding, technical=technical)

    def step(self):
        # Same transactional control/session logic as frozen TDSession.step;
        # only selector import points to this explicit stage-aware policy.
        from r20_6g_tsn.research.kj1_bc_summary_incremental_v16 import select
        from r20_6g_tsn.research.kj1_td_vq_runner_v1 import K
        if self.loop['complete']: raise ValueError('complete session already closed')
        if not self.loop['open']:
            i = self.loop['control_index']
            if i == len(self.ticks):
                self.runner.advance(self.end_tick); self._pay_previous()
                if not self.rows: raise ValueError('empty trajectory')
                self.rows[-1]['terminated'] = True
                self.loop['complete'] = True
                return None
            self.runner.advance(self.ticks[i]); self._pay_previous()
            self.loop['open'] = True
        self.runner.check()
        with self.runner.transition():
            action, row, root, child, parts = select(self.learner, self.runner.public)
            self.runner.check_action(action)
            row.update(K.action_row(self.runner, action))
            row['reward'] = Fraction(0)
            nbytes = len(row['root_payload']) + len(row['child_payload'] or b'')
            if self.payload_bytes + nbytes > self.learner.max_buffer_bytes:
                raise RuntimeError('complete replay storage cap, no trimming')
            if action.kind == 'advance':
                self.loop['open'] = False
                self.loop['control_index'] += 1
            else:
                self.runner.commit(action)
                self.loop['grants'] += 1
            self.rows.append(row); self.payload_bytes += nbytes
            self.loop['journal_rows'] += 1
            self.loop['selection_attempts'] += 1
        return action, row, parts
