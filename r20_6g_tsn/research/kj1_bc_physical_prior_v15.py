"""One physical prior successor; v11 root and all v10 scores remain fixed.

The prior gives equal mass to exact base-public feature classes before learned
scores, not equal mass to every aliased logical cohort. All actions remain.
The 28 non-VQ columns define the prior in BOTH arms: a VQ-only partition must
not create a free policy change when VQ weights are zero. This is a new policy
family, not compression equivalence or an assertion of MDP state equivalence.
Sampling, stored behavior likelihood and whole-control PPO share this law.
No experiment, labels, fitting, environment access or implicit update on import.
"""
import copy
import math
import time
from fractions import Fraction
from types import FunctionType

import torch

from r20_6g_tsn.research import kj1_bc_gate_rank_v6 as G
from r20_6g_tsn.research import kj1_td_joint_learner_v1 as T
from r20_6g_tsn.research.kj1_rtg_joint_learner_v1 import RTGJointLearner, bind_rtg
from r20_6g_tsn.research.standard_nr_kj1_shared_distribution_v1 import SharedMenu
from r20_6g_tsn.research.kj1_td_vq_runner_v1 import TDSession

FAMILY = 'KJ1_BASE28_CLASS_PRIOR_ROOT_AND_PHYSICAL_FIXED_V10_V15'
FORMAT = 'KJ1_STOCHASTIC_JOINT_LEARNER_V15'


def base_class_counts(features, counts, grant_mask):
    """Canonical byte classes independent of codec group splits and VQ input."""
    keys = [row[:28].contiguous().numpy().tobytes() for row in features.detach()]
    total = {}
    for g, key in enumerate(keys):
        if bool(grant_mask[g]):
            total[key] = total.get(key, 0) + int(counts[g])
    return torch.tensor([total[k] if bool(grant_mask[g]) else 1
                         for g, k in enumerate(keys)], dtype=torch.float64)


class RootDistribution(G.FreeDistribution):
    """P(a|grant) proportional to exp(score(a))/base_class_size(a).

    Wait/grant gate is byte-for-byte the prior v7 gate. Within a base class,
    learned VQ scores can differentiate choices; the prior itself cannot.
    """
    def __init__(self, model, features, counts, inverse, *, need_value=True):
        super().__init__(model, features, counts, inverse)
        self.class_counts = base_class_counts(self.features, self.counts, self.grant_mask)
        if self.has_grants:
            z = self.logits.double() - self.class_counts.log()
            logZ = torch.logsumexp((z + self.counts.double().log())[self.grant_mask], 0)
            self.conditional_log_probs = torch.where(self.grant_mask, z-logZ, -torch.inf)
            self.individual_log_probs = torch.where(self.grant_mask,
                self.log_grant+self.conditional_log_probs, self.log_wait)
            self.group_probs = self.individual_log_probs.exp()*self.counts.double()
        self.value = None
        if need_value:
            weights = self.counts.double()
            pooled = ((self.features.double()*weights[:, None]).sum(0)/weights.sum()).float()
            self.value = model.critic(pooled).squeeze(-1)
            if not torch.isfinite(self.value):
                raise FloatingPointError('nonfinite public value')
        self.members = [[] for _ in self.counts]
        for i, g in enumerate(self.inverse):
            self.members[g].append(i)

    def score_argmax(self):
        """Learned cohort score order, NOT logical probability MAP."""
        if not self.has_grants:
            return self.wait_index
        maximum = self.logits[self.grant_mask].max()
        return next(i for i, g in enumerate(self.inverse)
                    if bool(self.grant_mask[g]) and self.logits[g] == maximum)

    def sample(self, generator):
        # Exactly the registered hierarchy: gate, codec group, actual member.
        if not self.has_grants:
            return self.wait_index, float(self.log_wait.detach())
        if float(torch.rand((), generator=generator)) >= float(self.grant_probability.detach()):
            return self.wait_index, float(self.log_wait.detach())
        conditional = self.conditional_log_probs.exp()*self.counts
        group = int(torch.multinomial(conditional, 1, generator=generator))
        members = self.members[group]
        index = members[int(torch.randint(len(members), (1,), generator=generator))]
        return index, float(self.log_prob(index).detach())


class PhysicalDistribution(T.Counted31Distribution):
    """Uniform base-public feature-class prior, preserving every logical action.

    A policy-law change, not physical equivalence or a compression optimization.
    VQ does not define the prior class; it may act through learned logits.
    """
    def __init__(self, model, features, counts, *, need_value=True):
        super().__init__(model.grant_view(), features, counts, need_value=need_value)
        self.class_counts = base_class_counts(features, counts, torch.ones(len(counts), dtype=torch.bool))
        adjusted = self.logits.double() - self.class_counts.log()
        self.logZ = torch.logsumexp(adjusted + counts.double().log(), 0)
        self.individual_log_probs = adjusted - self.logZ
        self.group_probs = self.individual_log_probs.exp() * counts.double()


def physical_distribution(model, features, counts, *, need_value=True):
    return PhysicalDistribution(model, features, counts, need_value=need_value)


def macro_terms(model, row, *, need_value=True):
    if row.get('policy_family') != FAMILY:
        raise ValueError('old/unknown behavior probability family')
    f, c, inv = T.unpack31(row['root_payload'])
    if row['mode'] == 'FREE_FACTORIZED':
        root = RootDistribution(model, f, c, inv, need_value=need_value)
        lp = root.log_prob(row['root_index'])
        is_wait = row['root_index'] == root.wait_index
        if is_wait != (row['child_payload'] is None):
            raise ValueError('missing or spurious conditional physical menu')
    elif row['mode'] == 'MAINTENANCE':
        if row['child_payload'] is not None:
            raise ValueError('maintenance has only physical head')
        root = physical_distribution(model, f, c, need_value=need_value)
        lp = root.log_prob(row['root_index'], inv)
    else:
        raise ValueError('unknown stage routing')
    if row['child_payload'] is not None:
        f, c, inv = T.unpack31(row['child_payload'])
        child = physical_distribution(model, f, c, need_value=False)
        lp = lp+child.log_prob(row['child_index'], inv)
    elif row['child_index'] is not None:
        raise ValueError('child index without menu')
    return lp, root.value


# Reuse EXACT whole-occasion ratio, single clip, RTG target and value loss.
# Only stage-aware log probability recomputation changes; no old global patched.
_batch_loss = FunctionType(T.batch_loss.__code__, dict(T.batch_loss.__globals__, macro_terms=macro_terms),
                          'stage_aware_joint_loss', T.batch_loss.__defaults__)
_batch_loss.__kwdefaults__ = T.batch_loss.__kwdefaults__


class StochasticJointLearner(RTGJointLearner):
    def __init__(self, source_model, config, *, seed, feature_names, max_buffer_bytes,
                 guard=None, allow_updates=False, training_identity=None):
        super().__init__(config, seed=seed, feature_names=feature_names,
                         max_buffer_bytes=max_buffer_bytes, guard=guard,
                         allow_updates=allow_updates, training_identity=training_identity)
        self.model = copy.deepcopy(source_model)
        self.model.requires_grad_(True)
        self.initial_model_digest = T.content_digest(self.model.state_dict())
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config['learning_rate'], eps=config['adam_eps'])
        self.technical_updates = 0

    def select_menu(self, menu, *, head, deterministic=False, record=False):
        self.guard(); menu._live()
        if record or deterministic:
            raise ValueError('this registered adapter requires stochastic complete-control recording')
        with torch.no_grad():
            if head == 'FREE_ROOT':
                d = RootDistribution(self.model, menu.features, menu.multiplicities, menu.inverse)
                index, lp = d.sample(self.generator)
            elif head == 'PHYSICAL':
                d = physical_distribution(self.model, menu.features, menu.multiplicities)
                index = SharedMenu.sample_index(menu, d, self.generator)
                lp = float(d.log_prob(index, menu.inverse))
            else:
                raise ValueError('explicit head dispatch required')
            value = float(d.value)
            if abs(float(d.group_probs.sum())-1)>1e-12 or not all(map(math.isfinite, (lp, value))):
                raise FloatingPointError('invalid behavior mass/value')
        self.guard()
        return index, lp, value

    def loss(self, replay, indices=None):
        if replay.bindings.get('policy_family') != FAMILY:
            raise ValueError('old replay cannot be relabeled as new behavior')
        bind_rtg(replay)
        if replay.payload_bytes > self.max_buffer_bytes:
            raise ValueError('complete storage cap; no trimming')
        return _batch_loss(self.model, replay, list(range(len(replay))) if indices is None else list(indices),
                           self.config, guard=self.guard)

    def _admit_update(self, replay):
        if replay.bindings.get('policy_family') != FAMILY:
            raise ValueError('wrong behavior family')
        return super()._admit_update(replay)

    def snapshot(self):
        state = super().snapshot()
        state.update(format=FORMAT, policy_family=FAMILY, initial_model_digest=self.initial_model_digest,
                     technical_updates=self.technical_updates)
        return state

    def restore_snapshot(self, state):
        if (state.get('format') != FORMAT or state.get('policy_family') != FAMILY or
                state.get('initial_model_digest') != self.initial_model_digest or
                state.get('training_identity') != self.training_identity):
            raise ValueError('model/prior/routing family mismatch')
        if state.get('estimator') != 'COMPLETE_OCCASION_RTG':
            raise ValueError('wrong estimator')
        old = copy.deepcopy(state); old['format'] = 'KJ1_TD_JOINT_LEARNER_V1'
        super().restore_snapshot(old)
        self.technical_updates = state['technical_updates']


def select_free(learner, owner, *, deterministic=False):
    from r20_6g_tsn.research.kj1_bc_aligned_root_v5 import AlignedRoot31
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
    fast.install(owner);start=time.perf_counter();target,options=maintenance_options(owner)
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


class StochasticSession(TDSession):
    def __init__(self, runner, learner, *, end_tick, binding, technical=False):
        if binding.get('policy_family') != FAMILY or not isinstance(learner, StochasticJointLearner):
            raise ValueError('explicit stage-aware session binding required')
        super().__init__(runner, learner, end_tick=end_tick, binding=binding, technical=technical)

    def step(self):
        # Same transactional control/session logic as frozen TDSession.step;
        # only selector import points to this explicit stage-aware policy.
        from r20_6g_tsn.research.kj1_bc_physical_prior_v15 import select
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
