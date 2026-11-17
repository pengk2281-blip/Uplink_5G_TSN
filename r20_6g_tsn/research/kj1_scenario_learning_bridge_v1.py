"""Learning-only bridge over the frozen explicit scenario and public state.

No import-time sampling, model construction, checkpoint access or training.
The old timing adapter is never called. Only the existing numerical PPO and
24-column counted-menu codec are reused, with an explicitly NEW feature schema.
"""
from array import array
from collections import Counter
import copy
from dataclasses import asdict
import hashlib
import math
import pickle
import struct
import time

import torch

from r20_6g_tsn.research import kj1_scenario_common_e1_v1 as M
from r20_6g_tsn.research.kj1_persistent_service_vq_v1 import action_debt_features
from r20_6g_tsn.research.standard_nr_kj1_shared_distribution_v1 import SharedMenu, pack, unpack, CountedDistribution
from r20_6g_tsn.research.standard_nr_kj1_shared_ppo_v1 import SharedCandidatePPO

IDENTITY = 'KJ1_SCENARIO_LEARNING_BRIDGE_V1'
R = M.R
FEATURE_NAMES = (
    'end_occasion', 'small_TB', 'full_TB', 'tx_start_delay_over_2ms',
    'decode_delay_over_2ms', 'first_public_SR_age_over_2ms', 'SR_repetitions_over_limit',
    'birth_lower_age_over_2ms', 'birth_upper_age_over_2ms', 'birth_support_width_over_2ms',
    'public_availability_mass_at_assembly', 'common_timely_completion_score',
    'forecast_completion_delay_over_2ms', 'remaining_CCE_fraction',
    'notified_nonpending_UE_fraction', 'gateway_phase_fraction', 'periodic_UE',
    'public_unique_protocol_fraction', 'public_confirmation_age_over_2ms',
    'payload_progress_upper_fraction', 'complete_payload_fit_upper',
    'persistent_bearer_debt_over23', 'debt_progress_timely', 'debt_complete_fit_timely')
assert len(FEATURE_NAMES) == 24
VQ_COLUMNS = (21, 22, 23)
DEFAULT_RECIPE = dict(hidden_dims=[32,16], learning_rate=.0003, adam_eps=1e-8,
    gamma=1., gae_lambda=1., clip_epsilon=.2, entropy_coef=0., value_coef=.5,
    max_grad_norm=.5, minibatch_size=32, update_epochs=4)


def noop():
    pass


def source_namespace(role, index):
    if (role, index) not in (('TRAIN',0), ('TRAIN',1), ('EVAL',0)):
        raise ValueError('outside prospectively registered data roles')
    return f'KJ1_SCENARIO_VQ_PPO_DIAGNOSTIC_V1/{role}/{index}'


def physical_options(public):
    """Complete declared notified-demand action set, no score or top-K pruning.

    The inherited urgent-SR rule is a common maintenance constraint, not a
    learned rescue branch. A None action ends this control occasion.
    """
    candidates = public.candidates()
    urgent = any(len(public.ues[u].request_times) >=
                 public.profile['mac_and_bearer']['sr_trans_max']-1 for u in candidates)
    if urgent:
        return (M.CausalPolicy('DEADLINE').choose(public),), 'common_urgent_SR_maintenance'
    rows = public.rows()
    options = []
    for ue in candidates:
        for row in rows:
            grant = public.grant(ue, row)
            if public.legal(grant):
                options.append(grant)
    options.append(None)
    return tuple(options), 'complete_notified_new_grants_plus_end'


def public_features(public, options, *, use_vq, reuse_equivalent_features=True):
    """Numerical actor inputs; only current public state, no source/labels.

    Payload progress/fit are upper bounds, not predictions of actual TB bytes.
    The original deadline is used privately for rewards, never read here.
    """
    if type(use_vq) is not bool:
        raise ValueError('explicit arm required')
    epoch = public.tick//R.MS
    occasion = {R.span(epoch,0,s)[0]:n for n,s in (('first',0),('middle',8),('late',12))}[public.tick]
    remaining = (8-public.ledger.controls[epoch,occasion])/8
    demand = len(public.candidates())/10000
    phase = public.endpoint.gateway_phase_ticks/M.S.CYCLE
    period = 2*R.MS
    features, cache = [], {}
    for grant in options:
        if grant is None:
            row = (1.,)+(0.,)*12+(remaining,demand,phase,0.)+(0.,)*7
        else:
            u = public.ues[grant.ue]
            entry = public.debt.entries.get(grant.ue)
            debt_key = ((entry.confirmed_tick,entry.octet_mask.bit_count(),entry.debt)
                        if entry is not None and entry.active else None)
            key = (grant.width,grant.interval,u.lo,u.hi,u.first_sr,len(u.request_times),
                u.completed,grant.ue<4,
                grant.slot==0 and any(owner==grant.ue for owner,_,_ in R.periodic_owner(grant.epoch)),
                debt_key)
            if reuse_equivalent_features and key in cache:
                features.append(cache[key])
                continue
            assembly = public.law.assembly(grant.interval[0]).tick
            available_hi = min(u.hi,(assembly-dict(public.law.delays)['E2'])//R.MS)
            denominator = M.PREFIX[u.hi+1]-M.PREFIX[u.lo]
            ready = ((M.PREFIX[available_hi+1]-M.PREFIX[u.lo])/denominator
                     if available_hi >= u.lo and denominator else 0.)
            score = public.score(grant)
            finish = public.forecast_finish(grant.interval[1])
            # A forecast drop means the bound 20-cycle forecast had no finish;
            # a zero score and its finite horizon encode this, never a hidden end.
            delay = ((finish-public.tick)/period if finish is not None else
                     (grant.interval[1]+R.DECODE+R.FORWARD+20*M.S.CYCLE-public.tick)/period)
            first_age = (public.tick-u.first_sr)/period if u.first_sr >= 0 else 0.
            base = (0.,float(grant.width==2),float(grant.width==12),
                (grant.interval[0]-public.tick)/period,
                (grant.interval[1]+R.DECODE-public.tick)/period,first_age,
                len(u.request_times)/public.profile['mac_and_bearer']['sr_trans_max'],
                (public.tick-u.lo*R.MS)/period,(public.tick-u.hi*R.MS)/period,
                (u.hi-u.lo)*R.MS/period,ready,score,delay,remaining,demand,phase,
                float(grant.ue<4))
            extra = action_debt_features(entry,
                protocol_bytes=public.debt.B, deadline_ticks=public.debt.D,
                tick=public.tick, tbs=5 if grant.width==2 else 32,
                readiness_probability=ready,timely_probability=score,
                mode='new',pending_same_ue=False,use_vq=use_vq)
            row = base+extra
            cache[key] = row
        if len(row) != len(FEATURE_NAMES) or not all(math.isfinite(v) for v in row):
            raise ValueError('finite frozen schema required')
        features.append(row)
    return tuple(features)


class NumericMenu:
    """Detached binary32 inputs; duplicate features keep all physical actions.

    No simulator, public-state pointer, private source, reward or UE identity is
    present in the numerical object passed to the learner. Action mapping stays
    with the caller. Consumption checks the public tick/serial separately.
    """
    deterministic_index = SharedMenu.deterministic_index
    sample_index = SharedMenu.sample_index

    def __init__(self, rows):
        self.feature_bytes, self.members = [], []
        self.counts, self.inverse = array('Q'), array('I')
        ids = {}
        for values in rows:
            bits = struct.pack('<24f', *values)
            if bits not in ids:
                ids[bits] = len(ids)
                self.feature_bytes.append(bits)
                self.members.append(array('I'))
                self.counts.append(0)
            gid = ids[bits]
            self.members[gid].append(len(self.inverse))
            self.inverse.append(gid)
            self.counts[gid] += 1
        self.size = len(self.inverse)
        if not self.size:
            raise ValueError('empty numeric menu')
        self.features = torch.frombuffer(bytearray(b''.join(self.feature_bytes)),dtype=torch.float32).reshape(-1,24)
        self.multiplicities = torch.tensor(self.counts,dtype=torch.int64)

    def _live(self):
        # This detached value cannot go stale by aliasing; executor verifies stamp.
        return None


def build_menu(public, *, use_vq):
    options, scope = physical_options(public)
    menu = NumericMenu(public_features(public,options,use_vq=use_vq))
    return options, menu, (public.tick,public.serial), scope


class ScenarioPPO(SharedCandidatePPO):
    def __init__(self, *, use_vq, seed, max_buffer_bytes, config=None,
                 allow_updates=False, guard=None):
        if type(use_vq) is not bool:
            raise ValueError('explicit arm required')
        self.use_vq = use_vq
        self.schema_identity = IDENTITY
        super().__init__(copy.deepcopy(DEFAULT_RECIPE if config is None else config),
            seed=seed,feature_names=FEATURE_NAMES,max_buffer_bytes=max_buffer_bytes,
            allow_updates=allow_updates,guard=guard or noop)

    def select_menu(self, menu, *, deterministic=False, record=False):
        if self.feature_names != FEATURE_NAMES or self.schema_identity != IDENTITY:
            raise ValueError('legacy learning schema cannot migrate implicitly')
        return super().select_menu(menu,deterministic=deterministic,record=record)


class ModelPolicy:
    def __init__(self, learner, *, collect, deterministic):
        if learner.frozen and (collect or not deterministic):
            raise ValueError('frozen evaluation must not collect or sample')
        self.learner, self.collect, self.deterministic = learner, collect, deterministic
        self.metrics = Counter()

    def choose(self, public):
        start = time.perf_counter()
        options, menu, stamp, scope = build_menu(public,use_vq=self.learner.use_vq)
        self.metrics['menu_and_features_seconds'] += time.perf_counter()-start
        self.metrics['menus'] += 1
        self.metrics['physical_rows'] += menu.size
        self.metrics['unique_rows'] += len(menu.features)
        self.metrics['menus_with_nonzero_VQ'] += int(bool(menu.features[:,21:].abs().sum()))
        if menu.size == 1:
            index = 0
            self.metrics['forced_actions'] += 1
        else:
            start = time.perf_counter()
            index, _, _ = self.learner.select_menu(menu,
                deterministic=self.deterministic,record=self.collect)
            self.metrics['actor_and_record_seconds'] += time.perf_counter()-start
            self.metrics['learned_decisions'] += 1
            self.metrics['learned_menus_with_nonzero_VQ'] += int(bool(menu.features[:,21:].abs().sum()))
        if stamp != (public.tick,public.serial):
            raise ValueError('state changed during policy selection')
        return options[index]


class LearningEpisode(M.CommonEpisode):
    """Same world/ports as E1, with correctly ordered incremental rewards.

    Settle completions at the new time BEFORE choosing new actions. Rewards are
    assigned only to the last PRECEDING learned action. Completions before any
    learned action are a separately counted uncontrolled prefix, not a reward
    leaked backward from a future planned finish or paid to a future decision.
    """
    def __init__(self, sources, *, phase, learner=None, collect=False,
                 deterministic=True, role='TECHNICAL', horizon=1005*R.MS,
                 scope='complete_finite_burst'):
        if role not in ('TECHNICAL','TRAIN','EVAL'):
            raise ValueError('explicit data role required')
        if role == 'EVAL' and (collect or not deterministic or learner is not None and not learner.frozen):
            raise ValueError('evaluation requires frozen deterministic actor and no replay')
        if learner is not None and learner.buffer:
            raise ValueError('new episode cannot inherit unsettled replay')
        if scope == 'technical_subset' and role != 'TECHNICAL':
            raise ValueError('subset cannot become scientific learning/evaluation')
        super().__init__(sources,phase=phase,policy='DEADLINE',horizon=horizon,scope=scope)
        self.learner,self.collect,self.role = learner,collect,role
        self.denominator = sum(self.runtime._source_receipt['counts'].values()) if self.runtime._source_receipt else len(sources)
        if not self.denominator:
            self.denominator = 1  # Empty technical fixture only; business contract forbids it.
        self.paid_count, self.uncontrolled_prefix_count = 0,0
        self.decision_reward_count = 0
        if learner is not None:
            self.policy = ModelPolicy(learner,collect=collect,deterministic=deterministic)
            self.name = 'VQ_PPO' if learner.use_vq else 'NO_VQ_PPO'

    def settle(self):
        super().settle()
        count = sum(ok for _,ok in self.journal.values())
        delta = count-self.paid_count
        if delta < 0:
            raise ValueError('endpoint reward reversal')
        if self.learner is not None and self.collect:
            if self.learner.buffer:
                self.learner.buffer[-1]['reward'] += delta/self.denominator
                self.decision_reward_count += delta
            else:
                self.uncontrolled_prefix_count += delta
        self.paid_count = count

    def step(self):
        if self.complete:
            raise ValueError('episode already complete')
        self.retire_intervals()
        terminal = self.index >= len(self.points)
        tick = self.horizon if terminal else self.points[self.index]
        self.timed('environment_seconds',self.runtime.advance,tick)
        records = self.timed('transport_seconds',self.port.drain)
        self.timed('observation_seconds',self.public.observe,tick,records)
        self.timed('settlement_seconds',self.settle)
        if terminal:
            self.complete = True
            if self.learner is not None and self.collect:
                if self.learner.buffer:
                    self.learner.buffer[-1]['terminated'] = True
                if self.paid_count != self.uncontrolled_prefix_count+self.decision_reward_count:
                    raise ValueError('reward count does not conserve complete endpoint')
                if abs(sum(r['reward'] for r in self.learner.buffer)-self.decision_reward_count/self.denominator)>1e-10:
                    raise ValueError('reward amount mismatch')
            return
        for _ in range(8):
            grant = self.timed('selection_and_menu_seconds',self.policy.choose,self.public)
            if grant is None:
                break
            if grant.control[0] != tick:
                raise ValueError('not current DCI')
            self.timed('actual_submission_seconds',self.port.submit,grant)
            self.timed('public_commit_seconds',self.public.commit,grant)
            self.grant_log.append((tick,grant.ue,grant.width,grant.interval,grant.pid,grant.ndi))
        self.index += 1

    def result(self):
        result = super().result()
        result.update(identity=IDENTITY,role=self.role,
            training_updates=self.learner.updates if self.learner else 0,
            decision_reward_count=self.decision_reward_count,
            uncontrolled_prefix_count=self.uncontrolled_prefix_count,
            policy_work=dict(self.policy.metrics) if isinstance(self.policy,ModelPolicy) else {},
            feature_schema=FEATURE_NAMES)
        return result

    def checkpoint_bytes(self):
        return pickle.dumps(dict(format=IDENTITY,feature_schema=FEATURE_NAMES,
            endpoint=asdict(self.runtime.endpoints),timing=asdict(self.runtime.law),
            episode=self),protocol=5)

    @classmethod
    def restore_bytes(cls, data):
        bundle = pickle.loads(data)
        if bundle['format'] != IDENTITY or bundle['feature_schema'] != FEATURE_NAMES:
            raise ValueError('legacy checkpoint needs explicit migration, not restore')
        e = bundle['episode']
        if not isinstance(e,cls) or bundle['endpoint'] != asdict(e.runtime.endpoints) or bundle['timing'] != asdict(e.runtime.law):
            raise ValueError('checkpoint binding mismatch')
        return e


def learner_digest(learner):
    """Stable model, optimizer, RNG and full replay identity, excluding wall time."""
    def plain(x):
        if isinstance(x,torch.Tensor):
            return (str(x.dtype),list(x.shape),x.detach().cpu().contiguous().numpy().tobytes().hex())
        if isinstance(x,bytes):
            return hashlib.sha256(x).hexdigest()
        if isinstance(x,dict):
            return {str(k):plain(v) for k,v in x.items()}
        if isinstance(x,(tuple,list)):
            return [plain(v) for v in x]
        return x
    return M.S.fingerprint(plain(dict(model=learner.model.state_dict(),
        optimizer=learner.optimizer.state_dict(),rng=learner.generator.get_state(),
        buffer=learner.buffer,buffer_bytes=learner.buffer_bytes,updates=learner.updates,
        completed=learner.completed_episode_updates,frozen=learner.frozen,
        arm=learner.use_vq,schema=learner.feature_names,config=learner.config)))
