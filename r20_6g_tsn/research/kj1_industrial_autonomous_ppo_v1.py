"""Autonomous grant policy for the industrial freeze_500 executor.

Only public state reaches observation() and choose(). Credit and message
identity are joined by the evaluator after an entire physical episode.
"""
from dataclasses import dataclass
import hashlib
import math

import numpy as np
import torch
from torch import nn

from r20_6g_tsn.research import kj1_industrial_mixed_v1 as air
from r20_6g_tsn.research.kj1_industrial_cross_batch_v1 import CLOCKS, Episode
from r20_6g_tsn.research.kj1_industrial_flow_profile_v1 import make_traffic
from r20_6g_tsn.research.kj1_industrial_rules_v1 import Rule


CLOCK = next(c for c in CLOCKS if c.name == "freeze_500")
PROFILE = air.Profile.create("control", 7)
STOP = 24
RAW = 25
VQ = 10


def action_id(grant):
    return STOP if grant is None else 2 * (grant.ue - 12) + grant.slot % 2


def source(seed):
    periodic, events = make_traffic("control", seed)
    return tuple(periodic + events)


def opportunity_values(req, ends_us):
    """Fraction of feasible public birth times, not a fitted arrival posterior."""
    n = req.high_us - req.low_us + 1
    return tuple(max(0, min(n, req.high_us - max(req.low_us, end - 20000) + 1)) / n
                 for end in ends_us)


def observation(state, menu):
    cycle = state.tick // air.CYCLE
    cutoff_us = state.tick // air.US - CLOCK.freeze_us
    ends = [math.ceil(air.wire_finish((cycle + j // 2 + 1) * air.CYCLE +
                                       j % 2 * air.SLOT, False) / air.US) for j in range(4)]
    legal = np.zeros(STOP + 1, dtype=bool)
    legal[list(menu)] = True
    legal[STOP] = True
    raw = np.zeros((STOP + 1, RAW), dtype=np.float32)
    vq = np.zeros((STOP + 1, VQ), dtype=np.float32)

    def age(t):
        return (cutoff_us - t) / 40000 if t is not None else -1.

    remaining = [state.profile.lanes - n for n in state.used]
    queue = {u: opportunity_values(req, ends) for u, req in state.pending.items()}
    inflight = sum(u not in state.issued for u in state.committed)
    # Unsatisfied service tokens are indexed by their observable expiry windows.
    # Issuance transfers a token out of this queue, into the commitment ledger.
    early = sum(p[0] - p[1] for p in queue.values())
    before_next = sum(p[0] - p[2] for p in queue.values())
    tail = sum(p[2] - p[3] for p in queue.values())
    global_vq = (early / 3, before_next / 3, tail / 3,
                 max(0., before_next - sum(remaining)) / 3, inflight / 2)
    global_raw = (remaining[0], remaining[1], len(state.pending) / 6,
                  len(state.committed) / 4, len(state.periodic_inflight_at_start) / 6,
                  (cycle % 2), min(1., cutoff_us / 1000000))
    for ue in air.EVENT_UES:
        prior = state.committed.get(ue)
        request = state.pending.get(ue)
        known = request if request is not None else prior[1] if prior else None
        previous = state.last_birth_bound.get(ue)
        low = known.low_us if known else None
        high = known.high_us if known else None
        p = queue.get(ue, (0., 0., 0., 0.))
        for pos in range(2):
            i = 2 * (ue - 12) + pos
            raw[i] = (0, (ue - 12) / 11, pos, legal[i], request is not None,
                      prior is not None, ue in state.issued, age(known.first_us if known else None),
                      age(low), age(high), ue in state.last_rx, age(state.last_rx.get(ue)),
                      age(state.last_issue_us.get(ue)), age(state.silent_at.get(ue)),
                      age(previous[0] if previous else None), age(previous[1] if previous else None),
                      (prior[0].slot % 2 if prior else 0), state.ndi.get(ue, 1), *global_raw)
            vq[i] = (p[pos], p[pos] - p[2], p[0] - p[1], p[2], p[2] - p[3], *global_vq)
    raw[STOP, 0] = raw[STOP, 3] = 1
    raw[STOP, -len(global_raw):] = global_raw
    vq[STOP, -len(global_vq):] = global_vq
    return raw, vq, legal


class GrantNet(nn.Module):
    def __init__(self, raw_size=RAW, queue_size=VQ):
        super().__init__()
        self.raw = nn.Linear(raw_size, 40)
        self.queues = nn.Linear(queue_size, 40, bias=False)
        nn.init.zeros_(self.queues.weight)
        self.actor = nn.Sequential(nn.Linear(120, 40), nn.Tanh(), nn.Linear(40, 1))
        self.critic = nn.Sequential(nn.Linear(80, 40), nn.Tanh(), nn.Linear(40, 1))

    def forward(self, raw, queues, mask):
        h = torch.tanh(self.raw(raw) + self.queues(queues))
        stations = h[:, :-1, :]
        pooled = torch.cat((stations.mean(1), stations.amax(1)), dim=-1)
        rows = torch.cat((h, pooled[:, None, :].expand(-1, h.size(1), -1)), dim=-1)
        scores = self.actor(rows).squeeze(-1).masked_fill(~mask, -1e9)
        return scores, self.critic(pooled).squeeze(-1)


@dataclass
class Decision:
    batch: int
    micro: int
    raw: np.ndarray
    queues: np.ndarray
    mask: np.ndarray
    action: int
    logp: float
    value: float
    masked_pick: int | None


class Controller:
    def __init__(self, model=None, *, queues=False, stochastic=False, replica=0, seed=0,
                 inspect=False, override=None):
        self.model = model
        self.teacher = Rule("lookahead_history") if model is None else None
        self.queues, self.stochastic = queues, stochastic
        self.replica, self.seed = replica, seed
        self.inspect, self.override = inspect, override
        self.decisions = []
        self.batch, self.micro = -1, -1

    def choose(self, state):
        batch = state.tick // air.CYCLE
        self.micro = self.micro + 1 if batch == self.batch else 0
        self.batch = batch
        menu = {action_id(g): g for g in state.legal_actions()}
        raw, queues, mask = observation(state, menu)
        other = None
        logp = value = 0.
        if self.teacher is not None:
            chosen = action_id(self.teacher.choose(state))
        else:
            actual_queues = queues if self.queues else np.zeros_like(queues)
            if not self.stochastic:
                batch_q = np.stack((actual_queues, np.zeros_like(queues)))
                batch_x = np.stack((raw, raw))
                batch_m = np.stack((mask, mask))
            else:
                batch_x, batch_q, batch_m = raw[None], actual_queues[None], mask[None]
            with torch.inference_mode():
                scores, values = self.model(*(torch.from_numpy(x) for x in (batch_x, batch_q, batch_m)))
                if self.stochastic:
                    probs = torch.softmax(scores[0], dim=-1).numpy().astype(np.float64)
                    key = f"{self.replica}/{self.seed}/{batch}/{self.micro}".encode()
                    draw = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") / 2**64
                    options = np.flatnonzero(mask)
                    cdf = probs[options].cumsum()
                    chosen = int(options[min(np.searchsorted(cdf, draw * cdf[-1]), len(options) - 1)])
                    logp = float(torch.log_softmax(scores[0], dim=-1)[chosen])
                else:
                    chosen = int(scores[0].argmax())
                value = float(values[0])
                if self.inspect:
                    other = int(scores[1].argmax())
        if self.override is not None and (batch, self.micro) == self.override[:2]:
            chosen = self.override[2]
        if not mask[chosen]:
            raise ValueError("nonlegal action")
        self.decisions.append(Decision(batch, self.micro, raw, queues, mask, chosen, logp, value, other))
        return None if chosen == STOP else menu[chosen]


def rollout(messages, ctrl):
    ep = Episode(PROFILE, messages, ctrl, CLOCK)
    while not ep.complete:
        ep.step()
    journal = ep.result()
    if len(ep.grant_log) != sum(d.action != STOP for d in ctrl.decisions):
        raise ValueError("missing issued grant")
    return ep, journal


def packed(rows, use_queues):
    x = torch.from_numpy(np.stack([d.raw for d in rows]))
    q = torch.from_numpy(np.stack([d.queues for d in rows])) if use_queues else x.new_zeros((len(rows), *rows[0].queues.shape))
    m = torch.from_numpy(np.stack([d.mask for d in rows]))
    a = torch.tensor([d.action for d in rows], dtype=torch.long)
    return x, q, m, a


def clone_teacher(model, rows, rng):
    # Singleton STOP menus carry zero imitation gradient.
    rows = [row for row in rows if row.mask.sum() > 1]
    x, q, m, a = packed(rows, False)
    optimizer = torch.optim.Adam(model.parameters(), lr=.002)
    for _ in range(20):
        for ix in torch.randperm(len(rows), generator=rng).split(256):
            scores, _ = model(x[ix], q[ix], m[ix])
            loss = nn.functional.cross_entropy(scores, a[ix])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        correct = 0
        for ix in torch.arange(len(rows)).split(256):
            scores, _ = model(x[ix], q[ix], m[ix])
            correct += int((scores.argmax(1) == a[ix]).sum())
    return {"correct": correct, "controllable": len(rows)}


def credit(rows, journal):
    """Private complete-endpoint labels. No discount between same-DCI choices."""
    last = {row.batch: i for i, row in enumerate(rows)}
    rewards = np.zeros(len(rows))
    expected = 0
    for msg, (end, ok) in journal.items():
        if msg.periodic:
            continue
        at = end if ok else msg.due * air.US
        batch = min(rows[-1].batch, max(0, (at - air.CONTROL - 1) // air.CYCLE))
        reward = 1 if ok else -1
        rewards[last[batch]] += reward
        expected += reward
    if rewards.sum() != expected:
        raise ValueError("endpoint reward mismatch")
    vals = np.array([row.value for row in rows])
    advantages = np.zeros(len(rows))
    next_v = next_a = 0.
    for i in reversed(range(len(rows))):
        boundary = i + 1 == len(rows) or rows[i].batch != rows[i + 1].batch
        gamma, lam = (.99, .95) if boundary else (1., 1.)
        delta = rewards[i] + gamma * next_v - vals[i]
        advantages[i] = next_a = delta + gamma * lam * next_a
        next_v = vals[i]
    return advantages, advantages + vals


def update(model, optimizer, episodes, use_queues, rng, *, minibatches=None):
    rows = [d for records, _ in episodes for d in records]
    pair = [credit(records, journal) for records, journal in episodes]
    adv, returns = (torch.from_numpy(np.concatenate(part).astype(np.float32)) for part in zip(*pair))
    x, q, m, a = packed(rows, use_queues)
    old = torch.tensor([d.logp for d in rows], dtype=torch.float32)
    control = m.sum(1) > 1
    adv = (adv - adv[control].mean()) / (adv[control].std(unbiased=False) + 1e-8)
    with torch.no_grad():
        first, _ = model(x, q, m)
        mismatch = float((first.log_softmax(1).gather(1, a[:, None]).squeeze(1) - old).abs().max())
        if mismatch > 3e-5:
            raise ValueError(f"rollout/replay log-probability mismatch {mismatch}")
    for _ in range(4):
        order = torch.randperm(len(rows), generator=rng)
        groups = order.split(256) if minibatches is None else order.tensor_split(minibatches)
        for ix in groups:
            logits, values = model(x[ix], q[ix], m[ix])
            logs = logits.log_softmax(1)
            ratio = (logs.gather(1, a[ix, None]).squeeze(1) - old[ix]).exp()
            act = control[ix]
            loss = .5 * (values - returns[ix]).square().mean()
            if act.any():
                clipped = torch.minimum(ratio * adv[ix], ratio.clamp(.8, 1.2) * adv[ix])
                entropy = -(logs.exp() * logs).sum(1)
                loss = loss - clipped[act].mean() - .005 * entropy[act].mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), .5)
            optimizer.step()
    return {"steps": len(rows), "controllable": int(control.sum()), "logp_replay_max_error": mismatch}
