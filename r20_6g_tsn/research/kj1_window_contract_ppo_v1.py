"""Full contract-feasible K-J1 grants for a shared industrial cell. Public inputs only."""
from collections import Counter
import hashlib

import numpy as np
import torch

from r20_6g_tsn.research import kj1_industrial_autonomous_ppo_v1 as ppo
from r20_6g_tsn.research import kj1_industrial_event_harq_ppo_v1 as previous
from r20_6g_tsn.research import kj1_periodic_dynamic_v1 as dyn
from tools.check_kj1_window_budget import WindowPolicy

air = dyn.air
FLEX = (2, 5, 8, 11)
WINDOW = 10
STOP = 56
RAW = 52
VQ = 16


def action_id(grant):
    if grant is None:
        return STOP
    if grant.ue < 12:
        return 2 * FLEX.index(grant.ue) + grant.slot % 2
    return 8 + previous.code(grant)


def remaining_obligation(history):
    """Each missed update creates nine owed timely updates, paid as results arrive."""
    owed = 0
    for outcome in reversed(history):  # input is newest first; zero means unobserved
        if outcome < 0:
            owed = WINDOW - 1
        elif outcome > 0:
            owed = max(0, owed - 1)
    return owed


def room_for_remaining(space, controls, count, width):
    return controls >= count and sum(x // width for x in space) >= count


class BatchHistory:
    def __init__(self, state):
        self.batch = batch = state.tick // air.CYCLE
        self.due = dyn.flex_ues(batch)
        self.recent, self.debt, self.unresolved = {}, {}, {}
        for ue in FLEX:
            next_batch = batch + int(ue // 6 != batch % 2)
            n = min(air.SOURCE_END // 10000, next_batch // 2)
            unresolved = n > 0 and (ue, n-1) not in state.state_history
            if unresolved and ue in self.due:
                raise ValueError('same-flow predecessor unresolved at its next generation')
            self.unresolved[ue] = unresolved
            settled = n - int(unresolved)
            history = []
            for age in range(1, WINDOW):
                obs = state.state_history.get((ue, settled-age))
                if 0 <= settled-age and obs is None:
                    raise ValueError('missing settled periodic service history')
                history.append(0 if obs is None else 1 if obs else -1)
            self.recent[ue] = history
            self.debt[ue] = remaining_obligation(history)
        self.required = {u for u in self.due if self.debt[u]}

    def menu(self, state):
        physical = state.legal_actions()
        left = self.required - state.issued
        controls = 4 - len(state.issued)
        space = [51-x for x in state.prbs_used]
        feasible = {}
        width = state.profile.state_width
        for grant in physical:
            pos = grant.slot % 2
            space[pos] -= grant.width
            if room_for_remaining(space, controls-1, len(left)-int(grant.ue in left), width):
                feasible[action_id(grant)] = grant
            space[pos] += grant.width
        if not left:
            feasible[STOP] = None
        if not feasible:
            raise ValueError('no continuation satisfying the public contract')
        return feasible, len(physical)+1


def encode(state, history, menu):
    batch = history.batch
    cutoff = state.tick // air.US - state.clock.freeze_us
    raw = np.zeros((STOP+1, RAW), np.float32)
    q = np.zeros((STOP+1, VQ), np.float32)
    mask = np.zeros(STOP+1, bool)
    mask[list(menu)] = True
    raw[:, 8] = mask
    raw[STOP, 0] = 1
    raw[:, 42:] = ((51-state.prbs_used[0])/33, (51-state.prbs_used[1])/33,
                   (4-len(state.issued))/4, state.clock.notify_us/500, batch % 2,
                   cutoff/1e6, len(state.periodic_inflight_at_start)/6,
                   len(state.pending)/12, len(state.committed)/12, len(state.retry_requests)/12)
    ends = previous.window_ends(batch)
    zeros = np.zeros(4)
    waiting, inflight, released = np.zeros(4), np.zeros(4), np.zeros(4)

    def age(stamp):
        return -3.0 if stamp is None else (cutoff-stamp)/20000

    def bounds(req):
        return (-3.,)*3 if req is None else (age(req.first_us), age(req.low_us), age(req.high_us))

    for k, ue in enumerate(FLEX):
        rows = slice(2*k, 2*k+2)
        current = ue in history.due
        raw[rows, 1] = 1
        raw[rows, 4] = (0, 1)
        raw[rows, 5:8] = (ue/23, ue % 6 // 3, current)
        raw[rows, 9] = ue in state.issued
        raw[rows, 30:39] = history.recent[ue]
        raw[rows, 40] = ue in state.periodic_inflight_at_start
        raw[rows, 41] = history.unresolved[ue]
        q[rows, :3] = (history.debt[ue]/9, ue in history.required - state.issued,
                       ue in state.periodic_inflight_at_start)
    for k, ue in enumerate(air.EVENT_UES):
        start = 8 + 4*k
        rows = slice(start, start+4)
        fresh = state.pending.get(ue)
        retry = state.retry_requests.get(ue)
        commit = state.committed.get(ue)
        grant, original = commit if commit else (None, None)
        a = np.array(ppo.opportunity_values(fresh, ends)) if fresh else zeros
        b = np.array(ppo.opportunity_values(retry, ends)) if retry else zeros
        if original:
            inflight += ppo.opportunity_values(original, ends)
        if not commit:
            waiting += np.maximum(a, b)  # One UE/PID can use at most one grant this batch.
            released += np.maximum(0., b-a)
        raw[rows, 2] = 1
        raw[rows, 3] = (0, 0, 1, 1)
        raw[rows, 4] = (0, 1, 0, 1)
        raw[rows, 5] = ue/23
        raw[rows, 9:15] = (ue in state.issued, bool(fresh), bool(retry), bool(commit),
                            grant.retry if grant else 0, grant.slot % 2 if grant else 0)
        raw[rows, 15:24] = (*bounds(fresh), *bounds(retry), *bounds(original))
        raw[rows, 24:26] = (age(state.last_rx.get(ue)), age(state.last_issue_us.get(ue)))
        raw[rows, 39] = age(grant.interval[1]//air.US if grant else None)
        for t, values in enumerate((a, b)):
            pair = slice(start+2*t, start+2*t+2)
            raw[pair, 26:30] = values
            q[pair, 2:4] = (bool(commit), bool(retry) and not commit)
            q[pair, 4] = values[:2]
            q[pair, 5] = values[:2]-values[2]
            q[pair, 6] = values[2]
    q[:, 7:] = (sum(history.debt[u] for u in history.due)/18,
                sum(history.debt[u] for u in FLEX if u not in history.due)/18,
                len(history.required-state.issued)/2,
                waiting[0]/4, (waiting[0]-waiting[2])/4, waiting[2]/4,
                inflight[0]/4, inflight[2]/4, released[0]/4)
    return raw, q, mask


class Controller:
    def __init__(self, model=None, *, vq=False, draw=None, collect=False, probe=False):
        self.model, self.vq, self.draw = model, vq, draw
        self.collect, self.probe = collect, probe
        self.rule = WindowPolicy(WINDOW, False) if model is None else None
        self.context = None
        self.decisions, self.picks = [], []
        self.stats = Counter()

    def choose(self, state):
        batch = state.tick // air.CYCLE
        if self.context is None or self.context.batch != batch:
            self.context = BatchHistory(state)
            self.micro = 0
        else:
            self.micro += 1
        menu, physical_size = self.context.menu(state)
        has_choice = len(menu) > 1
        self.stats['decisions'] += 1
        self.stats['controllable'] += int(has_choice)
        self.stats['contract_only_one'] += int(not has_choice and physical_size > 1)
        self.stats['inflight_choices'] += int(has_choice and any(g.slot//2 < batch for g,_ in state.committed.values()))
        real_inputs = self.collect or (self.model is not None and has_choice)
        if real_inputs:
            raw, q, mask = encode(state, self.context, menu)
        logp = value = 0.
        masked_pick = None
        if self.rule is not None:
            chosen = action_id(self.rule.choose(state))
        elif not real_inputs:
            chosen = next(iter(menu))
        else:
            queues = q if self.vq else np.zeros_like(q)
            with torch.inference_mode():
                inputs = (torch.from_numpy(x[None]) for x in (raw, queues, mask))
                logits, values = self.model(*inputs)
                value = float(values[0])
                if self.draw is None:
                    chosen = int(logits[0].argmax())
                else:
                    key = f'{self.draw}/{batch}/{self.micro}'.encode('ascii')
                    draw = int.from_bytes(hashlib.sha256(key).digest()[:8], 'big')/2**64
                    options = np.flatnonzero(mask)
                    cdf = logits[0].softmax(0).numpy()[options].astype(np.float64).cumsum()
                    chosen = int(options[min(cdf.searchsorted(draw*cdf[-1]), len(options)-1)])
                    logp = float(logits[0].log_softmax(0)[chosen])
                if self.probe and has_choice:
                    off, _ = self.model(torch.from_numpy(raw[None]), torch.zeros_like(torch.from_numpy(q[None])),
                                        torch.from_numpy(mask[None]))
                    masked_pick = int(off[0].argmax())
                    self.stats['same_state_vq_change'] += int(masked_pick != chosen)
        if chosen not in menu:
            raise ValueError('chosen grant cannot complete the original per-flow contract')
        if self.collect:
            self.decisions.append(ppo.Decision(batch,self.micro,raw,q,mask,chosen,logp,value,masked_pick))
        else:
            self.picks.append((batch,self.micro,chosen,physical_size,len(menu),masked_pick))
        return menu[chosen]
