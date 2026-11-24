"""ACK-causal downstream bounds, separate from per-flow constraint debt.

No actual CQF, future trace, environment or policy continuation is accepted.
Optional jobs denote hypothetical success branches, never predicted TB labels.
"""
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction
from .reachability_debt import future_windows
from .retry_reserve import reserve_profile


@dataclass(frozen=True)
class ShadowJob:
    packet_id: str
    flow_id: str
    entry_tick: int
    deadline_tick: int
    wire_bits: int
    confirmed: bool = True


def project_jobs(jobs, config):
    """Deterministic local CQF projection, not a copy of the event simulator."""
    batches, lost, dropped, late = defaultdict(list), set(), set(), set()
    identities = set()
    for job in sorted(jobs, key=lambda j: (j.entry_tick, j.packet_id)):
        if job.packet_id in identities:
            raise ValueError('one shadow arrival per packet required')
        identities.add(job.packet_id)
        if any(type(v) is not int for v in (job.entry_tick, job.deadline_tick, job.wire_bits)) or job.entry_tick < 0:
            raise ValueError('integer shadow times/bits required')
        boundary = config.cqf_phase_ticks+((job.entry_tick-config.cqf_phase_ticks)//config.cqf_cycle_ticks+1)*config.cqf_cycle_ticks
        batches[boundary].append(job)
    excess = 0
    for boundary, group in batches.items():
        accepted = 0
        for job in group:
            rejected = job.wire_bits <= 0 or job.wire_bits > config.cqf_cycle_bits or accepted >= config.cqf_buffer_packets
            if rejected:
                dropped.add(job.packet_id)
            else:
                accepted += 1
                if boundary+config.cqf_cycle_ticks > job.deadline_tick:
                    late.add(job.packet_id)
        excess += max(0, len(group)-config.cqf_gate_packets)
    lost = dropped | late
    return {'loss_count': len(lost), 'lost_ids': sorted(lost), 'drop_count': len(dropped),
            'drop_ids': sorted(dropped), 'late_count': len(late), 'late_ids': sorted(late),
            'gate_excess_packets': excess,
            'gate_excess_bits': sum(max(0, sum(j.wire_bits for j in v)-config.cqf_cycle_bits) for v in batches.values()),
            'peak_batch_demand': max(map(len, batches.values()), default=0),
            'batches': {str(b): [j.packet_id for j in v] for b, v in sorted(batches.items())}}


def potential(config, tick, ready, deadline, bits, remaining):
    slots = [(a, e) for a, e, cap in future_windows(config, max(tick, ready), deadline)
             if remaining > 0 and bits <= cap and config.optimistic_delivery(e) <= deadline]
    pairs = [(a, b) for a, e in slots for b, _ in slots
             if remaining >= 2 and b >= e+config.decode_ticks+config.feedback_ticks+config.preparation_ticks]
    return (2 if pairs else int(bool(slots))), slots, pairs


class ShadowGateway:
    def __init__(self, config):
        self.config = config
        self.reset()

    def reset(self):
        self.clock = 0
        self.known = {}
        self.feedback = {}

    def advance(self, snapshot):
        if type(snapshot.tick) is not int or snapshot.tick < self.clock:
            raise ValueError('causal integer shadow clock required')
        for packet in snapshot.packets:
            if (type(packet.generation_tick) is not int or type(packet.deadline_tick) is not int
                    or packet.generation_tick < 0 or packet.generation_tick > snapshot.tick
                    or packet.deadline_tick <= packet.generation_tick or type(packet.payload_bytes) is not int
                    or packet.payload_bytes <= 0):
                raise ValueError('future local generation forbidden')
            if packet.packet_id in self.known and self.known[packet.packet_id] != packet:
                raise ValueError('packet identity changed')
            self.known[packet.packet_id] = packet
        for feedback in snapshot.feedback:
            if (type(feedback.tick) is not int or feedback.tick > snapshot.tick or feedback.packet_id not in self.known
                    or type(feedback.attempt) is not int or not 1 <= feedback.attempt <= self.config.max_attempts
                    or type(feedback.success) is not bool or feedback.tick < self.known[feedback.packet_id].generation_tick):
                raise ValueError('future/unidentified feedback forbidden')
            key = feedback.packet_id, feedback.attempt
            if key in self.feedback and self.feedback[key] != feedback:
                raise ValueError('feedback identity changed')
            self.feedback[key] = feedback
        self.clock = snapshot.tick

    def confirmed_jobs(self):
        c, jobs, seen = self.config, [], set()
        for f in sorted(self.feedback.values(), key=lambda x: (x.tick, x.packet_id, x.attempt)):
            if f.success and f.packet_id not in seen:
                p = self.known[f.packet_id]
                entry = f.tick-c.feedback_ticks+c.forwarding_ticks
                jobs.append(ShadowJob(p.packet_id, p.flow_id, entry, p.deadline_tick,
                                      (p.payload_bytes+c.wire_overhead_bytes)*8))
                seen.add(f.packet_id)
        return jobs

    def pending_jobs(self, context):
        c = self.config
        counts, latest = defaultdict(int), {}
        windows = {w.opportunity_id: w for w in c.windows}
        for pid, tick, op_id in context.service_history:
            if tick > context.tick or pid not in self.known:
                raise ValueError('future/unidentified local service forbidden')
            counts[pid] += 1
            cycle, window = op_id.split(':')
            w = windows[window]
            if int(cycle)*c.calendar_period_ticks+w.start_tick != tick:
                raise ValueError('service history does not match public calendar')
            latest[pid] = int(cycle)*c.calendar_period_ticks+w.end_tick
        result = []
        confirmed_ids = {j.packet_id for j in self.confirmed_jobs()}
        for pid, end in latest.items():
            if pid not in confirmed_ids and (pid, counts[pid]) not in self.feedback:
                p = self.known[pid]
                result.append(ShadowJob(pid, p.flow_id, end+c.decode_ticks+c.forwarding_ticks,
                    p.deadline_tick, (p.payload_bytes+c.wire_overhead_bytes)*8, False))
        return result, counts

    def state(self):
        return project_jobs(self.confirmed_jobs(), self.config)

    def actions(self, context, debts, history, probabilities):
        if context.tick != self.clock or len(probabilities) < len(context.candidates)+1:
            raise ValueError('shadow snapshot/context/probabilities do not match')
        c, committed = self.config, self.confirmed_jobs()
        pending, counts = self.pending_jobs(context)
        before = project_jobs(committed, c)
        possible_before = project_jobs(committed+pending, c)
        profiles = {p.packet_id: reserve_profile(p, context, c) for p in context.candidates}
        active, unknown = {}, []
        committed_ids = {j.packet_id for j in committed}
        for pid, p in self.known.items():
            if pid in committed_ids:
                continue
            n = counts[pid]
            feedback = self.feedback.get((pid, n)) if n else None
            if n and feedback is None:
                unknown.append(pid)
                continue
            if feedback is not None and (feedback.success or n >= c.max_attempts):
                continue  # already terminal channel outcome is not action-induced.
            ready = p.generation_tick+c.preparation_ticks if n == 0 else feedback.tick+c.preparation_ticks
            bits = (p.payload_bytes+c.radio_overhead_bytes)*8
            h, _, _ = potential(c, context.tick, ready, p.deadline_tick, bits, c.max_attempts-n)
            skipped, _, _ = potential(c, context.tick+1, ready, p.deadline_tick, bits, c.max_attempts-n)
            active[pid] = (h, skipped)
        rows = []
        for action in range(len(context.candidates)+1):
            p = context.candidates[action-1] if action else None
            optional = list(pending)
            if p:
                spec = self.known[p.packet_id]
                optional.append(ShadowJob(p.packet_id, p.flow_id,
                    context.end_tick+c.decode_ticks+c.forwarding_ticks, p.deadline_tick,
                    (spec.payload_bytes+c.wire_overhead_bytes)*8, False))
            # No future action is scheduled. All optional jobs succeeding is a
            # conservative occupancy branch, not an estimate of their outcomes.
            upper = project_jobs(committed+optional, c)
            lost = [pid for pid, (h, later) in active.items()
                    if h > 0 and later == 0 and (p is None or pid != p.packet_id)]
            reserve = [pid for pid, (h, later) in active.items()
                       if h == 2 and later < 2 and (p is None or pid != p.packet_id)]
            profile = profiles[p.packet_id] if p else None
            fail_loss = int(bool(p and (p.attempt_count+1 >= c.max_attempts or not any(
                a == context.tick for a, _ in profile['legal_one_failure_pairs']))))
            tier = (0 if profile['last_nominal_success'] else 1 if profile['last_retry_preserving_start'] else 2) if p else (3 if context.candidates else 0)
            rows.append({'action': action, 'selected_id': p.packet_id if p else None,
                'flow_id': p.flow_id if p else None, 'tier': tier,
                'S1_loss_delta_lower': 0, 'S1_loss_delta_upper': upper['loss_count']-before['loss_count'],
                'S1_current_action_marginal_upper': upper['loss_count']-possible_before['loss_count'],
                'S1_drop_lower': before['drop_count'], 'S1_drop_upper': upper['drop_count'],
                'S1_late_lower': before['late_count'], 'S1_late_upper': upper['late_count'],
                'S2_new_path_loss_lower': len(lost), 'S2_new_path_loss_upper': len(lost)+fail_loss,
                'S2_new_path_loss_ids': lost, 'retry_reserve_loss': len(reserve), 'retry_reserve_loss_ids': reserve,
                'already_timing_infeasible': sum(h == 0 for h, _ in active.values()),
                'unreported_attempt_ids': sorted(unknown),
                'S3_gate_excess_lower': before['gate_excess_packets'], 'S3_gate_excess_upper': upper['gate_excess_packets'],
                'S3_gate_excess_bits_upper': upper['gate_excess_bits'],
                'H': profile, 'Z': str(debts.get(p.flow_id, 0) if p else 0),
                'EWMA': str(history.score(p.flow_id, 'ewma') if p else 0),
                'cumulative': str(history.score(p.flow_id, 'cumulative') if p else 0),
                'PPO_probability': probabilities[action]})
        return rows


PREFERENCES = ('base', 'Z', 'shadow_S1', 'EWMA', 'cumulative', 'guard_shadow',
               'guard_Z', 'guard_shadow_Z', 'guard_only', 'shadow_S2', 'shadow_S3')


def preference(rows, rule):
    """Untrained cost probe, not an action predicted from retraining PPO."""
    if rule not in PREFERENCES or not rows:
        raise ValueError('unknown/empty preference')
    def key(r):
        cost = ()
        if rule.startswith('guard_'):
            cost += (r['tier'],)
        if 'shadow' in rule and rule not in ('shadow_S2', 'shadow_S3'):
            cost += (r['S1_loss_delta_upper'], r['S3_gate_excess_upper'])
        if rule == 'shadow_S3':
            cost += (r['S3_gate_excess_upper'], r['S3_gate_excess_bits_upper'])
        if rule in ('guard_shadow', 'guard_shadow_Z', 'shadow_S2'):
            cost += (r['S2_new_path_loss_lower'], r['retry_reserve_loss'])
        statistic = 'Z' if rule in ('Z', 'guard_Z', 'guard_shadow_Z') else rule if rule in ('EWMA', 'cumulative') else None
        if statistic:
            cost += (-Fraction(r[statistic]),)
        # Using PPO as a tie-break changes neither its logits nor its weights.
        return cost+(-r['PPO_probability'], r['action'])
    return min(rows, key=key)['action']
