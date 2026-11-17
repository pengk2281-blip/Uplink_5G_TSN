"""M0 contract helpers for the canonical message-service environment.

This module is a behaviour-preserving successor adapter.  It deliberately
does not edit the frozen ``thesis_message_service_v1`` sources that identify
older evidence.  Any post-M0 execution must obtain radio probabilities and
contract-debt updates through this module (or a reviewed successor with the
same contract).
"""
from itertools import product

from .thesis_message_service_v1 import engine as E
from .thesis_message_service_v1 import projection as V


P_SUCCESS = float(E.R["success_probability"])
if not 0.0 <= P_SUCCESS <= 1.0:
    raise ValueError("radio.success_probability must be in [0, 1]")


def outcome_probability(outcomes):
    """Probability of independent per-TB outcomes from the single config source."""
    return (P_SUCCESS ** sum(bool(x) for x in outcomes)
            * (1.0 - P_SUCCESS) ** sum(not bool(x) for x in outcomes))


def joint_outcomes(action):
    """Enumerate the complete, untruncated joint outcome law for one action."""
    return tuple((bits, outcome_probability(bits))
                 for bits in product((False, True), repeat=len(action)))


def probability_by_slots(attempt_budgets, slots):
    """Whole-work completion probability using the registered radio law."""
    distribution = {0: 1.0}
    for allowed in attempt_budgets:
        nxt = {}
        for used, mass in distribution.items():
            for attempts in range(1, allowed + 1):
                if used + attempts <= slots:
                    probability = (1.0 - P_SUCCESS) ** (attempts - 1) * P_SUCCESS
                    nxt[used + attempts] = nxt.get(used + attempts, 0.0) + mass * probability
        distribution = nxt
    return sum(distribution.values())


def action_projection(obs, action):
    """Canonical public-state projection with config-sourced branch weights."""
    accum, mass, detail = [0.0] * 4, 0.0, []
    for bits, weight in joint_outcomes(action):
        successor = V.transition(obs, action, bits, count_model=False)
        value = V.state_projection(successor)["vector"]
        mass += weight
        accum = [x + weight * y for x, y in zip(accum, value)]
        detail.append((bits, weight, value))
    if len(detail) > E.SPEC["projection"]["branch_cap"] or abs(mass - 1.0) > 1e-12:
        raise ValueError("joint outcome probability ledger")
    return tuple(accum), tuple(detail)


def forecast_radio_bits(root_tick, scenario, depth, action):
    """Config-sourced planning outcomes in the existing independent key domain."""
    return tuple(E.quantile("planning-radio", root_tick, scenario, depth, command.ue)
                 < P_SUCCESS for command in action)


def forced_radio_outcomes(messages, key):
    """Cover every feasible decision/UE key so the frozen inline literal is bypassed.

    ``Environment`` already accepts an explicit outcome map.  Supplying the
    complete map preserves its event semantics while making the post-M0 path
    depend on the registered probability exactly once.
    """
    messages = tuple(messages)
    last_deadline = max((message.deadline for message in messages), default=0)
    ues = tuple(sorted({message.ue for message in messages}))
    forced = {}
    index = 0
    while E.decision(index) <= last_deadline:
        for ue in ues:
            forced[(index, ue)] = E.quantile("radio", key, index, ue) < P_SUCCESS
        index += 1
    return forced


def environment(messages, key="m0", forced=None):
    """Construct the direct L1 environment through the post-M0 probability path."""
    messages = tuple(messages)
    registered = forced_radio_outcomes(messages, key)
    if forced:
        unknown = set(forced) - set(registered)
        if unknown:
            raise ValueError(f"forced outcome outside registered decision/UE keys: {unknown}")
        registered.update({k: bool(v) for k, v in forced.items()})
    return E.Environment(messages, key=key, forced=registered)


def contract_debt_update(debt, targets, released_reports, message_flow):
    """Update the unique post-M0 VQ: causal per-flow timely-service debt.

    For all newly released reports in one decision interval,
    Q_f <- max(0, Q_f + rho_f * A_f - D_f).
    Targets are deliberately external inputs: E0 must source and freeze them;
    M0 freezes the queue semantics, not an unsupported numerical SLA.
    """
    updated = {flow: float(value) for flow, value in debt.items()}
    counts = {}
    timely = {}
    for report in released_reports:
        flow = message_flow[report.mid]
        counts[flow] = counts.get(flow, 0) + 1
        timely[flow] = timely.get(flow, 0) + int(report.timely)
    for flow in sorted(counts):
        if flow not in targets:
            raise KeyError(f"missing contract target for {flow}")
        target = float(targets[flow])
        if not 0.0 <= target <= 1.0:
            raise ValueError(f"contract target for {flow} must be in [0, 1]")
        updated[flow] = max(0.0, updated.get(flow, 0.0)
                            + target * counts[flow] - timely[flow])
    return updated
