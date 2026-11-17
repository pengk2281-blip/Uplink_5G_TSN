"""Frozen no-training E1-A probe for candidate S.

The formal entry point creates an exclusive artifact directory.  Importing this
module and calling ``build_root`` are preflight-only and do not write results.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction as F
from functools import lru_cache
from hashlib import sha256
from itertools import product
from pathlib import Path
import copy
import json
import sys
import time

from r20_6g_tsn.research.thesis_message_service_v1 import engine as E
from r20_6g_tsn.research.thesis_message_service_v1 import controls as Ctl
from r20_6g_tsn.research.thesis_message_service_v1 import projection as Proj
from r20_6g_tsn.research import thesis_m0_l1_contract_v1 as M0


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "r20_6g_tsn" / "artifacts" / "thesis_candidate_s_e1a_v1"
PROTOCOL = ROOT / "r20_6g_tsn" / "docs" / "THESIS_CANDIDATE_S_E1A_PROTOCOL_20261020.md"
SCRIPT = Path(__file__).resolve()
MS = E.MS
ROOT_INDEX = 28
LAST_INDEX = 31
MAX_TRANSITIONS = 2_000_000
MAX_SECONDS = 900.0
P_SUCCESS = F(str(M0.P_SUCCESS))
if not F(0) <= P_SUCCESS <= F(1):
    raise ValueError("configured probability outside [0,1]")


class BudgetStop(RuntimeError):
    pass


@dataclass
class RunBudget:
    started: float
    transitions: int = 0

    def check(self, extra=0):
        if self.transitions + extra > MAX_TRANSITIONS:
            raise BudgetStop("transition cap")
        if time.monotonic() - self.started > MAX_SECONDS:
            raise BudgetStop("wall-clock cap")
        self.transitions += extra


@dataclass(frozen=True)
class Point:
    # recovery A0, other A0, aggregate B1 (two messages), E1, expected suffix attempts
    values: tuple[F, F, F, F, F]
    first_action: str
    digest: str


def sha(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def tick(ms) -> int:
    value = F(str(ms)) * MS
    if value.denominator != 1:
        raise ValueError(f"non-integral tick for {ms} ms")
    return value.numerator


def messages():
    return (
        E.Message("g0/E1:event", "g0/E1", "g0/A1", tick("10.5"), tick("16.5"), 100),
        E.Message("g0/A0:old", "g0/A0", "g0/A0", tick(12), tick(13), 20),
        E.Message("g1/A0:old", "g1/A0", "g1/A0", tick(12), tick(13), 20),
        E.Message("g0/A0:fresh", "g0/A0", "g0/A0", tick(14), tick(15), 20),
        E.Message("g1/A0:fresh", "g1/A0", "g1/A0", tick(14), tick(15), 20),
        E.Message("g0/B1:fresh", "g0/B1", "g0/B1", tick(14), tick(15), 20),
        E.Message("g1/B1:fresh", "g1/B1", "g1/B1", tick(14), tick(15), 20),
    )


def action_repr(action) -> str:
    return repr(tuple((c.ue, c.tbid, tuple((p.mid, p.offset, p.size) for p in c.parts)) for c in action))


def find_single(obs, mid, offset=None):
    candidates = []
    for action in E.legal_actions(obs):
        if len(action) != 1:
            continue
        parts = action[0].parts
        if any(p.mid == mid and (offset is None or p.offset == offset) for p in parts):
            candidates.append(action)
    if not candidates:
        raise AssertionError(f"no singleton action for {mid} offset={offset} at {obs.index}")
    return min(candidates, key=action_repr)


def advance_to(env, index):
    while not env.done and env.observation.index < index:
        env.step(())
    if env.done or env.observation.index != index:
        raise AssertionError(f"failed to reach decision {index}")


def force_step(env, action, outcomes):
    if len(action) != len(outcomes):
        raise AssertionError("outcome arity")
    idx = env.observation.index
    for command, outcome in zip(action, outcomes):
        key = (idx, command.ue)
        # M0 pre-registers a complete actual-execution table.  Exact
        # counterfactual integration replaces only the current selected keys.
        env.forced[key] = bool(outcome)
    env.step(action)


def build_root(signature: str, critical_group: int):
    if signature not in ("EV_FRESH", "EV_RETRY") or critical_group not in (0, 1):
        raise ValueError("unregistered root")
    env = M0.environment(messages(), key=f"candidate-s/{signature}/g{critical_group}")
    advance_to(env, 22)
    if signature == "EV_RETRY":
        a = find_single(env.observation, "g0/E1:event", 0)
        force_step(env, a, (True,))
        if env.observation.index != 23:
            raise AssertionError("prefix decision sequence")
        a = find_single(env.observation, "g0/E1:event", 31)
        force_step(env, a, (False,))
    else:
        env.step(())
        env.step(())
    advance_to(env, 24)
    normal_group = 1 - critical_group
    a = find_single(env.observation, f"g{normal_group}/A0:old", 0)
    force_step(env, a, (True,))
    advance_to(env, ROOT_INDEX)
    obs = env.observation
    reports = {r.mid: r for r in obs.reports}
    if reports[f"g{critical_group}/A0:old"].timely:
        raise AssertionError("critical prefix must miss")
    if not reports[f"g{normal_group}/A0:old"].timely:
        raise AssertionError("normal prefix must be timely")
    event_tbs = [tb for tb in obs.tbs if any(p.mid == "g0/E1:event" for p in tb.parts)]
    if signature == "EV_FRESH" and event_tbs:
        raise AssertionError("EV_FRESH event progress")
    if signature == "EV_RETRY":
        confirmed = sum(sum(p.size for p in tb.parts) for tb in event_tbs if True in tb.outcomes)
        failed_once = sum(tb.outcomes == (False,) for tb in event_tbs)
        if confirmed != 31 or failed_once != 1:
            raise AssertionError("EV_RETRY event progress")
    if obs.tick != E.decision(ROOT_INDEX):
        raise AssertionError("root tick")
    if len({c.ue for action in E.legal_actions(obs) for c in action}) != 5:
        raise AssertionError("root must expose five competing UEs")
    return env


def hidden_fingerprint(env):
    heap = tuple(sorted((t, pri, kind, repr(payload)) for t, pri, _, kind, payload in env.heap))
    return repr((tuple(sorted(env.completed.items())), tuple(sorted(env.fatal)),
                 tuple(sorted((k, tuple(sorted(v))) for k, v in env.rx.items())),
                 tuple(sorted(env.rx_complete.items())),
                 tuple((a, m.mid) for a, m in env.stage), tuple(sorted(env.inflight.items())), heap))


def branch(env, action, outcomes, budget: RunBudget):
    budget.check(1)
    nxt = copy.deepcopy(env)
    force_step(nxt, action, outcomes)
    return nxt


def outcome_rows(action):
    for bits in product((False, True), repeat=len(action)):
        successes = sum(bits)
        yield bits, P_SUCCESS**successes * (F(1)-P_SUCCESS)**(len(bits)-successes)


def finish_empty(env):
    done = copy.deepcopy(env)
    while not done.done:
        done.step(())
    return done


def terminal_values(env, critical_group):
    done = finish_empty(env)
    completed = done.completed
    other = 1 - critical_group
    values = (
        F(int(f"g{critical_group}/A0:fresh" in completed)),
        F(int(f"g{other}/A0:fresh" in completed)),
        F(sum(f"g{g}/B1:fresh" in completed for g in (0, 1))),
        F(int("g0/E1:event" in completed)),
        F(0),
    )
    return values


def add_values(a, b, scale=F(1)):
    return tuple(x + scale * y for x, y in zip(a, b))


def dominates(a, b, strict_j=False):
    business_a, business_b = a[:4], b[:4]
    if not all(x >= y for x, y in zip(business_a, business_b)):
        return False
    if strict_j:
        return sum(business_a) > sum(business_b)
    return any(x > y for x, y in zip(business_a, business_b)) or a[4] < b[4]


def prune(points):
    unique = {}
    for p in points:
        old = unique.get(p.values)
        if old is None or (p.first_action, p.digest) < (old.first_action, old.digest):
            unique[p.values] = p
    rows = list(unique.values())
    keep = []
    for i, p in enumerate(rows):
        if not any(i != j and dominates(q.values, p.values) for j, q in enumerate(rows)):
            keep.append(p)
    return tuple(sorted(keep, key=lambda p: (p.values, p.first_action, p.digest)))


class Solver:
    def __init__(self, root_env, critical_group, budget):
        self.root_env = root_env
        self.critical_group = critical_group
        self.budget = budget
        self.envs = {}
        self.hidden = {}
        self.frontier_cache = {}
        self.policy_cache = {}
        self.tail_cache = {}

    def register(self, env):
        obs = env.observation
        if obs is None:
            raise AssertionError("terminal state cannot be registered")
        fp = hidden_fingerprint(env)
        if obs in self.hidden and self.hidden[obs] != fp:
            raise RuntimeError("same public observation has distinct hidden continuation")
        self.hidden[obs] = fp
        self.envs.setdefault(obs, copy.deepcopy(env))
        return obs

    def final(self, env):
        return terminal_values(env, self.critical_group)

    def exact_frontier(self, env):
        obs = self.register(env)
        if obs in self.frontier_cache:
            return self.frontier_cache[obs]
        if obs.index > LAST_INDEX:
            p = Point(self.final(env), "terminal", sha256(repr(obs).encode()).hexdigest()[:16])
            self.frontier_cache[obs] = (p,)
            return (p,)
        candidates = []
        for action in E.legal_actions(obs):
            combined = (Point((F(0),)*5, action_repr(action), ""),)
            for bits, probability in outcome_rows(action):
                successor = branch(env, action, bits, self.budget)
                continuation = self.exact_frontier(successor)
                expanded = []
                tag = repr(bits)
                for left in combined:
                    for right in continuation:
                        values = add_values(left.values, right.values, probability)
                        digest = sha256((left.digest+tag+right.digest).encode()).hexdigest()[:16]
                        expanded.append(Point(values, action_repr(action), digest))
                combined = prune(expanded)
            with_attempts = []
            for p in combined:
                values = p.values[:4] + (p.values[4] + len(action),)
                with_attempts.append(Point(values, action_repr(action), p.digest))
            candidates.extend(with_attempts)
            self.budget.check()
        result = prune(candidates)
        self.frontier_cache[obs] = result
        return result

    def window_action(self, env):
        actions = E.legal_actions(env.observation)
        return Ctl.simple_control(env.observation, actions, "window_work")

    def ranked_action(self, env, critical_first=False):
        obs, actions = env.observation, E.legal_actions(env.observation)
        critical = f"g{self.critical_group}/A0:fresh"
        ranks = Ctl.ranks(obs, "window_work")
        if critical_first and critical in ranks:
            ranks = dict(ranks)
            ranks[critical] = (-1, -1, -1, critical)
        order = {mid: i for i, mid in enumerate(sorted(ranks, key=ranks.get))}
        def key(action):
            served = {p.mid for c in action for p in c.parts}
            mask = tuple(-int(mid in served) for mid in sorted(order, key=order.get))
            return mask + (-len(action), -sum(p.size for c in action for p in c.parts), action_repr(action))
        return min(actions, key=key)

    def completion_score(self, obs, action):
        totals = [F(0), F(0)]
        critical = f"g{self.critical_group}/A0:fresh"
        for bits, probability in outcome_rows(action):
            state = Proj.transition(obs, action, bits, count_model=False)
            score = F(0)
            cscore = F(0)
            for m in state.messages:
                if m.deadline <= state.tick:
                    continue
                _, confirmed, decoded, _, live = E.knowledge(state)
                if len(confirmed[m.mid]) == m.size:
                    value = F(int(((decoded[m.mid]+E.C['forward'])//E.T+1)*E.T+E.T
                                  <= m.deadline))
                elif m.mid not in live:
                    value = F(0)
                else:
                    slots = sum(Ctl.wire_finish(i) <= m.deadline
                                for i in range(state.index, state.index+16))
                    distribution = {0: F(1)}
                    for allowed in Ctl.remaining_attempt_budgets(state, m):
                        nxt = {}
                        for used, mass in distribution.items():
                            for attempts in range(1, allowed+1):
                                if used+attempts <= slots:
                                    probability_done = ((F(1)-P_SUCCESS)**(attempts-1)
                                                        * P_SUCCESS)
                                    nxt[used+attempts] = (nxt.get(used+attempts, F(0))
                                                         + mass*probability_done)
                        distribution = nxt
                    value = sum(distribution.values(), F(0))
                score += value
                if m.mid == critical:
                    cscore = value
            totals[0] += probability * score
            totals[1] += probability * cscore
        return tuple(totals)

    def completion_action(self, env, debt=False):
        actions = E.legal_actions(env.observation)
        ranked = []
        for action in actions:
            total, critical = self.completion_score(env.observation, action)
            key = ((critical, total) if debt else (total, critical)) + (F(len(action)),)
            ranked.append((key, action_repr(action), action))
        best_key = max(row[0] for row in ranked)
        return min((row for row in ranked if row[0] == best_key), key=lambda row: row[1])[2]

    @staticmethod
    def lex_key(values):
        return (values[0], sum(values[:4]), values[1], values[2], values[3], -values[4])

    def evaluate_from(self, env, selector, name):
        obs = self.register(env)
        key = (name, obs)
        if key in self.policy_cache:
            return self.policy_cache[key]
        if obs.index > LAST_INDEX:
            result = self.final(env)
            self.policy_cache[key] = result
            return result
        action = selector(env)
        value = (F(0),)*5
        for bits, probability in outcome_rows(action):
            successor = branch(env, action, bits, self.budget)
            value = add_values(value, self.evaluate_from(successor, selector, name), probability)
        value = value[:4] + (value[4] + len(action),)
        self.policy_cache[key] = value
        return value

    def lookahead_value(self, env, depth):
        obs = self.register(env)
        key = (obs, depth)
        if key in self.tail_cache:
            return self.tail_cache[key]
        if obs.index > LAST_INDEX:
            result = (self.final(env), ())
        elif depth <= 0:
            action = self.window_action(env)
            value = self.evaluate_from(env, self.window_action, "window-tail")
            result = (value, action)
        else:
            best = None
            for action in E.legal_actions(obs):
                value = (F(0),)*5
                for bits, probability in outcome_rows(action):
                    successor = branch(env, action, bits, self.budget)
                    tail, _ = self.lookahead_value(successor, depth-1)
                    value = add_values(value, tail, probability)
                value = value[:4] + (value[4] + len(action),)
                item = (self.lex_key(value), action_repr(action), value, action)
                if (best is None or item[0] > best[0]
                        or (item[0] == best[0] and item[1] < best[1])):
                    best = item
            result = (best[2], best[3])
        self.tail_cache[key] = result
        return result

    def mpc_selector(self, mode):
        def select(env):
            if mode == "MPC-1":
                depth = 1
            elif mode == "MPC-2":
                depth = 2
            elif mode == "MPC-survival":
                depth = max(0, 30-env.observation.index)
            else:
                raise ValueError(mode)
            return self.lookahead_value(env, depth)[1]
        return select

    def strong_results(self, env):
        selectors = {
            "window_work": self.window_action,
            "survival_slack": lambda x: self.ranked_action(x, True),
            "dual_mode": lambda x: self.ranked_action(x, True),
            "completion_marginal": lambda x: self.completion_action(x, False),
            "debt_maxweight": lambda x: self.completion_action(x, True),
            "MPC-1": self.mpc_selector("MPC-1"),
            "MPC-2": self.mpc_selector("MPC-2"),
            "MPC-survival": self.mpc_selector("MPC-survival"),
        }
        rows = {}
        for name, selector in selectors.items():
            value = self.evaluate_from(copy.deepcopy(env), selector, name)
            first = selector(copy.deepcopy(env))
            rows[name] = {"values": value, "first_action": action_repr(first)}
        return rows


def nondominated_strong(rows):
    names = sorted(rows)
    result = []
    for name in names:
        value = rows[name]["values"]
        if not any(other != name and dominates(rows[other]["values"], value)
                   for other in names):
            result.append(name)
    return result


def encode_fraction(x):
    return {"numerator": x.numerator, "denominator": x.denominator, "decimal": float(x)}


def metrics(values, prefix_attempts=0):
    recovery, other, b1sum, event, suffix_attempts = values
    full_count = F(1) + recovery + other + b1sum + event
    cont_count = recovery + other + b1sum + event
    return {
        "J_full": encode_fraction(full_count/F(7)),
        "J_cont": encode_fraction(cont_count/F(5)),
        "P_recover": encode_fraction(recovery),
        "timely_recovery_A0": encode_fraction(recovery),
        "timely_other_A0": encode_fraction(other),
        "timely_B1": encode_fraction(b1sum/F(2)),
        "timely_E1": encode_fraction(event),
        "suffix_attempts": encode_fraction(suffix_attempts),
        "total_attempts": encode_fraction(F(prefix_attempts)+suffix_attempts),
    }


def root_record(signature, critical_group, budget):
    env = build_root(signature, critical_group)
    prefix_attempts = env.attempts
    solver = Solver(env, critical_group, budget)
    strong = solver.strong_results(copy.deepcopy(env))
    frontier = solver.exact_frontier(copy.deepcopy(env))
    nd = nondominated_strong(strong)
    dominance = {}
    for name in nd:
        witnesses = [p for p in frontier if dominates(p.values, strong[name]["values"], strict_j=True)]
        dominance[name] = [{"metrics": metrics(p.values, prefix_attempts),
                            "first_action": p.first_action, "digest": p.digest}
                           for p in witnesses]
    passed = bool(nd) and all(dominance[name] for name in nd)
    obs = env.observation
    root = {
        "signature": signature,
        "critical_group": critical_group,
        "tick": obs.tick,
        "tick_ms": obs.tick/MS,
        "observation_sha256": sha256(repr(obs).encode()).hexdigest(),
        "prefix_attempts": prefix_attempts,
        "reports": [{"mid": r.mid, "release": r.release, "timely": r.timely,
                     "completion": r.completion} for r in obs.reports],
        "tbs": [repr(tb) for tb in obs.tbs],
        "legal_actions": len(E.legal_actions(obs)),
    }
    return {
        "root": root,
        "strong": {name: {"metrics": metrics(row["values"], prefix_attempts),
                           "first_action": row["first_action"]} for name, row in strong.items()},
        "strong_nondominated": nd,
        "dp_frontier_size": len(frontier),
        "dp_frontier": [{"metrics": metrics(p.values, prefix_attempts),
                         "first_action": p.first_action, "digest": p.digest} for p in frontier],
        "dominance_witnesses": dominance,
        "numeric_residual_pass": passed,
        "states": len(solver.envs),
    }


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    if OUT.exists():
        raise SystemExit(f"exclusive formal output already exists: {OUT}")
    OUT.mkdir(parents=True)
    started = time.monotonic()
    budget = RunBudget(started)
    roots = []
    status = "running"
    error = None
    try:
        for signature in ("EV_FRESH", "EV_RETRY"):
            for group in (0, 1):
                roots.append(root_record(signature, group, budget))
        numeric = all(r["numeric_residual_pass"] for r in roots)
        status = "E1A_NUMERIC_PASS_PENDING_MECHANISM_REVIEW" if numeric else "STOP_STRONG_METHOD_ON_EXACT_FRONTIER"
    except BudgetStop as exc:
        status, error = "E1A_INCOMPLETE_BUDGET", str(exc)
    except Exception as exc:
        status, error = "STOP_SETUP_OR_IMPLEMENTATION_FAILURE", repr(exc)
    elapsed = time.monotonic()-started
    result = {"protocol_status": "FROZEN", "decision": status, "error": error,
              "elapsed_seconds": elapsed, "transitions": budget.transitions,
              "roots_completed": len(roots), "roots": roots}
    write_json(OUT/"results.json", result)
    write_json(OUT/"roots.json", [r["root"] for r in roots])
    write_json(OUT/"decision.json", {k: result[k] for k in
               ("decision", "error", "elapsed_seconds", "transitions", "roots_completed")})
    manifest = {"protocol": str(PROTOCOL.relative_to(ROOT)), "protocol_sha256": sha(PROTOCOL),
                "script": str(SCRIPT.relative_to(ROOT)), "script_sha256": sha(SCRIPT),
                "engine_sha256": sha(Path(E.__file__)),
                "m0_adapter_sha256": sha(Path(M0.__file__)),
                "python": sys.version, "formal_runs": 1,
                "limits": {"seconds": MAX_SECONDS, "transitions": MAX_TRANSITIONS,
                           "roots": 4, "random_seeds": 0, "training": False}}
    write_json(OUT/"manifest.json", manifest)
    print(json.dumps({"decision": status, "elapsed_seconds": elapsed,
                      "transitions": budget.transitions, "roots_completed": len(roots)},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
