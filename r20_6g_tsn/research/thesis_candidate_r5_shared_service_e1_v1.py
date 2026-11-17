from __future__ import annotations

import argparse
import functools
import hashlib
import itertools
import json
import math
import platform
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "r20_6g_tsn/docs/THESIS_CANDIDATE_R5_SHARED_SERVICE_E0_E1_PROTOCOL_20261020.md"
OUT = ROOT / "r20_6g_tsn/artifacts/thesis_candidate_r5_shared_service_e1_v1"
SLOTS = 6
WIRELESS_CAPACITY = 2
CQF_CAPACITY = 2
GATE_AFTER = {1: 1, 3: 2, 5: 3}
P_SUCCESS = (0.9, 0.7)  # mode 0=good, mode 1=bad
P_STAY = 0.75
WEIGHT_CASES = {
    "balanced": (1.0, 1.0, 1.0, 1.0),
    "control_debt": (2.0, 2.0, 1.0, 1.0),
    "sensing_debt": (1.0, 1.0, 2.0, 2.0),
}


@dataclass(frozen=True)
class Message:
    name: str
    kind: str
    release: int
    fragments: int
    deadline_gate: int


MESSAGES = (
    Message("C0", "control", 0, 1, 1),
    Message("C1", "control", 1, 1, 2),
    Message("S0", "sensing", 0, 3, 3),
    Message("S1", "sensing", 1, 3, 3),
)

# Active state is (delivered_fragments, unseen_fragments, failed_once_fragments,
# dead_fragments). Special first coordinate -1 means timely forwarded, -2 expired.
MsgState = tuple[int, int, int, int]
State = tuple[MsgState, ...]
Atom = tuple[int, str]  # message index, "new" or "retry"
Action = tuple[Atom, ...]


def initial_state() -> State:
    return tuple((0, m.fragments, 0, 0) for m in MESSAGES)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def active(ms: MsgState) -> bool:
    return ms[0] >= 0


def complete(i: int, ms: MsgState) -> bool:
    return active(ms) and ms[0] == MESSAGES[i].fragments


@functools.lru_cache(maxsize=None)
def legal_actions(t: int, state: State) -> tuple[Action, ...]:
    atoms: list[Atom] = []
    for i, (d, unseen, retry, dead) in enumerate(state):
        msg = MESSAGES[i]
        if not active(state[i]) or dead or complete(i, state[i]) or msg.release > t:
            continue
        if unseen:
            atoms.append((i, "new"))
        if retry:
            atoms.append((i, "retry"))
    actions: list[Action] = [()]
    for size in range(1, WIRELESS_CAPACITY + 1):
        for choice in itertools.combinations(atoms, size):
            if len({i for i, _ in choice}) == len(choice):
                actions.append(tuple(sorted(choice)))
    return tuple(actions)


def transmit(ms: MsgState, kind: str, success: bool) -> MsgState:
    d, unseen, retry, dead = ms
    if kind == "new":
        if unseen <= 0:
            raise ValueError("illegal new fragment")
        return (d + int(success), unseen - 1, retry + int(not success), dead)
    if kind == "retry":
        if retry <= 0:
            raise ValueError("illegal retry")
        return (d + int(success), unseen, retry - 1, dead + int(not success))
    raise ValueError(kind)


def apply_outcome(state: State, action: Action, bits: tuple[bool, ...]) -> State:
    updated = list(state)
    for atom, success in zip(action, bits):
        i, kind = atom
        updated[i] = transmit(updated[i], kind, success)
    return tuple(updated)


def process_gate(state: State, gate: int, weights: tuple[float, ...]) -> tuple[State, tuple[float, ...]]:
    updated = list(state)
    reward = [0.0] * len(MESSAGES)
    ready = [i for i, ms in enumerate(state) if complete(i, ms) and MESSAGES[i].deadline_gate >= gate]
    # With four unit frames and two later windows at most, serving earliest deadline
    # first is work-conserving and cannot reduce the remaining feasible frame count.
    ready.sort(key=lambda i: (MESSAGES[i].deadline_gate, -weights[i], i))
    for i in ready[:CQF_CAPACITY]:
        updated[i] = (-1, 0, 0, 0)
        reward[i] = 1.0
    for i, ms in enumerate(updated):
        if active(ms) and MESSAGES[i].deadline_gate == gate:
            updated[i] = (-2, 0, 0, 0)
    return tuple(updated), tuple(reward)


def mode_branches(mode: int) -> tuple[tuple[int, float], ...]:
    return ((mode, P_STAY), (1 - mode, 1.0 - P_STAY))


@functools.lru_cache(maxsize=None)
def branches(t: int, mode: int, state: State, action: Action, weights: tuple[float, ...]):
    if action not in legal_actions(t, state):
        raise ValueError("illegal joint action")
    p = P_SUCCESS[mode]
    rows = []
    for bits in itertools.product((False, True), repeat=len(action)):
        prob = math.prod(p if bit else 1.0 - p for bit in bits)
        next_state = apply_outcome(state, action, bits)
        reward = (0.0,) * len(MESSAGES)
        if t in GATE_AFTER:
            next_state, reward = process_gate(next_state, GATE_AFTER[t], weights)
        if t == SLOTS - 1:
            rows.append((prob, reward, mode, next_state))
        else:
            for next_mode, q in mode_branches(mode):
                rows.append((prob * q, reward, next_mode, next_state))
    return tuple(rows)


def weighted(vector: tuple[float, ...], weights: tuple[float, ...]) -> float:
    return sum(a * b for a, b in zip(vector, weights))


def add_vectors(a: tuple[float, ...], b: tuple[float, ...]) -> tuple[float, ...]:
    return tuple(x + y for x, y in zip(a, b))


def scale_vector(p: float, a: tuple[float, ...]) -> tuple[float, ...]:
    return tuple(p * x for x in a)


@functools.lru_cache(maxsize=None)
def exact_value(t: int, mode: int, state: State, weights: tuple[float, ...]) -> float:
    if t >= SLOTS:
        return 0.0
    return max(action_value(exact_value, t, mode, state, action, weights) for action in legal_actions(t, state))


def action_value(
    continuation: Callable[[int, int, State, tuple[float, ...]], float],
    t: int,
    mode: int,
    state: State,
    action: Action,
    weights: tuple[float, ...],
) -> float:
    total = 0.0
    for probability, reward, next_mode, next_state in branches(t, mode, state, action, weights):
        future = 0.0 if t == SLOTS - 1 else continuation(t + 1, next_mode, next_state, weights)
        total += probability * (weighted(reward, weights) + future)
    return total


def argmax_action(actions: tuple[Action, ...], values: list[float]) -> Action:
    # Prefer fewer TBs, then stable lexical action when expected values tie.
    return max(zip(values, actions), key=lambda item: (item[0], -len(item[1]), item[1]))[1]


@functools.lru_cache(maxsize=None)
def exact_action(t: int, mode: int, state: State, weights: tuple[float, ...]) -> Action:
    actions = legal_actions(t, state)
    values = [action_value(exact_value, t, mode, state, a, weights) for a in actions]
    return argmax_action(actions, values)


@functools.lru_cache(maxsize=None)
def dedicated_probability(t: int, mode: int, i: int, ms: MsgState) -> float:
    if not active(ms):
        return float(ms[0] == -1)
    if complete(i, ms):
        return 1.0
    last_slot = 2 * MESSAGES[i].deadline_gate - 1
    if t > last_slot or ms[3] > 0:
        return 0.0
    choices = []
    if ms[2] > 0:
        choices.append("retry")
    if ms[1] > 0:
        choices.append("new")
    if not choices:
        return 0.0
    p = P_SUCCESS[mode]
    best = 0.0
    for kind in choices:
        value = 0.0
        for success, ps in ((False, 1.0 - p), (True, p)):
            after = transmit(ms, kind, success)
            if complete(i, after):
                tail = 1.0
                value += ps * tail
                continue
            if t == last_slot:
                continue
            tail = sum(q * dedicated_probability(t + 1, nm, i, after) for nm, q in mode_branches(mode))
            value += ps * tail
        best = max(best, value)
    return best


def dedicated_skip_probability(t: int, mode: int, i: int, ms: MsgState) -> float:
    last_slot = 2 * MESSAGES[i].deadline_gate - 1
    if t >= last_slot:
        return float(complete(i, ms))
    return sum(q * dedicated_probability(t + 1, nm, i, ms) for nm, q in mode_branches(mode))


@functools.lru_cache(maxsize=None)
def independent_action(t: int, mode: int, state: State, weights: tuple[float, ...]) -> Action:
    best_by_message: dict[int, tuple[float, Atom]] = {}
    p = P_SUCCESS[mode]
    for action in legal_actions(t, state):
        if len(action) != 1:
            continue
        atom = action[0]
        i, kind = atom
        ms = state[i]
        forced = 0.0
        for success, ps in ((False, 1.0 - p), (True, p)):
            after = transmit(ms, kind, success)
            if complete(i, after):
                tail = 1.0
            elif t >= 2 * MESSAGES[i].deadline_gate - 1:
                tail = 0.0
            else:
                tail = sum(q * dedicated_probability(t + 1, nm, i, after) for nm, q in mode_branches(mode))
            forced += ps * tail
        skipped = dedicated_skip_probability(t, mode, i, ms)
        score = weights[i] * (forced - skipped)
        candidate = (score, atom)
        if i not in best_by_message or candidate > best_by_message[i]:
            best_by_message[i] = candidate
    ranked = sorted(best_by_message.values(), key=lambda x: (x[0], -MESSAGES[x[1][0]].deadline_gate, x[1]), reverse=True)
    chosen = [atom for score, atom in ranked[:WIRELESS_CAPACITY] if score > 1e-14]
    return tuple(sorted(chosen))


@functools.lru_cache(maxsize=None)
def independent_value(t: int, mode: int, state: State, weights: tuple[float, ...]) -> float:
    if t >= SLOTS:
        return 0.0
    return action_value(independent_value, t, mode, state, independent_action(t, mode, state, weights), weights)


@functools.lru_cache(maxsize=None)
def rollout_plan_value(t: int, mode: int, state: State, weights: tuple[float, ...], depth: int) -> float:
    if t >= SLOTS:
        return 0.0
    if depth <= 0:
        return independent_value(t, mode, state, weights)
    def continuation(nt: int, nm: int, ns: State, nw: tuple[float, ...]) -> float:
        return rollout_plan_value(nt, nm, ns, nw, depth - 1)
    return max(action_value(continuation, t, mode, state, a, weights) for a in legal_actions(t, state))


@functools.lru_cache(maxsize=None)
def rollout_action(t: int, mode: int, state: State, weights: tuple[float, ...], depth: int) -> Action:
    actions = legal_actions(t, state)
    def continuation(nt: int, nm: int, ns: State, nw: tuple[float, ...]) -> float:
        return rollout_plan_value(nt, nm, ns, nw, depth - 1)
    values = [action_value(continuation, t, mode, state, a, weights) for a in actions]
    return argmax_action(actions, values)


def policy_action(name: str, t: int, mode: int, state: State, weights: tuple[float, ...]) -> Action:
    if name == "IR":
        return independent_action(t, mode, state, weights)
    if name == "R1":
        return rollout_action(t, mode, state, weights, 1)
    if name == "R2":
        return rollout_action(t, mode, state, weights, 2)
    if name == "DP":
        return exact_action(t, mode, state, weights)
    raise ValueError(name)


@functools.lru_cache(maxsize=None)
def evaluate_vector(name: str, t: int, mode: int, state: State, weights: tuple[float, ...]) -> tuple[float, ...]:
    if t >= SLOTS:
        return (0.0,) * len(MESSAGES)
    action = policy_action(name, t, mode, state, weights)
    total = (0.0,) * len(MESSAGES)
    mass = 0.0
    for probability, reward, next_mode, next_state in branches(t, mode, state, action, weights):
        future = (0.0,) * len(MESSAGES) if t == SLOTS - 1 else evaluate_vector(
            name, t + 1, next_mode, next_state, weights
        )
        total = add_vectors(total, scale_vector(probability, add_vectors(reward, future)))
        mass += probability
    if abs(mass - 1.0) > 1e-12:
        raise RuntimeError(f"probability mass {mass}")
    return total


def model_invariants() -> dict:
    checked_actions = 0
    violations = []
    stack = [(0, mode, initial_state(), WEIGHT_CASES["balanced"]) for mode in (0, 1)]
    seen = set()
    while stack:
        t, mode, state, weights = stack.pop()
        key = (t, mode, state)
        if key in seen or t >= SLOTS:
            continue
        seen.add(key)
        for action in legal_actions(t, state):
            checked_actions += 1
            if len(action) > WIRELESS_CAPACITY or len({i for i, _ in action}) != len(action):
                violations.append({"t": t, "action": action})
            for probability, _, nm, ns in branches(t, mode, state, action, weights):
                if probability > 0 and t + 1 < SLOTS:
                    stack.append((t + 1, nm, ns, weights))
    return {
        "passed": not violations,
        "reachable_states": len(seen),
        "checked_actions": checked_actions,
        "violations": violations[:10],
        "first_and_retry_share_capacity": True,
        "hidden_free_primary_path": False,
    }


def nonadditivity_audit() -> dict:
    witnesses = []
    for case, weights in WEIGHT_CASES.items():
        for mode in (0, 1):
            state = initial_state()
            atoms = [a[0] for a in legal_actions(0, state) if len(a) == 1]
            q0 = action_value(exact_value, 0, mode, state, (), weights)
            for a, b in itertools.combinations(atoms, 2):
                if a[0] == b[0]:
                    continue
                pair = tuple(sorted((a, b)))
                if pair not in legal_actions(0, state):
                    continue
                qa = action_value(exact_value, 0, mode, state, (a,), weights)
                qb = action_value(exact_value, 0, mode, state, (b,), weights)
                qab = action_value(exact_value, 0, mode, state, pair, weights)
                interaction = (qab - qa - qb + q0) / sum(weights)
                witnesses.append(
                    {
                        "weight_case": case,
                        "initial_mode": "good" if mode == 0 else "bad",
                        "a": a,
                        "b": b,
                        "q_empty": q0,
                        "q_a": qa,
                        "q_b": qb,
                        "q_pair": qab,
                        "normalized_interaction": interaction,
                    }
                )
    witnesses.sort(key=lambda row: abs(row["normalized_interaction"]), reverse=True)
    maximum = abs(witnesses[0]["normalized_interaction"]) if witnesses else 0.0
    return {"passed": maximum >= 0.01, "threshold": 0.01, "max_abs_interaction": maximum, "top_witnesses": witnesses[:6]}


def evaluate_registered_roots() -> tuple[list[dict], dict]:
    rows = []
    max_exact_error = 0.0
    for case, weights in WEIGHT_CASES.items():
        for mode in (0, 1):
            methods = {}
            for name in ("IR", "R1", "R2", "DP"):
                started = time.perf_counter()
                vector = evaluate_vector(name, 0, mode, initial_state(), weights)
                elapsed = time.perf_counter() - started
                utility = weighted(vector, weights)
                normalized = utility / sum(weights)
                methods[name] = {
                    "per_message_timely_probability": dict(zip((m.name for m in MESSAGES), vector)),
                    "control_mean": (vector[0] + vector[1]) / 2,
                    "sensing_mean": (vector[2] + vector[3]) / 2,
                    "weighted_utility": utility,
                    "normalized_weighted_utility": normalized,
                    "wall_seconds": elapsed,
                    "root_action": policy_action(name, 0, mode, initial_state(), weights),
                }
            direct = exact_value(0, mode, initial_state(), weights)
            max_exact_error = max(max_exact_error, abs(direct - methods["DP"]["weighted_utility"]))
            strong_name = max(("IR", "R1", "R2"), key=lambda n: methods[n]["weighted_utility"])
            gap = methods["DP"]["normalized_weighted_utility"] - methods[strong_name]["normalized_weighted_utility"]
            rows.append(
                {
                    "weight_case": case,
                    "initial_mode": "good" if mode == 0 else "bad",
                    "methods": methods,
                    "best_strong": strong_name,
                    "normalized_gap_dp_minus_best_strong": gap,
                }
            )
    exact_check = {"passed": max_exact_error <= 1e-10, "max_abs_bellman_vs_policy_error": max_exact_error, "tolerance": 1e-10}
    return rows, exact_check


def decide(invariants: dict, exact_check: dict, nonadditive: dict, rows: list[dict]) -> dict:
    structure = invariants["passed"] and exact_check["passed"] and nonadditive["passed"]
    balanced_good = next(r for r in rows if r["weight_case"] == "balanced" and r["initial_mode"] == "good")
    dp_bg = balanced_good["methods"]["DP"]
    feasible = dp_bg["control_mean"] >= 0.85 and dp_bg["sensing_mean"] >= 0.60
    gaps = [r["normalized_gap_dp_minus_best_strong"] for r in rows]
    residual = sum(gaps) / len(gaps) >= 0.005 and sum(g >= 0.002 for g in gaps) >= 4
    if not structure:
        code = "STOP_MODEL_REPAIR_NOT_ESTABLISHED"
    elif not feasible:
        code = "STOP_REGISTERED_COORDINATE_DEGENERATE"
    elif not residual:
        code = "STOP_STRONG_SHORT_PLANNING_COVERS"
    else:
        code = "E1_PASS_TO_E2_PROTOCOL"
    return {
        "code": code,
        "e1_s_structure_pass": structure,
        "nondegenerate_feasibility_pass": feasible,
        "residual_value_pass": residual,
        "mean_normalized_gap": sum(gaps) / len(gaps),
        "roots_gap_ge_0_002": sum(g >= 0.002 for g in gaps),
        "registered_roots": len(gaps),
        "thresholds": {"mean_gap": 0.005, "root_gap": 0.002, "root_count": 4, "control": 0.85, "sensing": 0.60},
        "authorizes_training": False,
    }


def report_text(results: dict, decision: dict) -> str:
    lines = [
        "# 候选 R5 共享服务 E1 结果",
        "",
        f"结论：**`{decision['code']}`**。本轮无训练，不授权 E2 或确认评价。",
        "",
        "## 结构门",
        "",
        f"- 共享容量不变量：`{results['invariants']['passed']}`；覆盖 {results['invariants']['reachable_states']} 个可达状态、{results['invariants']['checked_actions']} 个合法动作。",
        f"- Bellman/冻结策略独立重算：`{results['exact_check']['passed']}`；最大误差 {results['exact_check']['max_abs_bellman_vs_policy_error']:.3e}。",
        f"- 非可加见证：`{results['nonadditivity']['passed']}`；最大归一化二阶交互 {results['nonadditivity']['max_abs_interaction']:.6f}。",
        "",
        "## 强对照与精确上界",
        "",
        "|债务切片|初态|IR|R1|R2|DP|best strong|DP差值|",
        "|---|---|---:|---:|---:|---:|---|---:|",
    ]
    for row in results["registered_roots"]:
        m = row["methods"]
        lines.append(
            f"|{row['weight_case']}|{row['initial_mode']}|{m['IR']['normalized_weighted_utility']:.6f}|"
            f"{m['R1']['normalized_weighted_utility']:.6f}|{m['R2']['normalized_weighted_utility']:.6f}|"
            f"{m['DP']['normalized_weighted_utility']:.6f}|{row['best_strong']}|"
            f"{row['normalized_gap_dp_minus_best_strong']:.6f}|"
        )
    bg = next(r for r in results["registered_roots"] if r["weight_case"] == "balanced" and r["initial_mode"] == "good")
    lines.extend(
        [
            "",
            f"平衡/good 根的 DP 控制类均值为 {bg['methods']['DP']['control_mean']:.6f}，感知类均值为 {bg['methods']['DP']['sensing_mean']:.6f}。",
            f"六根平均归一化差值为 {decision['mean_normalized_gap']:.6f}；达到 0.002 的根为 {decision['roots_gap_ge_0_002']}/{decision['registered_roots']}。",
            "",
            "## 解释边界",
            "",
            "结构门通过只说明新模型确实含有首次发送、反馈重传、整报文完成与 CQF 窗口造成的联合价值；不等于 RL 有效。价值门只有在同信息、同动作权限的 R2 之后仍有预注册缺口时才允许另立 E2。所有数值均是透明研究坐标，不是 3GPP 合规或真实部署性能。",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    invariants = model_invariants()
    rows, exact_check = evaluate_registered_roots()
    nonadditive = nonadditivity_audit()
    results = {
        "schema": "thesis_candidate_r5_shared_service_e1_v1",
        "protocol_sha256": sha256(PROTOCOL),
        "script_sha256_before_outputs": sha256(Path(__file__)),
        "model": {
            "slots": SLOTS,
            "wireless_capacity": WIRELESS_CAPACITY,
            "cqf_capacity": CQF_CAPACITY,
            "gates_after_slots": GATE_AFTER,
            "p_success_good_bad": P_SUCCESS,
            "p_stay": P_STAY,
            "messages": [m.__dict__ for m in MESSAGES],
            "weight_cases": WEIGHT_CASES,
        },
        "invariants": invariants,
        "exact_check": exact_check,
        "nonadditivity": nonadditive,
        "registered_roots": rows,
        "wall_seconds": time.time() - started,
    }
    decision = decide(invariants, exact_check, nonadditive, rows)
    (args.out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out / "decision.json").write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out / "REPORT.md").write_text(report_text(results, decision), encoding="utf-8")
    manifest = {
        "schema": "thesis_candidate_r5_shared_service_e1_v1_manifest",
        "created_unix": time.time(),
        "python": sys.version,
        "platform": platform.platform(),
        "protocol": {"path": str(PROTOCOL.relative_to(ROOT)), "sha256": sha256(PROTOCOL)},
        "script": {"path": str(Path(__file__).resolve().relative_to(ROOT)), "sha256": sha256(Path(__file__))},
        "outputs": {},
    }
    for name in ("results.json", "decision.json", "REPORT.md"):
        manifest["outputs"][name] = sha256(args.out / name)
    (args.out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(decision, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
