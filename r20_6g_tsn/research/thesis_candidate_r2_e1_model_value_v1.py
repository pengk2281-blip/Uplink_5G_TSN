from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from scipy.optimize import linprog


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "r20_6g_tsn/docs/THESIS_CANDIDATE_R2_E1_MODEL_VALUE_V1_PROTOCOL_20261019.md"
OUT = ROOT / "r20_6g_tsn/artifacts/thesis_candidate_r2_e1_model_value_v1_1"

FLOW_NAMES = ("control", "monitor")
ACTION_NAMES = ("none", "duplicate_control", "duplicate_monitor")
ACTION_COST = (0, 1, 2)
FRAME = 4
TARGET_DEN = 100

# (primary timely probability, secondary timely probability)
PROBABILITY_TABLE = {
    (0, 1, "wide"): (0.98, 0.96),
    (0, 1, "tight"): (0.88, 0.80),
    (0, 0, "wide"): (0.78, 0.72),
    (0, 0, "tight"): (0.45, 0.40),
    (1, 1, "wide"): (0.94, 0.90),
    (1, 1, "tight"): (0.74, 0.68),
    (1, 0, "wide"): (0.60, 0.55),
    (1, 0, "tight"): (0.30, 0.25),
}

THRESHOLDS = (0.0, 0.025, 0.05, 0.075, 0.10, 0.125, 0.15, 0.20)
CONTROL_WEIGHTS = (0.5, 1.0, 2.0)
V_VALUES = (0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6, 3.2)
MPC_HORIZONS = (2, 4)


@dataclass(frozen=True)
class Model:
    persistence: float = 0.8
    kappa: float = 0.8
    budget: int = 4
    window: bool = True
    targets: tuple[float, float] = (0.88, 0.76)
    horizon: int = 12
    stationary_good: float = 0.7

    @property
    def target_units(self) -> tuple[int, int]:
        units = tuple(int(round(v * TARGET_DEN)) for v in self.targets)
        if any(abs(u / TARGET_DEN - v) > 1e-12 for u, v in zip(units, self.targets)):
            raise ValueError("targets must be exact hundredths")
        return units  # type: ignore[return-value]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def transition(model: Model, state: int) -> tuple[float, float]:
    pi = model.stationary_good
    a = model.persistence
    p_good = pi + a * (1.0 - pi) if state == 1 else pi * (1.0 - a)
    return (1.0 - p_good, p_good)


def _phase(t: int) -> str:
    return "wide" if t % FRAME < 2 else "tight"


def _flow_probability(model: Model, t: int, state: int, flow: int, duplicated: bool) -> float:
    def at(phase: str) -> float:
        primary, secondary = PROBABILITY_TABLE[(flow, state, phase)]
        if not duplicated:
            return primary
        return primary + model.kappa * (1.0 - primary) * secondary

    if model.window:
        return at(_phase(t))
    # Two wide and two tight slots per frame: preserve each state's phase mean.
    return 0.5 * (at("wide") + at("tight"))


def success_probabilities(model: Model, t: int, state: int, action: int) -> tuple[float, float]:
    return tuple(
        _flow_probability(model, t, state, flow, action == flow + 1)
        for flow in range(2)
    )  # type: ignore[return-value]


def feasible_actions(budget_left: int) -> tuple[int, ...]:
    return tuple(a for a, cost in enumerate(ACTION_COST) if cost <= budget_left)


def next_budget(model: Model, t: int, budget_left: int, action: int) -> int:
    remaining = budget_left - ACTION_COST[action]
    return model.budget if (t + 1) % FRAME == 0 else remaining


def solve_cmdp(model: Model) -> dict:
    states: list[set[tuple[int, int]]] = [set() for _ in range(model.horizon)]
    states[0] = {(0, model.budget), (1, model.budget)}
    for t in range(model.horizon - 1):
        for state, budget_left in states[t]:
            for action in feasible_actions(budget_left):
                b_next = next_budget(model, t, budget_left, action)
                states[t + 1].update((next_state, b_next) for next_state in (0, 1))

    variables: list[tuple[int, int, int, int]] = []
    for t, layer in enumerate(states):
        for state, budget_left in sorted(layer):
            variables.extend((t, state, budget_left, action) for action in feasible_actions(budget_left))
    index = {item: i for i, item in enumerate(variables)}
    state_rows = [(t, state, budget_left) for t, layer in enumerate(states) for state, budget_left in sorted(layer)]
    row_index = {item: i for i, item in enumerate(state_rows)}

    a_eq = np.zeros((len(state_rows), len(variables)), dtype=float)
    b_eq = np.zeros(len(state_rows), dtype=float)
    initial = (1.0 - model.stationary_good, model.stationary_good)
    for state in (0, 1):
        b_eq[row_index[(0, state, model.budget)]] = initial[state]

    for item, j in index.items():
        t, state, budget_left, action = item
        a_eq[row_index[(t, state, budget_left)], j] += 1.0
        if t + 1 < model.horizon:
            b_next = next_budget(model, t, budget_left, action)
            for next_state, probability in enumerate(transition(model, state)):
                a_eq[row_index[(t + 1, next_state, b_next)], j] -= probability

    costs = np.array([ACTION_COST[action] for _, _, _, action in variables], dtype=float)
    services = np.zeros((2, len(variables)), dtype=float)
    for j, (t, state, _, action) in enumerate(variables):
        services[:, j] = success_probabilities(model, t, state, action)
    a_ub = -services
    b_ub = -np.asarray(model.targets, dtype=float) * model.horizon
    result = linprog(costs, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq,
                     bounds=(0.0, None), method="highs")
    if not result.success:
        return {"feasible": False, "status": int(result.status), "message": result.message}

    occupancy = np.asarray(result.x)
    expected_service = services @ occupancy
    expected_cost = float(costs @ occupancy)
    eq_residual = float(np.max(np.abs(a_eq @ occupancy - b_eq)))
    constraint_slack = expected_service - np.asarray(model.targets) * model.horizon
    active_budget_fraction = expected_cost / ((model.horizon / FRAME) * model.budget)
    action_mass = {
        ACTION_NAMES[action]: float(sum(occupancy[j] for j, item in enumerate(variables) if item[3] == action))
        for action in range(3)
    }
    return {
        "feasible": True,
        "expected_duplicate_bytes": expected_cost,
        "timely_rates": [float(v / model.horizon) for v in expected_service],
        "constraint_slack_messages": [float(v) for v in constraint_slack],
        "flow_equality_max_abs_residual": eq_residual,
        "active_budget_fraction": active_budget_fraction,
        "action_mass": action_mass,
        "solver_status": int(result.status),
        "solver_message": result.message,
        "variables": len(variables),
        "flow_rows": len(state_rows),
    }


def _choose_best(scores: Iterable[tuple[float, int]]) -> int:
    # Prefer no action, then lower byte cost, under numerical ties.
    best_score = 0.0
    best_action = 0
    for score, action in scores:
        if score > best_score + 1e-12:
            best_score, best_action = score, action
        elif abs(score - best_score) <= 1e-12 and ACTION_COST[action] < ACTION_COST[best_action]:
            best_action = action
    return best_action


def threshold_chooser(model: Model, threshold: float, control_weight: float) -> Callable:
    def choose(t: int, state: int, budget_left: int, _q0: int, _q1: int) -> int:
        base = success_probabilities(model, t, state, 0)
        candidates = []
        for action in feasible_actions(budget_left):
            if action == 0:
                continue
            flow = action - 1
            gain = success_probabilities(model, t, state, action)[flow] - base[flow]
            weight = control_weight if flow == 0 else 1.0
            score = weight * gain / ACTION_COST[action] - threshold
            candidates.append((score, action))
        return _choose_best(candidates)

    return choose


def vq_dpp_chooser(model: Model, v_value: float) -> Callable:
    def choose(t: int, state: int, budget_left: int, q0: int, q1: int) -> int:
        base = success_probabilities(model, t, state, 0)
        queues = (q0 / TARGET_DEN, q1 / TARGET_DEN)
        candidates = []
        for action in feasible_actions(budget_left):
            if action == 0:
                continue
            flow = action - 1
            gain = success_probabilities(model, t, state, action)[flow] - base[flow]
            score = queues[flow] * gain - v_value * ACTION_COST[action]
            candidates.append((score, action))
        return _choose_best(candidates)

    return choose


def vq_mpc_chooser(model: Model, v_value: float, lookahead: int) -> Callable:
    @lru_cache(maxsize=None)
    def choose_cached(t: int, state: int, budget_left: int, q0: int, q1: int) -> int:
        weights = (q0 / TARGET_DEN, q1 / TARGET_DEN)

        @lru_cache(maxsize=None)
        def value(step: int, radio_state: int, remaining: int, depth: int) -> float:
            if step >= model.horizon or depth <= 0:
                return 0.0
            best = -math.inf
            for action in feasible_actions(remaining):
                probs = success_probabilities(model, step, radio_state, action)
                immediate = weights[0] * probs[0] + weights[1] * probs[1] - v_value * ACTION_COST[action]
                if step + 1 >= model.horizon or depth == 1:
                    continuation = 0.0
                else:
                    b_next = next_budget(model, step, remaining, action)
                    continuation = sum(
                        probability * value(step + 1, next_state, b_next, depth - 1)
                        for next_state, probability in enumerate(transition(model, radio_state))
                    )
                best = max(best, immediate + continuation)
            return best

        scored = []
        depth = min(lookahead, model.horizon - t)
        for action in feasible_actions(budget_left):
            probs = success_probabilities(model, t, state, action)
            immediate = weights[0] * probs[0] + weights[1] * probs[1] - v_value * ACTION_COST[action]
            if depth == 1:
                continuation = 0.0
            else:
                b_next = next_budget(model, t, budget_left, action)
                continuation = sum(
                    probability * value(t + 1, next_state, b_next, depth - 1)
                    for next_state, probability in enumerate(transition(model, state))
                )
            scored.append((immediate + continuation, action))
        return _choose_best(scored)

    return choose_cached


def evaluate_policy(model: Model, chooser: Callable, track_debt: bool) -> dict:
    initial = (1.0 - model.stationary_good, model.stationary_good)
    if track_debt:
        distribution: dict[tuple[int, int, int, int], float] = {
            (state, model.budget, 0, 0): initial[state] for state in (0, 1)
        }
    else:
        distribution = {(state, model.budget, 0, 0): initial[state] for state in (0, 1)}

    expected_cost = 0.0
    expected_service = [0.0, 0.0]
    max_mass_error = 0.0
    target_units = model.target_units

    for t in range(model.horizon):
        next_distribution: dict[tuple[int, int, int, int], float] = defaultdict(float)
        for (state, budget_left, q0, q1), mass in distribution.items():
            action = chooser(t, state, budget_left, q0, q1)
            if action not in feasible_actions(budget_left):
                raise AssertionError("policy selected infeasible action")
            probs = success_probabilities(model, t, state, action)
            expected_cost += mass * ACTION_COST[action]
            expected_service[0] += mass * probs[0]
            expected_service[1] += mass * probs[1]
            b_next = next_budget(model, t, budget_left, action)
            for y0 in (0, 1):
                py0 = probs[0] if y0 else 1.0 - probs[0]
                for y1 in (0, 1):
                    py1 = probs[1] if y1 else 1.0 - probs[1]
                    if track_debt:
                        nq0 = max(0, q0 + target_units[0] - TARGET_DEN * y0)
                        nq1 = max(0, q1 + target_units[1] - TARGET_DEN * y1)
                    else:
                        nq0 = nq1 = 0
                    for next_state, p_state in enumerate(transition(model, state)):
                        branch = mass * py0 * py1 * p_state
                        if branch > 1e-17:
                            next_distribution[(next_state, b_next, nq0, nq1)] += branch
        mass_sum = sum(next_distribution.values())
        max_mass_error = max(max_mass_error, abs(mass_sum - 1.0))
        distribution = dict(next_distribution)

    return {
        "expected_duplicate_bytes": expected_cost,
        "timely_rates": [v / model.horizon for v in expected_service],
        "final_state_count": len(distribution),
        "probability_mass_error": max_mass_error,
    }


def policy_family(model: Model) -> dict[str, list[dict]]:
    families: dict[str, list[dict]] = {"threshold": [], "vq_dpp": [], "vq_mpc": []}
    for threshold in THRESHOLDS:
        for control_weight in CONTROL_WEIGHTS:
            metrics = evaluate_policy(model, threshold_chooser(model, threshold, control_weight), False)
            families["threshold"].append({
                "parameter": {"threshold": threshold, "control_weight": control_weight}, **metrics
            })
    for v_value in V_VALUES:
        metrics = evaluate_policy(model, vq_dpp_chooser(model, v_value), True)
        families["vq_dpp"].append({"parameter": {"V": v_value}, **metrics})
        for lookahead in MPC_HORIZONS:
            metrics = evaluate_policy(model, vq_mpc_chooser(model, v_value, lookahead), True)
            families["vq_mpc"].append({
                "parameter": {"V": v_value, "lookahead": lookahead}, **metrics
            })
    return families


def best_feasible_mixture(candidates: list[dict], targets: tuple[float, float]) -> dict:
    if not candidates:
        return {"feasible": False, "message": "no candidates"}
    costs = np.asarray([row["expected_duplicate_bytes"] for row in candidates], dtype=float)
    rates = np.asarray([row["timely_rates"] for row in candidates], dtype=float).T
    result = linprog(costs, A_ub=-rates, b_ub=-np.asarray(targets),
                     A_eq=np.ones((1, len(candidates))), b_eq=np.ones(1),
                     bounds=(0.0, 1.0), method="highs")
    if not result.success:
        return {"feasible": False, "status": int(result.status), "message": result.message}
    weights = np.asarray(result.x)
    mixed_rates = rates @ weights
    components = [
        {"weight": float(weight), "parameter": candidates[i]["parameter"],
         "cost": float(costs[i]), "timely_rates": candidates[i]["timely_rates"]}
        for i, weight in enumerate(weights) if weight > 1e-8
    ]
    return {
        "feasible": True,
        "expected_duplicate_bytes": float(costs @ weights),
        "timely_rates": [float(v) for v in mixed_rates],
        "components": components,
        "solver_status": int(result.status),
    }


def evaluate_model(model: Model, label: str, include_candidates: bool = True) -> dict:
    started = time.perf_counter()
    optimum = solve_cmdp(model)
    families = policy_family(model)
    family_hulls = {
        name: best_feasible_mixture(rows, model.targets) for name, rows in families.items()
    }
    combined_rows = [
        {**row, "parameter": {"family": name, **row["parameter"]}}
        for name, rows in families.items() for row in rows
    ]
    combined = best_feasible_mixture(combined_rows, model.targets)
    output = {
        "label": label,
        "model": asdict(model),
        "optimum": optimum,
        "family_hulls": family_hulls,
        "combined_strong_hull": combined,
        "runtime_seconds": time.perf_counter() - started,
    }
    if include_candidates:
        output["candidates"] = families
    if optimum.get("feasible") and combined.get("feasible"):
        gap = combined["expected_duplicate_bytes"] - optimum["expected_duplicate_bytes"]
        output["strong_gap_bytes"] = gap
        output["strong_gap_relative"] = gap / optimum["expected_duplicate_bytes"] if optimum["expected_duplicate_bytes"] > 0 else None
    return output


def nondegenerate(result: dict) -> bool:
    optimum = result["optimum"]
    return bool(optimum.get("feasible") and 0.05 <= optimum["active_budget_fraction"] <= 0.95)


def passes_gap(result: dict) -> bool:
    return bool(
        nondegenerate(result)
        and result["combined_strong_hull"].get("feasible")
        and result.get("strong_gap_bytes", -math.inf) >= 0.1 - 1e-9
        and result.get("strong_gap_relative", -math.inf) >= 0.05 - 1e-9
    )


def summarize(main_results: list[dict], sensitivity: list[dict], ablations: list[dict]) -> dict:
    central = next(row for row in main_results if row["label"] == "p0.80_k0.80_b4")
    main_nondegenerate = [row for row in main_results if nondegenerate(row)]
    main_gap_pass = [row for row in main_nondegenerate if passes_gap(row)]
    no_window = next(row for row in ablations if row["label"] == "central_no_window")

    if central["optimum"].get("feasible") and no_window["optimum"].get("feasible"):
        window_value = no_window["optimum"]["expected_duplicate_bytes"] - central["optimum"]["expected_duplicate_bytes"]
        window_relative = window_value / central["optimum"]["expected_duplicate_bytes"]
    else:
        window_value = None
        window_relative = None
    window_gate = bool(
        window_value is not None
        and (window_value >= 0.1 - 1e-9 or window_relative >= 0.05 - 1e-9)
    )

    threshold = central["family_hulls"]["threshold"]
    vq_candidates = []
    for family in ("vq_dpp", "vq_mpc"):
        hull = central["family_hulls"][family]
        if hull.get("feasible"):
            vq_candidates.append((hull["expected_duplicate_bytes"], family))
    best_vq = min(vq_candidates) if vq_candidates else None
    if best_vq and threshold.get("feasible"):
        vq_value = threshold["expected_duplicate_bytes"] - best_vq[0]
        vq_gate = vq_value >= 0.1 - 1e-9
    elif best_vq and not threshold.get("feasible"):
        vq_value = None
        vq_gate = True
    else:
        vq_value = None
        vq_gate = False

    gate_1 = nondegenerate(central)
    gate_2 = len(main_nondegenerate) >= 6
    required_gap_count = math.ceil((2.0 / 3.0) * len(main_nondegenerate)) if main_nondegenerate else 999
    gate_3 = passes_gap(central) and len(main_gap_pass) >= required_gap_count
    gate_4 = window_gate
    gate_5 = vq_gate

    if not (gate_1 and gate_2):
        decision = "STOP_MODEL_VALUE"
    elif not gate_3:
        decision = "STOP_RL_ROUTE_STRONG_CONTROL_COVERS"
    elif not gate_4:
        decision = "STOP_TSN_WINDOW_CLAIM"
    elif not gate_5:
        decision = "STOP_VQ_CLAIM"
    else:
        decision = "E1_PASS_TO_E2"

    return {
        "decision": decision,
        "gates": {
            "central_nondegenerate": gate_1,
            "at_least_6_of_9_nondegenerate": gate_2,
            "stable_strong_baseline_residual": gate_3,
            "tsn_window_value": gate_4,
            "vq_minimum_role": gate_5,
        },
        "counts": {
            "main_total": len(main_results),
            "main_nondegenerate": len(main_nondegenerate),
            "main_gap_pass": len(main_gap_pass),
            "required_gap_pass": required_gap_count,
        },
        "central": {
            "optimum_duplicate_bytes": central["optimum"].get("expected_duplicate_bytes"),
            "optimum_timely_rates": central["optimum"].get("timely_rates"),
            "active_budget_fraction": central["optimum"].get("active_budget_fraction"),
            "combined_strong_duplicate_bytes": central["combined_strong_hull"].get("expected_duplicate_bytes"),
            "strong_gap_bytes": central.get("strong_gap_bytes"),
            "strong_gap_relative": central.get("strong_gap_relative"),
            "threshold_duplicate_bytes": threshold.get("expected_duplicate_bytes"),
            "best_vq_duplicate_bytes": best_vq[0] if best_vq else None,
            "best_vq_family": best_vq[1] if best_vq else None,
            "vq_value_bytes": vq_value,
            "no_window_optimum_duplicate_bytes": no_window["optimum"].get("expected_duplicate_bytes"),
            "window_value_bytes": window_value,
            "window_value_relative": window_relative,
        },
        "nondegenerate_labels": [row["label"] for row in main_nondegenerate],
        "gap_pass_labels": [row["label"] for row in main_gap_pass],
        "sensitivity_labels": [row["label"] for row in sensitivity],
        "ablation_labels": [row["label"] for row in ablations],
    }


def render_report(summary: dict, main_results: list[dict], sensitivity: list[dict], ablations: list[dict], runtime: float) -> str:
    c = summary["central"]
    def number(value: float | None, digits: int = 6) -> str:
        return "不可行/未定义" if value is None else f"{value:.{digits}f}"

    def percent(value: float | None, digits: int = 3) -> str:
        return "不可行/未定义" if value is None else f"{100 * value:.{digits}f}%"

    lines = [
        "# 候选 R2 E1 模型价值认证结果",
        "",
        "日期：2026-10-19  ",
        f"冻结判定：**{summary['decision']}**  ",
        "范围：冻结小模型的精确 CMDP 与强非学习基线比较；无 RL 训练，不代表真实部署。",
        "",
        "## 1. 主结论",
        "",
        f"五个升级门依次为：`{summary['gates']}`。",
        "",
        f"中心环境精确最优复制量为 **{number(c['optimum_duplicate_bytes'])}** 字节/12时隙，"
        f"联合强基线为 **{number(c['combined_strong_duplicate_bytes'])}**，差值 "
        f"**{number(c['strong_gap_bytes'])}**（{percent(c['strong_gap_relative'])}）。",
        f"精确策略及时率为 `{c['optimum_timely_rates']}`，使用冻结总预算的 "
        f"**{percent(c['active_budget_fraction'])}**。",
        "",
        f"中心环境无窗口消融的精确复制量为 **{number(c['no_window_optimum_duplicate_bytes'])}**，"
        f"相对完整模型的窗口价值为 **{number(c['window_value_bytes'])}** 字节。",
        f"最佳无VQ阈值混合为 `{c['threshold_duplicate_bytes']}`；最佳VQ家族 "
        f"`{c['best_vq_family']}` 为 `{c['best_vq_duplicate_bytes']}`，差值 `{c['vq_value_bytes']}`。",
        "",
        "## 2. 主网格",
        "",
        "|环境|精确复制量|强基线复制量|差值|相对差值|非退化|5%/0.1门|",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for row in main_results:
        opt = row["optimum"]
        strong = row["combined_strong_hull"]
        if opt.get("feasible") and strong.get("feasible"):
            lines.append(
                f"|{row['label']}|{opt['expected_duplicate_bytes']:.6f}|"
                f"{strong['expected_duplicate_bytes']:.6f}|{row['strong_gap_bytes']:.6f}|"
                f"{100*row['strong_gap_relative']:.3f}%|{nondegenerate(row)}|{passes_gap(row)}|"
            )
        else:
            lines.append(f"|{row['label']}|不可行|不可行|-|-|False|False|")
    lines += [
        "",
        "## 3. 敏感性与消融",
        "",
        "|环境|精确复制量|强基线复制量|强基线相对差值|",
        "|---|---:|---:|---:|",
    ]
    for row in sensitivity + ablations:
        opt = row["optimum"]
        strong = row["combined_strong_hull"]
        if opt.get("feasible") and strong.get("feasible"):
            lines.append(
                f"|{row['label']}|{opt['expected_duplicate_bytes']:.6f}|"
                f"{strong['expected_duplicate_bytes']:.6f}|{100*row['strong_gap_relative']:.3f}%|"
            )
        else:
            lines.append(f"|{row['label']}|不可行|不可行|-|")
    lines += [
        "",
        "## 4. 解释边界",
        "",
        "- 精确 CMDP 只证明冻结有限模型中的可达前沿；不能据此声称真实 5G-TSN、PDCP 或 N3/N9 部署收益。",
        "- 基线已允许参数网格策略的事前随机混合；正差值不能归因于整数动作或只挑单一参数。",
        "- 若判定停止，含义是当前 R2 模型没有为固定题目的 RL/VQ 主张保留足够空间，不是否定所有选择性冗余。",
        "- 若判定通过，只授权另立 E2 协议检验学习方法；不把精确最优差值直接归给 RL。",
        "",
        f"总运行时间：{runtime:.3f} 秒。详细策略、混合权重和数值残差见 `results.json`。",
        "",
    ]
    return "\n".join(lines)


def finalize_existing() -> dict:
    required = (OUT / "results.json", OUT / "decision.json", OUT / "review.json")
    if not all(path.exists() for path in required):
        raise FileNotFoundError("partial frozen outputs are incomplete")
    payload = json.loads((OUT / "results.json").read_text(encoding="utf-8"))
    summary = json.loads((OUT / "decision.json").read_text(encoding="utf-8"))
    review = json.loads((OUT / "review.json").read_text(encoding="utf-8"))
    main_results = payload["main_results"]
    sensitivity = payload["budget_sensitivity"]
    ablations = payload["ablations"]
    runtime = sum(row["runtime_seconds"] for row in main_results + sensitivity + ablations)
    (OUT / "REPORT.md").write_text(
        render_report(summary, main_results, sensitivity, ablations, runtime), encoding="utf-8"
    )
    repair = {
        "scientific_recomputation": False,
        "reason": "initial report formatter did not handle infeasible baseline/ablation fields",
        "preserved_files": {path.name: sha256(path) for path in required},
        "formal_decision_unchanged": summary["decision"],
    }
    (OUT / "execution_repair.json").write_text(json.dumps(repair, ensure_ascii=False, indent=2), encoding="utf-8")
    output_names = ["results.json", "decision.json", "review.json", "REPORT.md", "execution_repair.json"]
    if (OUT / "INTERPRETATION.md").exists():
        output_names.append("INTERPRETATION.md")
    manifest = {
        "schema": "thesis_candidate_r2_e1_model_value_v1_1_manifest",
        "new_training": False,
        "rl_updates": 0,
        "protocol_sha256": sha256(PROTOCOL),
        "script_sha256": sha256(Path(__file__)),
        "outputs": {name: sha256(OUT / name) for name in output_names},
        "summed_environment_runtime_seconds": runtime,
        "report_only_repair": True,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"finalized": True, "decision": summary["decision"], "output": str(OUT)}


def validate_outputs(all_results: list[dict]) -> dict:
    max_flow_residual = 0.0
    max_mass_error = 0.0
    checked_policies = 0
    for result in all_results:
        optimum = result["optimum"]
        if optimum.get("feasible"):
            max_flow_residual = max(max_flow_residual, optimum["flow_equality_max_abs_residual"])
            if min(optimum["constraint_slack_messages"]) < -1e-7:
                raise AssertionError("CMDP contract violation")
        for rows in result.get("candidates", {}).values():
            for row in rows:
                checked_policies += 1
                max_mass_error = max(max_mass_error, row["probability_mass_error"])
                if not (0 <= row["expected_duplicate_bytes"] <= (result["model"]["horizon"] / FRAME) * result["model"]["budget"] + 1e-8):
                    raise AssertionError("policy cost outside budget")
    if max_flow_residual > 1e-8 or max_mass_error > 1e-9:
        raise AssertionError("numerical validation failed")
    return {
        "passed": True,
        "checked_environments": len(all_results),
        "checked_policy_instances": checked_policies,
        "max_cmdp_flow_residual": max_flow_residual,
        "max_policy_probability_mass_error": max_mass_error,
    }


def run() -> dict:
    if OUT.exists():
        raise FileExistsError(f"frozen output already exists: {OUT}")
    started = time.perf_counter()
    main_results = []
    for persistence in (0.0, 0.8, 0.95):
        for kappa in (0.6, 0.8, 1.0):
            model = Model(persistence=persistence, kappa=kappa, budget=4)
            label = f"p{persistence:.2f}_k{kappa:.2f}_b4"
            main_results.append(evaluate_model(model, label))

    sensitivity = [
        evaluate_model(Model(persistence=0.8, kappa=0.8, budget=budget), f"central_budget_{budget}")
        for budget in (3, 5)
    ]
    central = Model()
    ablations = [
        evaluate_model(replace(central, window=False), "central_no_window"),
        evaluate_model(replace(central, persistence=0.0), "central_no_memory"),
        evaluate_model(replace(central, budget=8), "central_unlimited_budget"),
        evaluate_model(replace(central, targets=(0.82, 0.82)), "central_equal_contracts"),
    ]
    all_results = main_results + sensitivity + ablations
    review = validate_outputs(all_results)
    summary = summarize(main_results, sensitivity, ablations)
    runtime = time.perf_counter() - started

    OUT.mkdir(parents=True, exist_ok=False)
    results_payload = {
        "schema": "thesis_candidate_r2_e1_model_value_v1",
        "main_results": main_results,
        "budget_sensitivity": sensitivity,
        "ablations": ablations,
    }
    (OUT / "results.json").write_text(json.dumps(results_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "decision.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "review.json").write_text(json.dumps(review, ensure_ascii=False, indent=2), encoding="utf-8")
    report = render_report(summary, main_results, sensitivity, ablations, runtime)
    (OUT / "REPORT.md").write_text(report, encoding="utf-8")

    manifest = {
        "schema": "thesis_candidate_r2_e1_model_value_v1_manifest",
        "new_training": False,
        "rl_updates": 0,
        "protocol_sha256": sha256(PROTOCOL),
        "script_sha256": sha256(Path(__file__)),
        "outputs": {
            name: sha256(OUT / name) for name in ("results.json", "decision.json", "review.json", "REPORT.md")
        },
        "runtime_seconds": runtime,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"decision": summary["decision"], "runtime_seconds": runtime, "output": str(OUT)}


def self_test() -> None:
    for persistence in (0.0, 0.8, 0.95):
        model = Model(persistence=persistence)
        p_bg = transition(model, 0)[1]
        p_gg = transition(model, 1)[1]
        stationary = (1.0 - model.stationary_good) * p_bg + model.stationary_good * p_gg
        assert abs(stationary - model.stationary_good) < 1e-12
    base = Model()
    smooth = replace(base, window=False)
    for state in (0, 1):
        for action in (0, 1, 2):
            phased = np.mean([success_probabilities(base, t, state, action) for t in range(FRAME)], axis=0)
            averaged = success_probabilities(smooth, 0, state, action)
            assert np.max(np.abs(phased - averaged)) < 1e-12
    tiny = base
    optimum = solve_cmdp(tiny)
    assert optimum.get("feasible")
    metrics = evaluate_policy(tiny, threshold_chooser(tiny, 0.05, 1.0), False)
    assert metrics["probability_mass_error"] < 1e-12
    print(json.dumps({"self_test": "passed", "tiny_optimum": optimum}, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--finalize-existing", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    elif args.finalize_existing:
        print(json.dumps(finalize_existing(), ensure_ascii=False), flush=True)
    else:
        print(json.dumps(run(), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
