from __future__ import annotations

import argparse
import functools
import hashlib
import itertools
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "r20_6g_tsn/docs/THESIS_CANDIDATE_R4_COMPUTE_BUDGET_E0_E1A_PROTOCOL_20261020.md"
OUT = ROOT / "r20_6g_tsn/artifacts/thesis_candidate_r4_compute_budget_e1a_v1"
SEED = 20261020
PRICE = 0.1
KAPPA = 0.8
FRAME = 4
PRESSURE_MARKER_US = 125.0
RATIO_GATE = 5.0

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


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def costs_for(n: int) -> tuple[int, ...]:
    return tuple(1 if i < n // 2 else 2 for i in range(n))


def scale_limits(n: int) -> tuple[int, int]:
    if n % 4:
        raise ValueError("registered scales must be divisible by four")
    return 5 * n // 2, 3 * n // 4


def phase_name(phase_index: int) -> str:
    return "wide" if phase_index % FRAME < 2 else "tight"


def timely_probability(flow: int, n: int, radio: int, phase: str, duplicated: bool) -> float:
    flow_class = 0 if flow < n // 2 else 1
    p0, p1 = PROBABILITY_TABLE[(flow_class, radio, phase)]
    return p0 + KAPPA * (1.0 - p0) * p1 if duplicated else p0


def score_vector(
    n: int,
    q: np.ndarray,
    phase_index: int,
    costs: tuple[int, ...],
    radio: int | None = None,
    p_good: float | None = None,
) -> np.ndarray:
    if (radio is None) == (p_good is None):
        raise ValueError("give exactly one of radio or p_good")
    scores = np.zeros(n, dtype=float)
    for i in range(n):
        if radio is not None:
            gain = timely_probability(i, n, radio, phase_name(phase_index), True) - timely_probability(
                i, n, radio, phase_name(phase_index), False
            )
        else:
            assert p_good is not None
            gain = 0.0
            for next_radio, probability in ((0, 1.0 - p_good), (1, p_good)):
                gain += probability * (
                    timely_probability(i, n, next_radio, phase_name(phase_index), True)
                    - timely_probability(i, n, next_radio, phase_name(phase_index), False)
                )
        scores[i] = q[i] * gain - PRICE * costs[i]
    return scores


@functools.lru_cache(maxsize=None)
def exhaustive_actions(n: int, budget: int, slot_cap: int) -> tuple[tuple[int, ...], ...]:
    costs = costs_for(n)
    actions: list[tuple[int, ...]] = []
    for mask in range(1 << n):
        action = tuple(i for i in range(n) if mask & (1 << i))
        cost = sum(costs[i] for i in action)
        if cost <= budget and cost <= slot_cap:
            actions.append(action)
    return tuple(actions)


def action_cost(action: tuple[int, ...], costs: tuple[int, ...]) -> int:
    return sum(costs[i] for i in action)


def exhaustive_plan(
    q: np.ndarray, phase_index: int, radio: int, p_good: float, budget: int, slot_cap: int
) -> tuple[tuple[int, ...], float]:
    n = len(q)
    costs = costs_for(n)
    depth = FRAME - phase_index
    score_steps = [score_vector(n, q, phase_index, costs, radio=radio)]
    score_steps.extend(
        score_vector(n, q, phase_index + step, costs, p_good=p_good) for step in range(1, depth)
    )

    @functools.lru_cache(maxsize=None)
    def value(step: int, remaining: int) -> float:
        if step >= depth:
            return 0.0
        best = -math.inf
        for action in exhaustive_actions(n, remaining, slot_cap):
            cost = action_cost(action, costs)
            candidate = float(sum(score_steps[step][i] for i in action)) + value(step + 1, remaining - cost)
            best = max(best, candidate)
        return best

    candidates: list[tuple[float, int, tuple[int, ...]]] = []
    for action in exhaustive_actions(n, budget, slot_cap):
        cost = action_cost(action, costs)
        total = float(sum(score_steps[0][i] for i in action)) + value(1, budget - cost)
        candidates.append((total, -cost, action))
    total, _, action = max(candidates)
    return action, total


def per_slot_exact_options(scores: np.ndarray, costs: tuple[int, ...], max_cost: int) -> dict[int, tuple[float, tuple[int, ...]]]:
    # Exact 0/1 knapsack by cost. Tuple comparison reproduces the frozen
    # exhaustive planner's deterministic preference for the lexicographically
    # larger action when value and cost tie.
    dp: dict[int, tuple[float, tuple[int, ...]]] = {0: (0.0, ())}
    for flow, item_cost in enumerate(costs):
        nxt = dict(dp)
        for used, (value, action) in dp.items():
            new_cost = used + item_cost
            if new_cost > max_cost:
                continue
            candidate = (value + float(scores[flow]), action + (flow,))
            incumbent = nxt.get(new_cost)
            if incumbent is None or candidate > incumbent:
                nxt[new_cost] = candidate
        dp = nxt
    return dp


def optimized_plan(
    q: np.ndarray, phase_index: int, radio: int, p_good: float, budget: int, slot_cap: int
) -> tuple[tuple[int, ...], float]:
    n = len(q)
    costs = costs_for(n)
    depth = FRAME - phase_index
    score_steps = [score_vector(n, q, phase_index, costs, radio=radio)]
    score_steps.extend(
        score_vector(n, q, phase_index + step, costs, p_good=p_good) for step in range(1, depth)
    )
    options = [per_slot_exact_options(scores, costs, min(slot_cap, budget)) for scores in score_steps]

    continuation = np.zeros(budget + 1, dtype=float)
    for step in range(depth - 1, 0, -1):
        updated = np.full(budget + 1, -math.inf, dtype=float)
        for remaining in range(budget + 1):
            updated[remaining] = max(
                value + continuation[remaining - used]
                for used, (value, _) in options[step].items()
                if used <= remaining
            )
        continuation = updated

    candidates: list[tuple[float, int, tuple[int, ...]]] = []
    for used, (value, action) in options[0].items():
        if used <= budget:
            candidates.append((value + continuation[budget - used], -used, action))
    total, _, action = max(candidates)
    return action, float(total)


def dpp_action(q: np.ndarray, phase_index: int, radio: int, budget: int, slot_cap: int) -> tuple[int, ...]:
    n = len(q)
    costs = costs_for(n)
    scores = score_vector(n, q, phase_index, costs, radio=radio)
    options = per_slot_exact_options(scores, costs, min(slot_cap, budget))
    return max((value, -used, action) for used, (value, action) in options.items() if used <= budget)[2]


def make_states(n: int, count: int, seed_offset: int) -> list[dict]:
    rng = np.random.default_rng(SEED + seed_offset)
    frame_budget, slot_cap = scale_limits(n)
    states = []
    for index in range(count):
        phase_index = index % FRAME
        radio = (index // FRAME) % 2
        if index % 12 == 0:
            q = np.full(n, 4.0 + (index % 5), dtype=float)
        else:
            q = rng.gamma(shape=2.0, scale=3.0, size=n)
        nominal_used = int(round(phase_index * 0.55 * slot_cap))
        budget_candidates = (
            frame_budget - nominal_used,
            max(0, frame_budget - phase_index * slot_cap),
            min(frame_budget, slot_cap + (index % (slot_cap + 1))),
        )
        budget = max(0, budget_candidates[(index // 8) % len(budget_candidates)])
        p_good = float(rng.uniform(0.2, 0.85))
        states.append(
            {
                "phase_index": phase_index,
                "radio": radio,
                "p_good": p_good,
                "budget": budget,
                "slot_cap": slot_cap,
                "q": q,
            }
        )
    return states


def equivalence_audit() -> dict:
    rows = []
    mismatch_examples = []
    for n, count in ((4, 64), (8, 32), (12, 8)):
        states = make_states(n, count, 100 * n)
        action_mismatches = 0
        objective_mismatches = 0
        max_error = 0.0
        elapsed = 0.0
        for index, state in enumerate(states):
            started = time.perf_counter_ns()
            action_old, value_old = exhaustive_plan(**state)
            elapsed += (time.perf_counter_ns() - started) / 1e9
            action_new, value_new = optimized_plan(**state)
            error = abs(value_old - value_new)
            max_error = max(max_error, error)
            if action_old != action_new:
                action_mismatches += 1
            if error > 1e-9:
                objective_mismatches += 1
            if (action_old != action_new or error > 1e-9) and len(mismatch_examples) < 5:
                mismatch_examples.append(
                    {
                        "n": n,
                        "index": index,
                        "old_action": list(action_old),
                        "new_action": list(action_new),
                        "old_value": value_old,
                        "new_value": value_new,
                    }
                )
        rows.append(
            {
                "n_flows": n,
                "states": count,
                "action_mismatches": action_mismatches,
                "objective_mismatches": objective_mismatches,
                "max_abs_objective_error": max_error,
                "exhaustive_wall_seconds": elapsed,
            }
        )
    passed = all(r["action_mismatches"] == 0 and r["objective_mismatches"] == 0 for r in rows)
    return {"passed": passed, "rows": rows, "mismatch_examples": mismatch_examples}


def count_legal_actions(n: int, slot_cap: int) -> int:
    costs = costs_for(n)
    counts = [0] * (slot_cap + 1)
    counts[0] = 1
    for item_cost in costs:
        for used in range(slot_cap, item_cost - 1, -1):
            counts[used] += counts[used - item_cost]
    return sum(counts)


def quantiles_us(samples_ns: list[int]) -> dict:
    values = np.asarray(samples_ns, dtype=float) / 1000.0
    return {
        "count": len(samples_ns),
        "median_us": float(np.median(values)),
        "p95_us": float(np.quantile(values, 0.95)),
        "max_us": float(np.max(values)),
    }


def timing_profile() -> dict:
    rows = []
    for n in (4, 8, 12, 16, 24, 32):
        states = make_states(n, 128, 1000 + n)
        for state in states[:16]:
            dpp_action(state["q"], state["phase_index"], state["radio"], state["budget"], state["slot_cap"])
            optimized_plan(**state)
        dpp_samples: list[int] = []
        exact_samples: list[int] = []
        for state in states:
            started = time.perf_counter_ns()
            dpp_action(state["q"], state["phase_index"], state["radio"], state["budget"], state["slot_cap"])
            dpp_samples.append(time.perf_counter_ns() - started)
            started = time.perf_counter_ns()
            optimized_plan(**state)
            exact_samples.append(time.perf_counter_ns() - started)
        _, slot_cap = scale_limits(n)
        dpp = quantiles_us(dpp_samples)
        exact = quantiles_us(exact_samples)
        rows.append(
            {
                "n_flows": n,
                "legal_action_count": count_legal_actions(n, slot_cap),
                "vq_dpp": dpp,
                "optimized_exact": exact,
                "p95_ratio_exact_to_dpp": exact["p95_us"] / dpp["p95_us"],
            }
        )
    row12 = next(r for r in rows if r["n_flows"] == 12)
    passed = bool(
        row12["optimized_exact"]["p95_us"] > PRESSURE_MARKER_US
        and row12["p95_ratio_exact_to_dpp"] >= RATIO_GATE
    )
    return {
        "passed": passed,
        "pressure_marker_us": PRESSURE_MARKER_US,
        "ratio_gate": RATIO_GATE,
        "rows": rows,
        "boundary": "125 us is a legacy implementation pressure marker, not an externally validated R4 decision deadline",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.time()

    equivalence = equivalence_audit()
    timing = timing_profile() if equivalence["passed"] else None
    g_equivalence = equivalence["passed"]
    g_compute_gap = bool(timing and timing["passed"])
    if not g_equivalence:
        decision = "STOP_OPTIMIZED_SOLVER_INVALID"
    elif not g_compute_gap:
        decision = "STOP_ENUMERATION_ARTIFACT_OR_CHEAP_EXACT"
    else:
        decision = "E1A_PASS_TO_INDEPENDENT_SCALE_MODEL"

    results = {
        "schema": "thesis-candidate-r4-compute-budget-e1a-v1",
        "seed": SEED,
        "frozen_parameters": {
            "price": PRICE,
            "frame": FRAME,
            "pressure_marker_us": PRESSURE_MARKER_US,
            "ratio_gate": RATIO_GATE,
        },
        "equivalence": equivalence,
        "timing": timing,
        "gates": {"G_equivalence": g_equivalence, "G_compute_gap": g_compute_gap},
        "decision": decision,
        "runtime_seconds": time.time() - started,
    }
    (out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    decision_payload = {
        "decision": decision,
        "gates": results["gates"],
        "n12_timing": None if timing is None else next(r for r in timing["rows"] if r["n_flows"] == 12),
        "authorization": "E1-A only; no E1-B or training",
    }
    (out / "decision.json").write_text(json.dumps(decision_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# 候选 R4 E1-A 求解器伪影审计结果",
        "",
        f"自动判定：**{decision}**",
        "",
        "## 等价性",
        "",
        "|流数|状态数|首动作不一致|目标不一致|最大绝对误差|穷举墙钟秒|",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in equivalence["rows"]:
        lines.append(
            f"|{row['n_flows']}|{row['states']}|{row['action_mismatches']}|{row['objective_mismatches']}|"
            f"{row['max_abs_objective_error']:.3e}|{row['exhaustive_wall_seconds']:.6f}|"
        )
    if timing is not None:
        lines += [
            "",
            "## 同进程计时",
            "",
            "|流数|合法动作数|DPP P95 us|优化精确 P95 us|P95倍数|",
            "|---:|---:|---:|---:|---:|",
        ]
        for row in timing["rows"]:
            lines.append(
                f"|{row['n_flows']}|{row['legal_action_count']}|{row['vq_dpp']['p95_us']:.3f}|"
                f"{row['optimized_exact']['p95_us']:.3f}|{row['p95_ratio_exact_to_dpp']:.3f}|"
            )
    lines += [
        "",
        "## 解释边界",
        "",
        "本轮只审计R3加性短规划的算法复杂度。125微秒只是既有CQF周期的压力标记，不是已认证部署时限；机械流复制不是业务模型。无论结果如何，本轮都不证明RL性能、推理优势或B层贡献。",
        "",
    ]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")

    script_path = Path(__file__).resolve()
    manifest = {
        "protocol": {"path": str(PROTOCOL.relative_to(ROOT)), "sha256": sha256(PROTOCOL)},
        "script": {"path": str(script_path.relative_to(ROOT)), "sha256": sha256(script_path)},
        "outputs": {},
    }
    for name in ("results.json", "decision.json", "REPORT.md"):
        manifest["outputs"][name] = sha256(out / name)
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"decision": decision, "runtime_seconds": results["runtime_seconds"], "output": str(out)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
