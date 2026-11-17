from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import statistics
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from scipy.optimize import linprog


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "r20_6g_tsn/docs/THESIS_CANDIDATE_R3_E0_E1_LONG_RUNNING_ADMISSION_V1_PROTOCOL_20261019.md"
OUT = ROOT / "r20_6g_tsn/artifacts/thesis_candidate_r3_e0_e1_long_running_v1"

FRAME = 4
FRAME_BUDGET = 8
SLOT_CAP = 3
KAPPA = 0.8
FLOW_NAMES = ("C0", "C1", "M0", "M1")
FLOW_CLASSES = (0, 0, 1, 1)
FLOW_COSTS = (1, 1, 2, 2)
TARGETS = np.asarray((0.88, 0.88, 0.76, 0.76), dtype=float)
DEV_SEEDS = tuple(range(1100, 1108))
EVAL_SEEDS = tuple(range(2100, 2116))
HORIZON = 4000
WARMUP = 400
FEAS_TOL = 0.005

# R2 timely probability table: (class, public radio G=1/B=0, phase) -> (primary, secondary)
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

MODE_TRANSITION = np.asarray(((0.996, 0.004), (0.012, 0.988)), dtype=float)
GOOD_EMISSION = np.asarray((0.82, 0.28), dtype=float)  # normal, degraded
PRICE_GRID = (0.0, 0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.8)
STATIC_CLASS_WEIGHTS = ((0.5, 1.0), (1.0, 1.0), (2.0, 1.0), (4.0, 1.0))
EWMA_ALPHAS = (0.05, 0.1, 0.2)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def phase(t: int) -> str:
    return "wide" if t % FRAME < 2 else "tight"


def timely_probability(flow: int, radio: int, phase_name: str, duplicated: bool) -> float:
    p0, p1 = PROBABILITY_TABLE[(FLOW_CLASSES[flow], radio, phase_name)]
    return p0 + KAPPA * (1.0 - p0) * p1 if duplicated else p0


@lru_cache(maxsize=None)
def actions_for(n_flows: int, budget_left: int, slot_cap: int = SLOT_CAP) -> tuple[tuple[int, ...], ...]:
    costs = tuple(1 if i < n_flows // 2 else 2 for i in range(n_flows))
    actions = []
    for mask in range(1 << n_flows):
        subset = tuple(i for i in range(n_flows) if mask & (1 << i))
        cost = sum(costs[i] for i in subset)
        if cost <= budget_left and cost <= slot_cap:
            actions.append(subset)
    return tuple(actions)


def action_cost(action: Iterable[int], costs: tuple[int, ...] = FLOW_COSTS) -> int:
    return sum(costs[i] for i in action)


def marginal_gains(t: int, radio: int) -> np.ndarray:
    ph = phase(t)
    return np.asarray([
        timely_probability(i, radio, ph, True) - timely_probability(i, radio, ph, False)
        for i in range(len(FLOW_NAMES))
    ])


@dataclass(frozen=True)
class Tape:
    seed: int
    mode: np.ndarray
    radio: np.ndarray
    primary_u: np.ndarray
    secondary_u: np.ndarray
    complement_u: np.ndarray


def make_tape(seed: int, horizon: int = HORIZON) -> Tape:
    rng = np.random.default_rng(seed)
    mode = np.zeros(horizon, dtype=np.int8)
    radio = np.zeros(horizon, dtype=np.int8)
    mode[0] = int(rng.random() < 0.25)
    radio[0] = int(rng.random() < GOOD_EMISSION[mode[0]])
    for t in range(1, horizon):
        mode[t] = int(rng.random() >= MODE_TRANSITION[mode[t - 1], 0])
        radio[t] = int(rng.random() < GOOD_EMISSION[mode[t]])
    shape = (horizon, len(FLOW_NAMES))
    return Tape(seed, mode, radio, rng.random(shape), rng.random(shape), rng.random(shape))


def bayes_update(prior_degraded: float, radio: int) -> float:
    predicted = (1.0 - prior_degraded) * MODE_TRANSITION[0, 1] + prior_degraded * MODE_TRANSITION[1, 1]
    like_d = GOOD_EMISSION[1] if radio else 1.0 - GOOD_EMISSION[1]
    like_n = GOOD_EMISSION[0] if radio else 1.0 - GOOD_EMISSION[0]
    denom = predicted * like_d + (1.0 - predicted) * like_n
    return float(predicted * like_d / denom)


def next_good_from_belief(p_degraded: float) -> float:
    next_d = (1.0 - p_degraded) * MODE_TRANSITION[0, 1] + p_degraded * MODE_TRANSITION[1, 1]
    return float((1.0 - next_d) * GOOD_EMISSION[0] + next_d * GOOD_EMISSION[1])


def choose_subset(scores: np.ndarray, budget_left: int) -> tuple[int, ...]:
    best: tuple[int, ...] = ()
    best_score = 0.0
    for action in actions_for(len(FLOW_NAMES), budget_left):
        score = float(sum(scores[i] for i in action))
        cost = action_cost(action)
        best_cost = action_cost(best)
        if score > best_score + 1e-12 or (
            abs(score - best_score) <= 1e-12 and (cost < best_cost or (cost == best_cost and action < best))
        ):
            best, best_score = action, score
    return best


class Policy:
    name = "base"

    def reset(self) -> None:
        pass

    def observe_radio(self, radio: int) -> None:
        pass

    def choose(self, t: int, radio: int, budget_left: int, q: np.ndarray) -> tuple[int, ...]:
        raise NotImplementedError


class StaticPolicy(Policy):
    name = "static"

    def __init__(self, price: float, weights: tuple[float, float]):
        self.price = price
        self.weights = weights

    def choose(self, t: int, radio: int, budget_left: int, q: np.ndarray) -> tuple[int, ...]:
        gains = marginal_gains(t, radio)
        scores = np.asarray([
            self.weights[FLOW_CLASSES[i]] * gains[i] - self.price * FLOW_COSTS[i]
            for i in range(len(FLOW_NAMES))
        ])
        return choose_subset(scores, budget_left)


class VQDPPPolicy(Policy):
    name = "vq_dpp"

    def __init__(self, price: float):
        self.price = price

    def choose(self, t: int, radio: int, budget_left: int, q: np.ndarray) -> tuple[int, ...]:
        gains = marginal_gains(t, radio)
        scores = q * gains - self.price * np.asarray(FLOW_COSTS)
        return choose_subset(scores, budget_left)


class MPCPolicy(Policy):
    def __init__(self, price: float, estimator: str, alpha: float | None = None):
        self.price = price
        self.estimator = estimator
        self.alpha = alpha
        self.name = f"{estimator}_vq_mpc"
        self.reset()

    def reset(self) -> None:
        self.p_degraded = 0.25
        self.good_ewma = 0.675

    def observe_radio(self, radio: int) -> None:
        if self.estimator == "bayes":
            self.p_degraded = bayes_update(self.p_degraded, radio)
        else:
            assert self.alpha is not None
            self.good_ewma = (1.0 - self.alpha) * self.good_ewma + self.alpha * radio

    def _next_good(self) -> float:
        return next_good_from_belief(self.p_degraded) if self.estimator == "bayes" else self.good_ewma

    def choose(self, t: int, radio: int, budget_left: int, q: np.ndarray) -> tuple[int, ...]:
        depth = FRAME - (t % FRAME)
        weights = np.asarray(q, dtype=float)
        p_good0 = self._next_good()

        @lru_cache(maxsize=None)
        def value(step: int, budget: int, p_good_key: int) -> float:
            if step >= depth:
                return 0.0
            p_good = p_good_key / 10000.0
            abs_t = t + step
            best = -math.inf
            for action in actions_for(len(FLOW_NAMES), budget):
                cost = action_cost(action)
                immediate = 0.0
                for next_radio, pr in ((0, 1.0 - p_good), (1, p_good)):
                    probs = [timely_probability(i, next_radio, phase(abs_t), i in action) for i in range(len(FLOW_NAMES))]
                    immediate += pr * float(weights @ np.asarray(probs))
                immediate -= self.price * cost
                if step + 1 < depth:
                    # EWMA is intentionally a simple constant forecast. Bayes reference uses
                    # a mean posterior forecast; exact observation branching is reserved for E2.
                    continuation = value(step + 1, budget - cost, p_good_key)
                else:
                    continuation = 0.0
                best = max(best, immediate + continuation)
            return best

        candidates = []
        gains_now = marginal_gains(t, radio)
        for action in actions_for(len(FLOW_NAMES), budget_left):
            cost = action_cost(action)
            immediate = float(sum(weights[i] * gains_now[i] for i in action)) - self.price * cost
            continuation = 0.0 if depth == 1 else value(1, budget_left - cost, int(round(p_good0 * 10000)))
            candidates.append((immediate + continuation, -cost, action))
        return max(candidates)[2]


def simulate(tape: Tape, factory: Callable[[], Policy]) -> dict:
    policy = factory()
    policy.reset()
    q = np.zeros(len(FLOW_NAMES), dtype=float)
    delivered = np.zeros(len(FLOW_NAMES), dtype=float)
    cost = 0.0
    budget = FRAME_BUDGET
    positive_debt_decisions = 0
    action_counts: dict[str, int] = {}
    decision_ns = []
    for t in range(HORIZON):
        if t % FRAME == 0:
            budget = FRAME_BUDGET
        radio = int(tape.radio[t])
        policy.observe_radio(radio)
        start = time.perf_counter_ns()
        action = policy.choose(t, radio, budget, q.copy())
        decision_ns.append(time.perf_counter_ns() - start)
        if t >= WARMUP and np.any(q > 1e-12):
            positive_debt_decisions += 1
        key = ",".join(FLOW_NAMES[i] for i in action) or "none"
        action_counts[key] = action_counts.get(key, 0) + 1
        budget -= action_cost(action)
        cost += action_cost(action)
        y = np.zeros(len(FLOW_NAMES), dtype=float)
        ph = phase(t)
        for i in range(len(FLOW_NAMES)):
            p0, p1 = PROBABILITY_TABLE[(FLOW_CLASSES[i], radio, ph)]
            primary = tape.primary_u[t, i] < p0
            extra = i in action and tape.complement_u[t, i] < KAPPA and tape.secondary_u[t, i] < p1
            y[i] = float(primary or extra)
        delivered += y
        q = np.maximum(0.0, q + TARGETS - y)
    rates = delivered / HORIZON
    return {
        "seed": tape.seed,
        "rates": rates.tolist(),
        "margins": (rates - TARGETS).tolist(),
        "common_margin": float(np.min(rates - TARGETS)),
        "bytes_per_slot": cost / HORIZON,
        "budget_fraction": cost / ((HORIZON / FRAME) * FRAME_BUDGET),
        "final_q": q.tolist(),
        "positive_debt_fraction_after_warmup": positive_debt_decisions / (HORIZON - WARMUP),
        "median_decision_us": statistics.median(decision_ns) / 1000.0,
        "p95_decision_us": float(np.quantile(np.asarray(decision_ns), 0.95) / 1000.0),
        "action_counts": action_counts,
    }


def aggregate(rows: list[dict]) -> dict:
    rates = np.asarray([r["rates"] for r in rows], dtype=float)
    costs = np.asarray([r["bytes_per_slot"] for r in rows], dtype=float)
    margins = rates - TARGETS[None, :]
    common_mean_margin = float(np.min(np.mean(rates, axis=0) - TARGETS))
    seed_common = np.min(margins, axis=1)
    feasible = bool(common_mean_margin >= -FEAS_TOL and float(np.quantile(seed_common, 0.1)) >= -0.015)
    return {
        "feasible": feasible,
        "mean_rates": np.mean(rates, axis=0).tolist(),
        "mean_common_margin": common_mean_margin,
        "p10_seed_common_margin": float(np.quantile(seed_common, 0.1)),
        "mean_bytes_per_slot": float(np.mean(costs)),
        "std_bytes_per_slot": float(np.std(costs, ddof=1)),
        "mean_budget_fraction": float(np.mean([r["budget_fraction"] for r in rows])),
        "mean_positive_debt_fraction_after_warmup": float(np.mean([r["positive_debt_fraction_after_warmup"] for r in rows])),
        "median_decision_us": float(np.median([r["median_decision_us"] for r in rows])),
        "p95_decision_us_across_tapes": float(np.quantile([r["p95_decision_us"] for r in rows], 0.95)),
    }


def rank_key(summary: dict) -> tuple[float, float, float]:
    return (
        0.0 if summary["feasible"] else 1.0,
        summary["mean_bytes_per_slot"] if summary["feasible"] else -summary["mean_common_margin"],
        summary["mean_bytes_per_slot"],
    )


def tune_family(name: str, configs: list[tuple[dict, Callable[[], Policy]]], tapes: list[Tape]) -> dict:
    candidates = []
    for config, factory in configs:
        rows = [simulate(tape, factory) for tape in tapes]
        candidates.append({"config": config, "summary": aggregate(rows)})
    best = min(candidates, key=lambda c: rank_key(c["summary"]))
    return {"family": name, "selected": best, "candidates": candidates}


def selected_factory(family: str, config: dict) -> Callable[[], Policy]:
    if family == "static":
        return lambda: StaticPolicy(config["price"], tuple(config["weights"]))
    if family == "vq_dpp":
        return lambda: VQDPPPolicy(config["price"])
    if family == "ewma_vq_mpc":
        return lambda: MPCPolicy(config["price"], "ewma", config["alpha"])
    if family == "bayes_vq_mpc":
        return lambda: MPCPolicy(config["price"], "bayes")
    raise ValueError(family)


def solve_full_mode_cmdp() -> dict:
    states = [(ph, mode, radio, budget) for ph in range(FRAME) for mode in (0, 1) for radio in (0, 1) for budget in range(FRAME_BUDGET + 1)]
    state_index = {s: i for i, s in enumerate(states)}
    variables = []
    for s in states:
        ph, mode, radio, budget = s
        for action in actions_for(len(FLOW_NAMES), budget):
            variables.append((s, action))
    n_s, n_x = len(states), len(variables)
    a_eq = np.zeros((n_s + 1, n_x), dtype=float)
    b_eq = np.zeros(n_s + 1, dtype=float)
    b_eq[-1] = 1.0
    costs = np.zeros(n_x, dtype=float)
    services = np.zeros((len(FLOW_NAMES), n_x), dtype=float)
    for j, (s, action) in enumerate(variables):
        ph, mode, radio, budget = s
        a_eq[state_index[s], j] += 1.0
        a_eq[-1, j] = 1.0
        costs[j] = action_cost(action)
        for i in range(len(FLOW_NAMES)):
            services[i, j] = timely_probability(i, radio, "wide" if ph < 2 else "tight", i in action)
        next_ph = (ph + 1) % FRAME
        next_budget = FRAME_BUDGET if next_ph == 0 else budget - action_cost(action)
        for next_mode in (0, 1):
            pm = MODE_TRANSITION[mode, next_mode]
            for next_radio in (0, 1):
                pr = GOOD_EMISSION[next_mode] if next_radio else 1.0 - GOOD_EMISSION[next_mode]
                ns = (next_ph, next_mode, next_radio, next_budget)
                a_eq[state_index[ns], j] -= pm * pr
    result = linprog(costs, A_ub=-services, b_ub=-TARGETS, A_eq=a_eq, b_eq=b_eq, bounds=(0.0, None), method="highs")
    if not result.success:
        return {"feasible": False, "status": int(result.status), "message": result.message}
    x = np.asarray(result.x)
    rates = services @ x
    return {
        "feasible": True,
        "bytes_per_slot": float(costs @ x),
        "rates": rates.tolist(),
        "margins": (rates - TARGETS).tolist(),
        "budget_fraction": float((costs @ x) / (FRAME_BUDGET / FRAME)),
        "flow_residual": float(np.max(np.abs(a_eq @ x - b_eq))),
        "variables": n_x,
        "states": n_s,
        "solver_status": int(result.status),
    }


def profile_scale() -> dict:
    rows = []
    for n_flows in (4, 8, 12):
        budget = 2 * n_flows
        slot_cap = max(3, int(round(0.75 * n_flows)))
        acts = actions_for(n_flows, budget, slot_cap)
        costs = tuple(1 if i < n_flows // 2 else 2 for i in range(n_flows))
        scores = np.linspace(0.01, 0.2, n_flows)
        samples = []
        for _ in range(30):
            start = time.perf_counter_ns()
            # Four-step exhaustive resource recursion with deterministic continuation;
            # this profiles enumeration cost only, not a deployment solver claim.
            layer = {budget: 0.0}
            for _depth in range(4):
                nxt: dict[int, float] = {}
                for rem, val in layer.items():
                    for action in acts:
                        c = sum(costs[i] for i in action)
                        if c <= rem:
                            nv = val + sum(scores[i] for i in action)
                            nxt[rem - c] = max(nxt.get(rem - c, -math.inf), nv)
                layer = nxt
            samples.append((time.perf_counter_ns() - start) / 1000.0)
        rows.append({"n_flows": n_flows, "action_count": len(acts), "median_four_step_us": statistics.median(samples)})
    ratio = rows[-1]["median_four_step_us"] / rows[0]["median_four_step_us"]
    return {"rows": rows, "ratio_12_to_4": ratio}


def family_configs() -> dict[str, list[tuple[dict, Callable[[], Policy]]]]:
    static = []
    for price, weights in itertools.product(PRICE_GRID, STATIC_CLASS_WEIGHTS):
        config = {"price": price, "weights": list(weights)}
        static.append((config, lambda p=price, w=weights: StaticPolicy(p, w)))
    vq = [({"price": p}, lambda p=p: VQDPPPolicy(p)) for p in PRICE_GRID]
    ewma = []
    for price, alpha in itertools.product(PRICE_GRID, EWMA_ALPHAS):
        config = {"price": price, "alpha": alpha}
        ewma.append((config, lambda p=price, a=alpha: MPCPolicy(p, "ewma", a)))
    bayes = [({"price": p}, lambda p=p: MPCPolicy(p, "bayes")) for p in PRICE_GRID]
    return {"static": static, "vq_dpp": vq, "ewma_vq_mpc": ewma, "bayes_vq_mpc": bayes}


def improvement(reference: dict, candidate: dict) -> dict:
    if candidate["feasible"] and not reference["feasible"]:
        return {"restores_feasibility": True, "absolute": None, "relative": None}
    if candidate["feasible"] and reference["feasible"]:
        absolute = reference["mean_bytes_per_slot"] - candidate["mean_bytes_per_slot"]
        relative = absolute / reference["mean_bytes_per_slot"] if reference["mean_bytes_per_slot"] else 0.0
        return {"restores_feasibility": False, "absolute": absolute, "relative": relative}
    return {"restores_feasibility": False, "absolute": None, "relative": None}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.time()

    oracle = solve_full_mode_cmdp()
    dev_tapes = [make_tape(seed) for seed in DEV_SEEDS]
    eval_tapes = [make_tape(seed) for seed in EVAL_SEEDS]
    tuning = {}
    evaluation = {}
    for family, configs in family_configs().items():
        tuning[family] = tune_family(family, configs, dev_tapes)
        chosen = tuning[family]["selected"]["config"]
        factory = selected_factory(family, chosen)
        rows = [simulate(tape, factory) for tape in eval_tapes]
        evaluation[family] = {"config": chosen, "summary": aggregate(rows), "per_tape": rows}

    scale = profile_scale()
    s = evaluation["static"]["summary"]
    v = evaluation["vq_dpp"]["summary"]
    e = evaluation["ewma_vq_mpc"]["summary"]
    b = evaluation["bayes_vq_mpc"]["summary"]
    vq_gain = improvement(s, v)
    history_gain = improvement(v, b)
    ewma_gap = improvement(e, b)

    g_problem = bool(oracle.get("feasible") and 0.05 <= oracle["budget_fraction"] <= 0.95)
    g_vq_perf = bool(vq_gain["restores_feasibility"] or (
        vq_gain["absolute"] is not None and vq_gain["absolute"] >= 0.05 and vq_gain["relative"] >= 0.02
    ))
    g_vq = bool(g_vq_perf and v["mean_positive_debt_fraction_after_warmup"] >= 0.25)
    g_history = bool(history_gain["restores_feasibility"] or (
        history_gain["absolute"] is not None and history_gain["absolute"] >= 0.05 and history_gain["relative"] >= 0.02
    ))
    ewma_covers = bool(e["feasible"] and b["feasible"] and (
        e["mean_bytes_per_slot"] - b["mean_bytes_per_slot"] < 0.02
        or (e["mean_bytes_per_slot"] - b["mean_bytes_per_slot"]) / b["mean_bytes_per_slot"] < 0.01
    ))
    g_simple_not_cover = not ewma_covers
    g_scale = bool(scale["ratio_12_to_4"] >= 5.0)

    gates = {
        "G_problem": g_problem,
        "G_vq": g_vq,
        "G_history": g_history,
        "G_simple_not_cover": g_simple_not_cover,
        "G_scale_role": g_scale,
    }
    if not g_problem:
        decision = "STOP_MODEL_VALUE"
    elif not g_vq:
        decision = "STOP_VQ_ROLE"
    elif not g_history:
        decision = "STOP_HISTORY_VALUE"
    elif not g_simple_not_cover:
        decision = "STOP_SIMPLE_ADAPTATION_COVERS"
    elif not g_scale:
        decision = "STOP_RL_DEPLOYMENT_ROLE"
    else:
        decision = "E1_PASS_TO_E2"

    results = {
        "schema": "thesis-candidate-r3-e0-e1-long-running-v1",
        "model": {
            "flows": list(FLOW_NAMES), "flow_classes": list(FLOW_CLASSES), "flow_costs": list(FLOW_COSTS),
            "targets": TARGETS.tolist(), "frame": FRAME, "frame_budget": FRAME_BUDGET, "slot_cap": SLOT_CAP,
            "horizon": HORIZON, "warmup": WARMUP, "mode_transition": MODE_TRANSITION.tolist(),
            "good_emission": GOOD_EMISSION.tolist(), "kappa": KAPPA,
        },
        "oracle": oracle,
        "tuning": tuning,
        "evaluation": evaluation,
        "comparisons": {"vq_vs_static": vq_gain, "bayes_vs_vq": history_gain, "bayes_vs_ewma": ewma_gap},
        "scale_profile": scale,
        "gates": gates,
        "decision": decision,
        "runtime_seconds": time.time() - started,
    }
    (out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    decision_payload = {
        "decision": decision, "gates": gates, "comparisons": results["comparisons"],
        "selected_summaries": {k: v["summary"] for k, v in evaluation.items()},
        "oracle": oracle, "scale_profile": scale,
    }
    (out / "decision.json").write_text(json.dumps(decision_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# 候选 R3 E0/E1 长期契约准入结果", "", f"自动判定：**{decision}**", "",
        "## 冻结方法评价", "",
        "|方法|可行|平均副本字节/时隙|最差平均合同余量|暖机后正债务比例|中位决策us|", "|---|---:|---:|---:|---:|---:|",
    ]
    for name, payload in evaluation.items():
        x = payload["summary"]
        lines.append(f"|{name}|{x['feasible']}|{x['mean_bytes_per_slot']:.6f}|{x['mean_common_margin']:.6f}|{x['mean_positive_debt_fraction_after_warmup']:.4f}|{x['median_decision_us']:.3f}|")
    lines += ["", "## 门", ""]
    lines.extend(f"- `{k}`: `{v}`" for k, v in gates.items())
    lines += ["", "## 解释边界", "", "全模式 CMDP 读取了真实慢模式，只是可行性和资源下界。Bayes-MPC 知道模型参数但不读取真实模式，是模型特权参照。任何相对优势都不能直接写成 RL 收益。", ""]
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
