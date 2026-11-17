"""Frozen candidate-G E1 probe: one BAT phase change, staged value gates."""
from __future__ import annotations

import copy
import hashlib
import json
import os
import statistics as stats
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

from ..thesis_message_service_v1 import controls as C
from ..thesis_message_service_v1 import engine as E
from ..thesis_message_service_v1 import projection as V
from ..thesis_ue_decomposition_v1.control import choose


ROOT = Path(__file__).resolve().parents[3]
ART = ROOT / "r20_6g_tsn/artifacts/thesis_candidate_g_e1_bat_window_v1"
RUNS = ART / "runs"
PROTOCOL = ROOT / "r20_6g_tsn/docs/THESIS_CANDIDATE_G_E1_BAT_WINDOW_PROTOCOL_20261019.md"
ENVIRONMENTS = tuple(range(4100, 4108))
CHANGE = 32 * E.MS
SHIFT = E.T
PREFIX = 26 * E.MS
MAX_SECONDS = 900.0
WORKERS = min(4, max(1, (os.cpu_count() or 2) - 1))
START = time.perf_counter()
DEADLINE_EPOCH = time.time() + MAX_SECONDS
STAGE1 = ("C0", "nominal_bat_plan", "oracle_bat_plan")
STAGE2 = ("recent_bat_plan", "interval_bat_plan")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value) -> str:
    return hashlib.sha256(repr(value).encode()).hexdigest()


def atomic_json(path: Path, value) -> None:
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def deadline_check(deadline=DEADLINE_EPOCH) -> None:
    if time.time() >= deadline:
        raise RuntimeError("candidate-G E1 900-second wall-clock cap reached")


def clear_caches() -> None:
    for fn in (E.knowledge, E.legal_actions, V.state_projection, V.action_projection):
        fn.cache_clear()


NOMINAL_BY_ID = {m.mid: m for m in E.periodic_messages()}
SHIFTED_PERIODIC = tuple(
    replace(m, generation=m.generation + SHIFT, deadline=m.deadline + SHIFT)
    if m.generation >= CHANGE else m
    for m in E.periodic_messages()
)


def shifted_inputs(seed: int):
    out = []
    for m in E.input_messages("train", seed):
        if not m.flow.endswith("/E1") and m.generation >= CHANGE:
            m = replace(m, generation=m.generation + SHIFT, deadline=m.deadline + SHIFT)
        out.append(m)
    return tuple(sorted(out, key=lambda m: (m.generation, m.mid)))


def nominal_periodic_future(obs):
    return tuple(m for m in E.periodic_messages() if m.generation > obs.tick)


def oracle_periodic_future(obs):
    return tuple(m for m in SHIFTED_PERIODIC if m.generation > obs.tick)


def recent_periodic_future(obs):
    latest = {}
    for m in obs.messages:
        nominal = NOMINAL_BY_ID.get(m.mid)
        if nominal is not None and (m.flow not in latest or m.generation > latest[m.flow][0]):
            latest[m.flow] = (m.generation, m.generation - nominal.generation)
    offsets = {flow: item[1] for flow, item in latest.items()}
    out = []
    for m in E.periodic_messages():
        candidate = replace(m, generation=m.generation + offsets.get(m.flow, 0),
                            deadline=m.deadline + offsets.get(m.flow, 0))
        if candidate.generation > obs.tick:
            out.append(candidate)
    return tuple(out)


def endpoint_periodic_future(obs, offset):
    out = []
    for m in E.periodic_messages():
        delta = offset if m.generation >= CHANGE else 0
        candidate = replace(m, generation=m.generation + delta, deadline=m.deadline + delta)
        if candidate.generation > obs.tick:
            out.append(candidate)
    return tuple(out)


def modeled_events(obs, scenario):
    return tuple(m for m in V.planning_future(obs, scenario) if m.flow.endswith("/E1"))


def planner(obs, actions, futures, radio_scenarios):
    if len(futures) != len(radio_scenarios):
        raise ValueError("one radio scenario per future scenario")

    def score(root_action):
        total = 0.0
        for future, scenario in zip(futures, radio_scenarios):
            state, action = obs, root_action
            for depth in range(E.SPEC["controls"]["planner_groups"]):
                bits = V.forecast_radio_bits(obs.tick, scenario, depth, action)
                state = V.transition(state, action, bits, future)
                if depth + 1 < E.SPEC["controls"]["planner_groups"]:
                    action = C.simple_control(state, E.legal_actions(state), "window_work")
            total += len(V.state_projection(state)["delivered"])
        return total / len(futures), len(root_action)

    return max(actions, key=score)


def plan_choice(obs, actions, method):
    if method == "nominal_bat_plan":
        futures = [V.planning_future(obs, s) for s in range(4)]
        return planner(obs, actions, futures, range(4))
    if method == "oracle_bat_plan":
        periodic = oracle_periodic_future(obs)
        futures = [periodic + modeled_events(obs, s) for s in range(4)]
        return planner(obs, actions, futures, range(4))
    if method == "recent_bat_plan":
        periodic = recent_periodic_future(obs)
        futures = [periodic + modeled_events(obs, s) for s in range(4)]
        return planner(obs, actions, futures, range(4))
    if method == "interval_bat_plan":
        futures, radio = [], []
        for offset in (0, SHIFT):
            periodic = endpoint_periodic_future(obs, offset)
            for s in (0, 1):
                futures.append(periodic + modeled_events(obs, s))
                radio.append(s)
        return planner(obs, actions, futures, radio)
    raise ValueError(method)


def terminal(env):
    metrics = env.metrics()
    metrics["flow_counts"] = {f: sum(m.mid in env.completed for m in env.inputs if m.flow == f)
                              for f in E.flow_ids()}
    metrics["flow_totals"] = {f: sum(m.flow == f for m in env.inputs) for f in E.flow_ids()}
    return metrics


def build_prefix(seed, deadline):
    clear_caches()
    begin = time.perf_counter()
    env = E.Environment(shifted_inputs(seed), key=f"train:{seed}")
    while not env.done and env.observation.tick < PREFIX:
        deadline_check(deadline)
        obs = env.observation
        action, _ = choose(obs, E.legal_actions(obs))
        env.step(action)
    if env.done or env.observation.tick < PREFIX:
        raise RuntimeError("common prefix did not reach frozen branch point")
    return env, time.perf_counter() - begin


def execute_from_prefix(prefix, prefix_seconds, seed, method, deadline):
    clear_caches()
    env = copy.deepcopy(prefix)
    begin = time.perf_counter()
    decisions = 0
    choices = []
    while not env.done:
        deadline_check(deadline)
        obs = env.observation
        actions = E.legal_actions(obs)
        if method == "C0":
            action, _ = choose(obs, actions)
        else:
            action = plan_choice(obs, actions, method)
        choices.append((obs.index, obs.tick, actions.index(action), digest(action),
                        any(m.generation >= CHANGE + SHIFT and not m.flow.endswith("/E1")
                            for m in obs.messages)))
        env.step(action)
        decisions += 1
    return {"environment": seed, "method": method,
            "seconds": prefix_seconds + time.perf_counter() - begin,
            "prefix_seconds": prefix_seconds, "suffix_decisions": decisions,
            "action_sha256": digest(env.commands), "event_sha256": digest(env.log),
            "choices": choices, "metrics": terminal(env)}


def run_environment(seed, methods, deadline, artifact_dir):
    prefix, prefix_seconds = build_prefix(seed, deadline)
    rows = []
    for method in methods:
        row = execute_from_prefix(prefix, prefix_seconds, seed, method, deadline)
        path = Path(artifact_dir) / "runs" / f"{seed}_{method}.json"
        atomic_json(path, row)
        rows.append(row)
    return rows


def preflight():
    checks = []
    for seed in ENVIRONMENTS:
        original = E.input_messages("train", seed)
        shifted = shifted_inputs(seed)
        if len(original) != len(shifted) or {m.mid for m in original} != {m.mid for m in shifted}:
            raise RuntimeError("BAT transform changed message identity/count")
        old, new = {m.mid: m for m in original}, {m.mid: m for m in shifted}
        changed = []
        for mid in old:
            a, b = old[mid], new[mid]
            target = not a.flow.endswith("/E1") and a.generation >= CHANGE
            expected = SHIFT if target else 0
            if (b.flow, b.ue, b.size) != (a.flow, a.ue, a.size):
                raise RuntimeError("BAT transform changed non-time fields")
            if b.generation - a.generation != expected or b.deadline - a.deadline != expected:
                raise RuntimeError("BAT transform differs from frozen rule")
            if target:
                changed.append(mid)
        event_equal = all(old[mid] == new[mid] for mid in old if old[mid].flow.endswith("/E1"))
        expected_changed = sum(not m.flow.endswith("/E1") and m.generation >= CHANGE for m in original)
        if len(changed) != expected_changed or not event_equal:
            raise RuntimeError("unexpected transformed periodic/event inventory")
        checks.append({"environment": seed, "messages": len(old), "shifted_periodic": len(changed),
                       "events": sum(m.flow.endswith("/E1") for m in original),
                       "event_messages_equal": event_equal})

    # The wrapper must reproduce the existing nominal planner exactly before evidence collection.
    clear_caches()
    env = E.Environment(shifted_inputs(ENVIRONMENTS[0]), key=f"train:{ENVIRONMENTS[0]}")
    while env.observation.tick < PREFIX:
        action, _ = choose(env.observation, E.legal_actions(env.observation))
        env.step(action)
    obs = env.observation
    actions = E.legal_actions(obs)
    existing = C.short_planner(obs, actions)
    wrapped = plan_choice(obs, actions, "nominal_bat_plan")
    if existing != wrapped:
        raise RuntimeError("nominal planner wrapper is not action-equivalent")
    return {"inputs": checks, "nominal_wrapper_equivalent": True,
            "probe_observation": {"index": obs.index, "tick": obs.tick, "actions": len(actions)}}


def pooled(rows, method):
    selected = [r for r in rows if r["method"] == method]
    if len(selected) != len(ENVIRONMENTS):
        raise RuntimeError(f"incomplete method grid: {method}")
    n = sum(r["metrics"]["N"] for r in selected)
    d = sum(r["metrics"]["D"] for r in selected)
    flow_counts = {f: sum(r["metrics"]["flow_counts"][f] for r in selected) for f in E.flow_ids()}
    flow_totals = {f: sum(r["metrics"]["flow_totals"][f] for r in selected) for f in E.flow_ids()}
    return {"method": method, "N": n, "D": d, "P_s": d / n,
            "per_flow": {f: flow_counts[f] / flow_totals[f] if flow_totals[f] else None for f in E.flow_ids()},
            "flow_counts": flow_counts, "flow_totals": flow_totals,
            "mean_seconds": stats.mean(r["seconds"] for r in selected)}


def comparison(rows, candidate, reference):
    a, b = pooled(rows, candidate), pooled(rows, reference)
    env_a = {r["environment"]: r for r in rows if r["method"] == candidate}
    env_b = {r["environment"]: r for r in rows if r["method"] == reference}
    flow_delta = {f: a["flow_counts"][f] - b["flow_counts"][f] for f in E.flow_ids()}
    improved = [seed for seed in ENVIRONMENTS
                if env_a[seed]["metrics"]["D"] > env_b[seed]["metrics"]["D"]]
    return {"candidate": candidate, "reference": reference,
            "delta_messages": a["D"] - b["D"], "delta_pp": 100 * (a["P_s"] - b["P_s"]),
            "improved_environments": improved, "flow_count_delta": flow_delta,
            "per_flow_non_degrading": min(flow_delta.values()) >= 0,
            "passed": 100 * (a["P_s"] - b["P_s"]) >= .25
                      and len(improved) >= 2 and min(flow_delta.values()) >= 0}


def run_grid(methods):
    rows = []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(run_environment, seed, methods, DEADLINE_EPOCH, str(ART)): seed
                   for seed in ENVIRONMENTS}
        for future in as_completed(futures):
            deadline_check()
            part = future.result()
            rows.extend(part)
            atomic_json(ART / "progress.json", {"stage_methods": list(methods),
                                                "completed_environments": len(rows) // len(methods),
                                                "completed_trajectories": len(rows),
                                                "elapsed_seconds": time.perf_counter() - START})
            print(json.dumps({"stage": list(methods), "environment": futures[future],
                              "completed_trajectories": len(rows),
                              "elapsed_seconds": time.perf_counter() - START}), flush=True)
    return rows


def action_observability(rows):
    nominal = {r["environment"]: r for r in rows if r["method"] == "nominal_bat_plan"}
    oracle = {r["environment"]: r for r in rows if r["method"] == "oracle_bat_plan"}
    differences = []
    for seed in ENVIRONMENTS:
        a = {x[0]: x for x in nominal[seed]["choices"]}
        b = {x[0]: x for x in oracle[seed]["choices"]}
        for index in sorted(set(a) & set(b)):
            if a[index][3] != b[index][3]:
                differences.append({"environment": seed, "index": index, "tick": a[index][1],
                                    "shifted_arrival_visible": bool(a[index][4])})
    visible = sum(x["shifted_arrival_visible"] for x in differences)
    ratio = visible / len(differences) if differences else 0.0
    return {"action_differences": len(differences), "after_public_shifted_arrival": visible,
            "visible_fraction": ratio, "passed": bool(differences and ratio >= .8),
            "rows": differences}


def write_report(result):
    s1 = result["stage1"]
    lines = ["# 候选G E1 BAT窗口价值探针结果", "", "日期：2026-10-19。", "",
             f"**决定：{result['decision']}；E1条件通过={result['E1_passed']}。**", "",
             f"- 第一阶段轨迹：{s1['trajectories']}；总墙钟：{result['elapsed_seconds']:.3f}秒。",
             f"- oracle相对名义规划：{s1['oracle_vs_nominal']['delta_messages']:+d}条，{s1['oracle_vs_nominal']['delta_pp']:+.6f}个百分点，门={s1['oracle_vs_nominal']['passed']}。",
             f"- oracle相对C0：{s1['oracle_vs_C0']['delta_messages']:+d}条，{s1['oracle_vs_C0']['delta_pp']:+.6f}个百分点，门={s1['oracle_vs_C0']['passed']}。",
             f"- 第一阶段联合信息价值门：{s1['passed']}。", ""]
    if result.get("stage2"):
        lines.extend([f"- 第二阶段轨迹：{result['stage2']['trajectories']}；决定：{result['stage2']['decision']}。", ""])
    lines.extend(["本结果只检验一个预冻结BAT变化和有限规划族；oracle并非全局最优。0训练、0优化器，未打开development或confirmation。详细逐轨迹证据见`runs/`及`analysis.json`。", ""])
    (ART / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    ART.mkdir(parents=True, exist_ok=False)
    RUNS.mkdir()
    sources = [PROTOCOL, Path(__file__), Path(__file__).with_name("__init__.py"),
               ROOT / "r20_6g_tsn/configs/thesis_message_service_v1.json",
               ROOT / "r20_6g_tsn/research/thesis_message_service_v1/engine.py",
               ROOT / "r20_6g_tsn/research/thesis_message_service_v1/controls.py",
               ROOT / "r20_6g_tsn/research/thesis_message_service_v1/projection.py",
               ROOT / "r20_6g_tsn/research/thesis_ue_decomposition_v1/control.py"]
    freeze = {"date": "2026-10-19", "pid": os.getpid(), "environments": list(ENVIRONMENTS),
              "change_tick": CHANGE, "shift_tick": SHIFT, "prefix_tick": PREFIX,
              "stage1_methods": list(STAGE1), "conditional_stage2_methods": list(STAGE2),
              "max_trajectories": 40, "wall_seconds_cap": MAX_SECONDS, "workers": WORKERS,
              "training_updates": 0, "optimizer_constructions": 0,
              "development_opened": False, "confirmation_unsealed": False,
              "files": {p.relative_to(ROOT).as_posix(): sha(p) for p in sources}}
    atomic_json(ART / "freeze.json", freeze)
    atomic_json(ART / "process.json", {"pid": os.getpid(), "started": time.time(),
                                       "deadline": DEADLINE_EPOCH, "workers": WORKERS})
    print(json.dumps({"status": "started", "pid": os.getpid(), "workers": WORKERS,
                      "hard_limit_seconds": MAX_SECONDS}), flush=True)
    pre = preflight()
    atomic_json(ART / "preflight.json", pre)
    deadline_check()

    rows = run_grid(STAGE1)
    p = {m: pooled(rows, m) for m in STAGE1}
    ovn = comparison(rows, "oracle_bat_plan", "nominal_bat_plan")
    ovc = comparison(rows, "oracle_bat_plan", "C0")
    stage1 = {"trajectories": len(rows), "pooled": p,
              "oracle_vs_nominal": ovn, "oracle_vs_C0": ovc,
              "passed": bool(ovn["passed"] and ovc["passed"])}
    atomic_json(ART / "stage1_analysis.json", stage1)

    stage2 = None
    passed = False
    if stage1["passed"]:
        rows2 = run_grid(STAGE2)
        rows.extend(rows2)
        simple = {m: comparison(rows, m, "C0") for m in STAGE2}
        oracle_gain = ovc["delta_pp"]
        coverage = {m: (simple[m]["delta_pp"] / oracle_gain if oracle_gain > 0 else 0.0) for m in STAGE2}
        structural = [m for m in STAGE2 if simple[m]["passed"] and coverage[m] >= .8]
        eligible = [m for m in STAGE2 if simple[m]["per_flow_non_degrading"]]
        pool2 = {m: pooled(rows, m) for m in STAGE2}
        strongest = max(eligible or list(STAGE2), key=lambda m: pool2[m]["P_s"])
        residual = comparison(rows, "oracle_bat_plan", strongest)
        observable = action_observability(rows)
        passed = not structural and residual["passed"] and observable["passed"]
        if structural:
            decision2 = "stop_simple_adaptive_or_robust_rule_covers_oracle_value"
        elif not residual["passed"]:
            decision2 = "stop_no_material_oracle_residual_over_strong_simple_rule"
        elif not observable["passed"]:
            decision2 = "stop_oracle_difference_not_publicly_timely"
        else:
            decision2 = "E1_conditional_pass_may_design_E2"
        stage2 = {"trajectories": len(rows2), "pooled": pool2, "simple_vs_C0": simple,
                  "oracle_gain_coverage": coverage, "structural_methods": structural,
                  "strongest_simple": strongest, "oracle_residual": residual,
                  "observability": observable, "decision": decision2, "passed": passed}
        atomic_json(ART / "stage2_analysis.json", stage2)

    if not stage1["passed"]:
        decision = "stop_no_material_protected_BAT_information_value"
    else:
        decision = stage2["decision"]
    result = {"completed": True, "decision": decision, "E1_passed": passed,
              "stage1": stage1, "stage2": stage2,
              "elapsed_seconds": time.perf_counter() - START,
              "completed_trajectories": len(rows), "workers": WORKERS,
              "training_updates": 0, "optimizer_constructions": 0,
              "development_opened": False, "confirmation_unsealed": False}
    atomic_json(ART / "analysis.json", result)
    write_report(result)
    atomic_json(ART / "stop_record.json", {"status": "completed", "decision": decision,
                                           "elapsed_seconds": result["elapsed_seconds"],
                                           "completed_trajectories": len(rows),
                                           "hard_limits_respected": True})
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        traceback.print_exc()
        if ART.exists():
            atomic_json(ART / "stop_record.json", {"status": "failed", "error": repr(exc),
                                                    "elapsed_seconds": time.perf_counter() - START,
                                                    "preserved_runs": len(list(RUNS.glob("*.json"))) if RUNS.exists() else 0,
                                                    "no_automatic_retry": True})
        raise
