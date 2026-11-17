"""One-shot E1 counterfactual value probe. No training, dev, or confirmation use."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from ..thesis_bc_rl_vq_stage1_v1 import run as S
from ..thesis_message_service_v1 import controls as C
from ..thesis_message_service_v1 import engine as E
from ..thesis_message_service_v1 import interfaces as F
from ..thesis_ue_decomposition_v1.control import choose


ROOT = Path(__file__).resolve().parents[3]
ART = ROOT / "r20_6g_tsn/artifacts/thesis_candidate_a_e1_counterfactual_v1"
DATA = ROOT / "r20_6g_tsn/artifacts/thesis_bc_rl_vq_controlled_v1/common_teacher_data.pt"
PROTOCOL = ROOT / "r20_6g_tsn/docs/THESIS_CANDIDATE_A_E1_COUNTERFACTUAL_PROTOCOL_20261018.md"
ENVIRONMENTS = tuple(range(4000, 4008))
MAX_BRANCHES = 186
MAX_SECONDS = 1200.0
START = time.perf_counter()


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def check_time() -> None:
    if time.perf_counter() - START >= MAX_SECONDS:
        raise RuntimeError("E1 wall-clock cap reached")


def clear() -> None:
    E.knowledge.cache_clear()
    E.legal_actions.cache_clear()


def strict_recovery_conflict(obs, actions):
    """Return shared UEs having both an E1 retry and fresh A1 command."""
    messages = {m.mid: m for m in obs.messages}
    tbs = {tb.tbid: tb for tb in obs.tbs}
    flags = {}
    for action in actions:
        for command in action:
            if command.ue not in ("g0/A1", "g1/A1"):
                continue
            mark = flags.setdefault(command.ue, set())
            flows = {messages[p.mid].flow for p in command.parts}
            old = tbs.get(command.tbid)
            if (old is not None and old.outcomes and old.outcomes[-1] is False
                    and any(f.endswith("/E1") for f in flows)):
                mark.add("event_retry")
            if old is None and command.ue in flows:
                mark.add("periodic_fresh")
    return tuple(sorted(ue for ue, mark in flags.items()
                        if mark == {"event_retry", "periodic_fresh"}))


def public_digest(obs, actions) -> str:
    return hashlib.sha256(repr((obs, actions)).encode()).hexdigest()


def action_digest(action) -> str:
    return hashlib.sha256(repr(action).encode()).hexdigest()


def counts(env):
    return {f: sum(m.mid in env.completed for m in env.inputs if m.flow == f)
            for f in E.flow_ids()}


def finish(env):
    while not env.done:
        check_time()
        obs = env.observation
        actions = E.legal_actions(obs)
        action, _ = choose(obs, actions)
        env.step(action)
    return {**env.metrics(), "flow_counts": counts(env)}


def vector(obs, actions, index, base_index):
    x, g, selection, a = F.features(obs, actions, "history")
    x = x.numpy(); g = g.numpy(); selection = selection.numpy(); a = a.numpy()
    def selected_mean(j):
        n = selection[j].sum()
        return selection[j] @ x / max(1.0, n)
    return np.concatenate((g, a[index] - a[base_index],
                           selected_mean(index) - selected_mean(base_index)))


def ridge_leave_one_environment(rows):
    usable = [r for r in rows if not r["is_baseline"]]
    y = np.array([1 if r["clean_positive"] else -1 for r in usable], dtype=float)
    if not np.any(y > 0) or not np.any(y < 0):
        return {"ran": False, "reason": "both classes not present"}
    predictions = []
    for held in ENVIRONMENTS:
        train = [r for r in usable if r["environment"] != held]
        test = [r for r in usable if r["environment"] == held]
        if not train or not test:
            continue
        X = np.array([r["feature"] for r in train], dtype=float)
        yy = np.array([1 if r["clean_positive"] else -1 for r in train], dtype=float)
        mean, std = X.mean(0), X.std(0)
        std[std < 1e-12] = 1.0
        Xs = (X - mean) / std
        # Fixed balanced weights and fixed ridge=1; no tuning.
        pos = max(1, int((yy > 0).sum())); neg = max(1, int((yy < 0).sum()))
        weights = np.where(yy > 0, len(yy)/(2*pos), len(yy)/(2*neg))
        design = np.column_stack((np.ones(len(Xs)), Xs))
        penalty = np.eye(design.shape[1]); penalty[0, 0] = 0.0
        beta = np.linalg.solve(design.T @ (weights[:, None] * design) + penalty,
                               design.T @ (weights * yy))
        for r in test:
            z = np.concatenate(([1.0], (np.array(r["feature"]) - mean) / std))
            predictions.append({"environment": held, "root": r["root"],
                                "action": r["action"], "truth": bool(r["clean_positive"]),
                                "prediction": bool(z @ beta > 0)})
    tp = sum(p["truth"] and p["prediction"] for p in predictions)
    tn = sum(not p["truth"] and not p["prediction"] for p in predictions)
    fp = sum(not p["truth"] and p["prediction"] for p in predictions)
    fn = sum(p["truth"] and not p["prediction"] for p in predictions)
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    correct_positive_envs = len({p["environment"] for p in predictions
                                 if p["truth"] and p["prediction"]})
    passed = ((recall + specificity)/2 >= .60 and precision >= .50
              and recall >= .50 and correct_positive_envs >= 2)
    return {"ran": True, "balanced_accuracy": (recall + specificity)/2,
            "precision": precision, "recall": recall, "specificity": specificity,
            "correct_positive_environments": correct_positive_envs,
            "passed": passed, "predictions": predictions}


def main():
    if ART.exists():
        raise RuntimeError("artifact directory exists; one-shot probe will not overwrite or retry")
    ART.mkdir(parents=True)
    freeze_paths = [DATA, PROTOCOL, Path(__file__), Path(__file__).with_name("__init__.py"),
                    ROOT / "r20_6g_tsn/configs/thesis_message_service_v1.json",
                    ROOT / "r20_6g_tsn/research/thesis_message_service_v1/engine.py",
                    ROOT / "r20_6g_tsn/research/thesis_message_service_v1/controls.py",
                    ROOT / "r20_6g_tsn/research/thesis_message_service_v1/interfaces.py",
                    ROOT / "r20_6g_tsn/research/thesis_ue_decomposition_v1/control.py"]
    freeze = {"date": "2026-10-18", "stage": "E1", "environments": ENVIRONMENTS,
              "strict_expected_roots": 22, "strict_expected_actions": 186,
              "max_counterfactual_branches": MAX_BRANCHES, "max_seconds": MAX_SECONDS,
              "training_updates": 0, "optimizer_constructions": 0,
              "development_opened": False, "confirmation_unsealed": False,
              "files": {p.relative_to(ROOT).as_posix(): sha(p) for p in freeze_paths}}
    write_json(ART / "freeze.json", freeze)

    demos = torch.load(DATA, map_location="cpu", weights_only=True)
    by_env = {ep["row"]["environment"]: ep for ep in demos}
    if tuple(sorted(by_env)) != ENVIRONMENTS:
        raise RuntimeError("sealed teacher environments differ")

    branches = []
    roots = []
    baselines = {}
    branch_count = 0
    for env_id in ENVIRONMENTS:
        check_time(); clear()
        ep = by_env[env_id]
        sealed = {S.unpack_obs(s).index: s for s in ep["trajectory"]}
        env = E.Environment(E.input_messages("train", env_id), key=f"train:{env_id}")
        root_number = 0
        while not env.done:
            obs = env.observation
            actions = E.legal_actions(obs)
            if obs.index not in sealed:
                raise RuntimeError("sealed decision index missing")
            step = sealed[obs.index]
            if S.plain_hash(obs) != step["observation_sha256"] or S.plain_hash(actions) != step["actions_sha256"]:
                raise RuntimeError("sealed public root/action mismatch")
            selected, info = choose(obs, actions, audit=True)
            if not info["equivalence_passed"] or actions.index(selected) != step["label"]:
                raise RuntimeError("C0 replay differs from sealed teacher")
            shared = strict_recovery_conflict(obs, actions)
            if shared:
                root_id = f"{env_id}:{obs.index}"
                base_index = actions.index(selected)
                root_number += 1
                roots.append({"root": root_id, "environment": env_id, "decision": obs.index,
                              "shared_ues": shared, "actions": len(actions),
                              "baseline_action": base_index, "public_sha256": public_digest(obs, actions)})
                root_env = copy.deepcopy(env)
                for j, action in enumerate(actions):
                    check_time(); branch_count += 1
                    if branch_count > MAX_BRANCHES:
                        raise RuntimeError("counterfactual branch cap")
                    if j == base_index:
                        continue
                    trial = copy.deepcopy(root_env)
                    trial.step(action)
                    metrics = finish(trial)
                    branches.append({"root": root_id, "environment": env_id,
                                     "decision": obs.index, "action": j,
                                     "action_sha256": action_digest(action),
                                     "is_baseline": False, "feature": vector(obs, actions, j, base_index).tolist(),
                                     "metrics": metrics})
            env.step(selected)
        base = {**env.metrics(), "flow_counts": counts(env)}
        if base["P_s"] != ep["row"]["P_s"] or base["per_flow"] != ep["row"]["per_flow"]:
            raise RuntimeError("terminal C0 replay differs from sealed teacher")
        baselines[str(env_id)] = base

    if len(roots) != 22 or sum(r["actions"] for r in roots) != 186 or branch_count != 186:
        raise RuntimeError("strict root inventory differs from frozen precheck")

    # Add one baseline row per root after terminal replay is known.
    root_lookup = {r["root"]: r for r in roots}
    for r in roots:
        env_id = r["environment"]
        branches.append({"root": r["root"], "environment": env_id,
                         "decision": r["decision"], "action": r["baseline_action"],
                         "action_sha256": None, "is_baseline": True,
                         "feature": [0.0] * 48, "metrics": baselines[str(env_id)]})

    for row in branches:
        base = baselines[str(row["environment"])]
        m = row["metrics"]
        row["delta_D"] = m["D"] - base["D"]
        row["flow_delta"] = {f: m["flow_counts"][f] - base["flow_counts"][f] for f in E.flow_ids()}
        row["clean_positive"] = bool(row["delta_D"] > 0 and min(row["flow_delta"].values()) >= 0)

    positives = [r for r in branches if r["clean_positive"]]
    positive_envs = sorted({r["environment"] for r in positives})
    best_by_env = {}
    for env_id in ENVIRONMENTS:
        options = [r for r in positives if r["environment"] == env_id]
        if options:
            best_by_env[str(env_id)] = max(options, key=lambda r: (r["delta_D"], -r["decision"], -r["action"]))
    total_n = sum(v["N"] for v in baselines.values())
    portfolio_gain = sum(r["delta_D"] for r in best_by_env.values())
    portfolio_pp = 100 * portfolio_gain / total_n
    controllable = len(positive_envs) >= 2
    material = controllable and portfolio_pp >= .25

    simple = {"ran": False, "reason": "stopped before simple-control coverage"}
    predictability = {"ran": False, "reason": "stopped before public predictability"}
    if material:
        # Reconstruct only positive roots and compare the two pre-existing simple controls.
        simple_rows = []
        positive_root_ids = {r["root"] for r in positives}
        for env_id in ENVIRONMENTS:
            clear(); env = E.Environment(E.input_messages("train", env_id), key=f"train:{env_id}")
            while not env.done:
                obs = env.observation; actions = E.legal_actions(obs); selected, _ = choose(obs, actions)
                rid = f"{env_id}:{obs.index}"
                if rid in positive_root_ids:
                    ww = actions.index(C.simple_control(obs, actions, "window_work"))
                    sp = actions.index(C.short_planner(obs, actions))
                    best = max((r for r in positives if r["root"] == rid),
                               key=lambda r: (r["delta_D"], -r["action"]))
                    simple_rows.append({"root": rid, "best_clean_action": best["action"],
                                        "window_work_action": ww, "short_planner_action": sp,
                                        "window_work_covers": ww == best["action"],
                                        "short_planner_covers": sp == best["action"]})
                env.step(selected)
        full_ww = bool(simple_rows) and all(x["window_work_covers"] for x in simple_rows)
        full_sp = bool(simple_rows) and all(x["short_planner_covers"] for x in simple_rows)
        simple = {"ran": True, "roots": simple_rows, "window_work_full_coverage": full_ww,
                  "short_planner_full_coverage": full_sp, "passed": not (full_ww or full_sp)}
        if simple["passed"]:
            predictability = ridge_leave_one_environment(branches)

    passed = bool(material and simple.get("passed") and predictability.get("passed"))
    if not controllable:
        decision = "stop_no_cross_environment_clean_controllable_residual"
    elif not material:
        decision = "stop_below_E1_materiality_threshold"
    elif not simple.get("passed"):
        decision = "stop_covered_by_existing_simple_control"
    elif not predictability.get("passed"):
        decision = "stop_public_predictability_not_established"
    else:
        decision = "E1_pass_candidate_may_enter_E2_design"

    result = {"completed": True, "decision": decision, "E1_passed": passed,
              "development_opened": False, "confirmation_unsealed": False,
              "training_updates": 0, "optimizer_constructions": 0,
              "elapsed_seconds": time.perf_counter() - START,
              "root_count": len(roots), "root_action_count": branch_count,
              "executed_nonbaseline_suffixes": len([r for r in branches if not r["is_baseline"]]),
              "positive_roots": len({r["root"] for r in positives}),
              "positive_actions": len(positives), "positive_environments": positive_envs,
              "single_deviation_portfolio_gain_messages": portfolio_gain,
              "single_deviation_portfolio_gain_pp": portfolio_pp,
              "controllability_gate": controllable, "materiality_gate": material,
              "simple_control_gate": simple, "public_predictability_gate": predictability,
              "historical_count_discrepancy": {"old_document_roots": 23,
                                               "reproducible_strict_roots": 22}}
    write_json(ART / "roots.json", roots)
    write_json(ART / "baselines.json", baselines)
    write_json(ART / "counterfactuals.json", branches)
    write_json(ART / "analysis.json", result)
    write_json(ART / "stop_record.json", {"status": "completed", "decision": decision,
                                           "elapsed_seconds": result["elapsed_seconds"],
                                           "hard_limits_respected": True})
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        if ART.exists():
            write_json(ART / "stop_record.json", {"status": "failed", "error": repr(exc),
                                                   "elapsed_seconds": time.perf_counter() - START,
                                                   "no_automatic_retry": True})
        raise
