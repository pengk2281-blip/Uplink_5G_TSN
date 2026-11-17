"""Resumable, cost-gated and process-isolated E1 counterfactual probe v2."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from ..thesis_bc_rl_vq_stage1_v1 import run as S
from ..thesis_message_service_v1 import controls as C
from ..thesis_message_service_v1 import engine as E
from ..thesis_message_service_v1 import interfaces as F
from ..thesis_ue_decomposition_v1.control import choose


ROOT = Path(__file__).resolve().parents[3]
ART = ROOT / "r20_6g_tsn/artifacts/thesis_candidate_a_e1_counterfactual_v2"
BRANCH_DIR = ART / "branches"
DATA = ROOT / "r20_6g_tsn/artifacts/thesis_bc_rl_vq_controlled_v1/common_teacher_data.pt"
PROTOCOL = ROOT / "r20_6g_tsn/docs/THESIS_CANDIDATE_A_E1_COUNTERFACTUAL_V2_PROTOCOL_20261018.md"
ENVIRONMENTS = tuple(range(4000, 4008))
MAX_ROOT_ACTIONS = 186
MAX_SUFFIXES = 164
MAX_SECONDS = 2400.0
WORKERS = min(4, max(1, (os.cpu_count() or 2) - 1))
START = time.perf_counter()
DEADLINE_EPOCH = time.time() + MAX_SECONDS


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic_json(path: Path, value) -> None:
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def check_deadline(deadline=DEADLINE_EPOCH) -> None:
    if time.time() >= deadline:
        raise RuntimeError("E1 v2 wall-clock cap reached")


def clear() -> None:
    E.knowledge.cache_clear()
    E.legal_actions.cache_clear()


def strict_recovery_conflict(obs, actions):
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


def digest(value) -> str:
    return hashlib.sha256(repr(value).encode()).hexdigest()


def counts(env):
    return {f: sum(m.mid in env.completed for m in env.inputs if m.flow == f)
            for f in E.flow_ids()}


def terminal(env):
    return {**env.metrics(), "flow_counts": counts(env)}


def feature_vectors(obs, actions, base_index):
    x, g, selection, a = F.features(obs, actions, "history")
    x = x.numpy(); g = g.numpy(); selection = selection.numpy(); a = a.numpy()
    def selected_mean(j):
        n = selection[j].sum()
        return selection[j] @ x / max(1.0, n)
    return [np.concatenate((g, a[j] - a[base_index],
                            selected_mean(j) - selected_mean(base_index))).tolist()
            for j in range(len(actions))]


def branch_name(spec):
    return f"{spec['environment']}_{spec['decision']}_a{spec['action']:02d}.json"


def finish_branch(snapshot, spec, deadline):
    begin = time.perf_counter()
    env = pickle.loads(snapshot)
    obs = env.observation
    actions = E.legal_actions(obs)
    if digest((obs, actions)) != spec["public_sha256"] or len(actions) != spec["action_count"]:
        raise RuntimeError("worker root/action inventory mismatch")
    action = actions[spec["action"]]
    if digest(action) != spec["action_sha256"]:
        raise RuntimeError("worker action hash mismatch")
    env.step(action)
    decisions = 0
    while not env.done:
        check_deadline(deadline)
        state = env.observation
        legal = E.legal_actions(state)
        selected, _ = choose(state, legal)
        env.step(selected)
        decisions += 1
    return {"key": spec["key"], "root": spec["root"],
            "environment": spec["environment"], "decision": spec["decision"],
            "action": spec["action"], "public_sha256": spec["public_sha256"],
            "action_sha256": spec["action_sha256"], "suffix_decisions": decisions,
            "seconds": time.perf_counter() - begin, "metrics": terminal(env)}


def planner_choice(snapshot, deadline):
    check_deadline(deadline)
    env = pickle.loads(snapshot)
    obs = env.observation; actions = E.legal_actions(obs)
    return {"root": f"{obs.messages[0].mid.split(':')[0] if obs.messages else 'none'}@{obs.index}",
            "window_work_action": actions.index(C.simple_control(obs, actions, "window_work")),
            "short_planner_action": actions.index(C.short_planner(obs, actions))}


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_result(row, spec):
    required = {"key", "environment", "decision", "action", "public_sha256",
                "action_sha256", "seconds", "metrics"}
    if not required.issubset(row) or row["key"] != spec["key"]:
        raise RuntimeError("stored branch structure/key mismatch")
    if row["public_sha256"] != spec["public_sha256"] or row["action_sha256"] != spec["action_sha256"]:
        raise RuntimeError("stored branch input hash mismatch")
    if row["metrics"]["N"] <= 0 or set(row["metrics"]["flow_counts"]) != set(E.flow_ids()):
        raise RuntimeError("stored branch terminal metrics incomplete")


def ridge_leave_one_environment(rows):
    y = np.array([1 if r["clean_positive"] else -1 for r in rows], dtype=float)
    if not np.any(y > 0) or not np.any(y < 0):
        return {"ran": False, "reason": "both classes not present", "passed": False}
    predictions = []
    for held in ENVIRONMENTS:
        train = [r for r in rows if r["environment"] != held]
        test = [r for r in rows if r["environment"] == held]
        X = np.asarray([r["feature"] for r in train]); yy = np.asarray([1 if r["clean_positive"] else -1 for r in train])
        mean, std = X.mean(0), X.std(0); std[std < 1e-12] = 1.0
        Xs = (X - mean) / std
        pos = max(1, int((yy > 0).sum())); neg = max(1, int((yy < 0).sum()))
        weights = np.where(yy > 0, len(yy)/(2*pos), len(yy)/(2*neg))
        design = np.column_stack((np.ones(len(Xs)), Xs))
        penalty = np.eye(design.shape[1]); penalty[0, 0] = 0.0
        beta = np.linalg.solve(design.T @ (weights[:, None] * design) + penalty,
                               design.T @ (weights * yy))
        for r in test:
            z = np.concatenate(([1.0], (np.asarray(r["feature"]) - mean) / std))
            predictions.append({"environment": held, "key": r["key"],
                                "truth": bool(r["clean_positive"]), "prediction": bool(z @ beta > 0)})
    tp = sum(x["truth"] and x["prediction"] for x in predictions)
    tn = sum(not x["truth"] and not x["prediction"] for x in predictions)
    fp = sum(not x["truth"] and x["prediction"] for x in predictions)
    fn = sum(x["truth"] and not x["prediction"] for x in predictions)
    recall = tp/(tp+fn) if tp+fn else 0.0
    specificity = tn/(tn+fp) if tn+fp else 0.0
    precision = tp/(tp+fp) if tp+fp else 0.0
    positive_envs = len({x["environment"] for x in predictions if x["truth"] and x["prediction"]})
    balanced = (recall + specificity)/2
    passed = balanced >= .60 and precision >= .50 and recall >= .50 and positive_envs >= 2
    return {"ran": True, "balanced_accuracy": balanced, "precision": precision,
            "recall": recall, "specificity": specificity,
            "correct_positive_environments": positive_envs, "passed": passed,
            "predictions": predictions}


def prepare_inventory(demos):
    by_env = {ep["row"]["environment"]: ep for ep in demos}
    if tuple(sorted(by_env)) != ENVIRONMENTS:
        raise RuntimeError("sealed teacher environments differ")
    roots, specs, snapshots, baselines = [], [], {}, {}
    for env_id in ENVIRONMENTS:
        check_deadline(); clear()
        ep = by_env[env_id]
        sealed = {S.unpack_obs(s).index: s for s in ep["trajectory"]}
        env = E.Environment(E.input_messages("train", env_id), key=f"train:{env_id}")
        while not env.done:
            obs = env.observation; actions = E.legal_actions(obs); step = sealed.get(obs.index)
            if step is None or S.plain_hash(obs) != step["observation_sha256"] or S.plain_hash(actions) != step["actions_sha256"]:
                raise RuntimeError("sealed public replay mismatch")
            selected, info = choose(obs, actions, audit=True)
            base_index = actions.index(selected)
            if not info["equivalence_passed"] or base_index != step["label"]:
                raise RuntimeError("C0 replay differs from sealed teacher")
            shared = strict_recovery_conflict(obs, actions)
            if shared:
                root = f"{env_id}:{obs.index}"; snapshot = pickle.dumps(copy.deepcopy(env), protocol=5)
                snapshots[root] = snapshot
                features = feature_vectors(obs, actions, base_index)
                roots.append({"root": root, "environment": env_id, "decision": obs.index,
                              "shared_ues": shared, "action_count": len(actions),
                              "baseline_action": base_index, "public_sha256": digest((obs, actions)),
                              "action_sha256": [digest(a) for a in actions], "features": features})
                for j, action in enumerate(actions):
                    if j == base_index: continue
                    specs.append({"key": f"{root}/a{j}", "root": root, "environment": env_id,
                                  "decision": obs.index, "action": j, "action_count": len(actions),
                                  "public_sha256": digest((obs, actions)), "action_sha256": digest(action)})
            env.step(selected)
        base = terminal(env)
        if base["P_s"] != ep["row"]["P_s"] or base["per_flow"] != ep["row"]["per_flow"]:
            raise RuntimeError("terminal C0 replay differs from sealed teacher")
        baselines[str(env_id)] = base
    if len(roots) != 22 or sum(r["action_count"] for r in roots) != MAX_ROOT_ACTIONS or len(specs) != MAX_SUFFIXES:
        raise RuntimeError("strict frozen inventory differs")
    return roots, specs, snapshots, baselines


def choose_sentinels(roots, specs):
    ordered = sorted(roots, key=lambda r: (r["environment"], r["decision"]))
    candidates = [ordered[0], ordered[len(ordered)//2], ordered[-1],
                  next(r for r in ordered if r["action_count"] == max(x["action_count"] for x in ordered))]
    out = []
    for root in candidates + ordered:
        options = sorted((s for s in specs if s["root"] == root["root"]), key=lambda s: s["action"])
        if options and options[0]["key"] not in {x["key"] for x in out}:
            out.append(options[0])
        if len(out) == 4: break
    return out


def write_report(result):
    text = f"""# 候选A E1反事实价值探针v2结果\n\n日期：2026-10-18。\n\n**决定：{result['decision']}；E1通过={result['E1_passed']}。**\n\n- 严格冲突根：{result['root_count']}；根动作：{result['root_action_count']}；非基线后缀：{result['completed_suffixes']}。\n- 干净正残差根：{result['positive_roots']}；涉及环境：{result['positive_environments']}。\n- 每环境至多一次偏离的保守组合：增加{result['single_deviation_portfolio_gain_messages']}条及时消息，即{result['single_deviation_portfolio_gain_pp']:.6f}个百分点。\n- 可控性门={result['controllability_gate']}；量级门={result['materiality_gate']}；简单控制门={result['simple_control_gate'].get('passed')}；公开可辨认门={result['public_predictability_gate'].get('passed')}。\n- 总墙钟{result['elapsed_seconds']:.3f}秒；0训练、0优化器、未使用开发或确认数据。\n\n该结果只决定候选A能否从E1进入E2，不认证RL、VQ、新颖性或部署收益。详细逐根证据见`inventory.json`、`branches/`及`analysis.json`。\n"""
    (ART / "REPORT.md").write_text(text, encoding="utf-8")


def main():
    ART.mkdir(parents=True, exist_ok=True); BRANCH_DIR.mkdir(exist_ok=True)
    freeze_paths = [DATA, PROTOCOL, Path(__file__), Path(__file__).with_name("__init__.py"),
                    ROOT / "r20_6g_tsn/configs/thesis_message_service_v1.json",
                    ROOT / "r20_6g_tsn/research/thesis_message_service_v1/engine.py",
                    ROOT / "r20_6g_tsn/research/thesis_message_service_v1/controls.py",
                    ROOT / "r20_6g_tsn/research/thesis_message_service_v1/interfaces.py",
                    ROOT / "r20_6g_tsn/research/thesis_ue_decomposition_v1/control.py"]
    freeze = {"date": "2026-10-18", "stage": "E1-v2", "pid": os.getpid(),
              "workers": WORKERS, "max_seconds": MAX_SECONDS, "root_actions": MAX_ROOT_ACTIONS,
              "nonbaseline_suffixes": MAX_SUFFIXES, "training_updates": 0,
              "optimizer_constructions": 0, "development_opened": False,
              "confirmation_unsealed": False,
              "files": {p.relative_to(ROOT).as_posix(): sha(p) for p in freeze_paths}}
    if (ART / "freeze.json").exists():
        old = load_json(ART / "freeze.json")
        if old["files"] != freeze["files"] or old["workers"] != freeze["workers"]:
            raise RuntimeError("v2 resume freeze differs")
        freeze = old
    else:
        atomic_json(ART / "freeze.json", freeze)
    atomic_json(ART / "process.json", {"pid": os.getpid(), "started": time.time(),
                                       "deadline": DEADLINE_EPOCH, "workers": WORKERS})
    print(json.dumps({"status": "started", "pid": os.getpid(), "workers": WORKERS,
                      "hard_limit_seconds": MAX_SECONDS}), flush=True)

    demos = torch.load(DATA, map_location="cpu", weights_only=True)
    roots, specs, snapshots, baselines = prepare_inventory(demos)
    public_inventory = [{k: v for k, v in r.items()} for r in roots]
    atomic_json(ART / "inventory.json", public_inventory)
    atomic_json(ART / "baselines.json", baselines)
    prep_seconds = time.perf_counter() - START

    existing = {}
    for spec in specs:
        path = BRANCH_DIR / branch_name(spec)
        if path.exists():
            row = load_json(path); verify_result(row, spec); existing[spec["key"]] = row

    sentinels = choose_sentinels(roots, specs)
    for spec in sentinels:
        if spec["key"] in existing: continue
        row = finish_branch(snapshots[spec["root"]], spec, DEADLINE_EPOCH)
        atomic_json(BRANCH_DIR / branch_name(spec), row); existing[spec["key"]] = row
    sentinel_max = max(existing[s["key"]]["seconds"] for s in sentinels)
    remaining = [s for s in specs if s["key"] not in existing]
    observed_seconds = time.perf_counter() - START
    projected = observed_seconds + sentinel_max * len(remaining) / WORKERS * 1.5 + 300.0
    gate = {"preparation_seconds": prep_seconds, "sentinel_keys": [s["key"] for s in sentinels],
            "preparation_and_sentinel_seconds": observed_seconds,
            "sentinel_max_seconds": sentinel_max, "remaining_suffixes": len(remaining),
            "workers": WORKERS, "projected_total_seconds": projected,
            "hard_limit_seconds": MAX_SECONDS, "passed": projected <= MAX_SECONDS}
    atomic_json(ART / "cost_gate.json", gate)
    print(json.dumps({"pid": os.getpid(), "cost_gate": gate}, ensure_ascii=False), flush=True)
    if not gate["passed"]:
        raise RuntimeError("v2 cost gate failed before remaining batch")

    if remaining:
        with ProcessPoolExecutor(max_workers=WORKERS) as pool:
            futures = {pool.submit(finish_branch, snapshots[s["root"]], s, DEADLINE_EPOCH): s for s in remaining}
            for future in as_completed(futures):
                check_deadline(); spec = futures[future]; row = future.result(); verify_result(row, spec)
                path = BRANCH_DIR / branch_name(spec)
                if path.exists(): raise RuntimeError("branch file appeared during run")
                atomic_json(path, row); existing[spec["key"]] = row
                atomic_json(ART / "progress.json", {"completed_suffixes": len(existing),
                                                     "total_suffixes": len(specs),
                                                     "elapsed_seconds": time.perf_counter() - START})
    if len(existing) != MAX_SUFFIXES:
        raise RuntimeError("complete branch grid missing")

    root_map = {r["root"]: r for r in roots}; rows = []
    for spec in specs:
        row = copy.deepcopy(existing[spec["key"]]); base = baselines[str(spec["environment"])]
        row["feature"] = root_map[spec["root"]]["features"][spec["action"]]
        row["delta_D"] = row["metrics"]["D"] - base["D"]
        row["flow_delta"] = {f: row["metrics"]["flow_counts"][f] - base["flow_counts"][f]
                             for f in E.flow_ids()}
        row["clean_positive"] = bool(row["delta_D"] > 0 and min(row["flow_delta"].values()) >= 0)
        rows.append(row)
    positives = [r for r in rows if r["clean_positive"]]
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

    simple = {"ran": False, "passed": False, "reason": "stopped before simple-control coverage"}
    predictability = {"ran": False, "passed": False, "reason": "stopped before public predictability"}
    if material:
        positive_roots = sorted({r["root"] for r in positives})
        simple_rows = []
        for rid in positive_roots:
            env = pickle.loads(snapshots[rid]); obs = env.observation; actions = E.legal_actions(obs)
            best = max((r for r in positives if r["root"] == rid), key=lambda r: (r["delta_D"], -r["action"]))
            simple_rows.append({"root": rid, "best_clean_action": best["action"],
                                "window_work_action": actions.index(C.simple_control(obs, actions, "window_work")),
                                "short_planner_action": actions.index(C.short_planner(obs, actions))})
            check_deadline()
        for x in simple_rows:
            x["window_work_covers"] = x["window_work_action"] == x["best_clean_action"]
            x["short_planner_covers"] = x["short_planner_action"] == x["best_clean_action"]
        full_ww = bool(simple_rows) and all(x["window_work_covers"] for x in simple_rows)
        full_sp = bool(simple_rows) and all(x["short_planner_covers"] for x in simple_rows)
        simple = {"ran": True, "passed": not (full_ww or full_sp), "roots": simple_rows,
                  "window_work_full_coverage": full_ww, "short_planner_full_coverage": full_sp}
        if simple["passed"]:
            predictability = ridge_leave_one_environment(rows)

    passed = bool(material and simple.get("passed") and predictability.get("passed"))
    if not controllable: decision = "stop_no_cross_environment_clean_controllable_residual"
    elif not material: decision = "stop_below_E1_materiality_threshold"
    elif not simple.get("passed"): decision = "stop_covered_by_existing_simple_control"
    elif not predictability.get("passed"): decision = "stop_public_predictability_not_established"
    else: decision = "E1_pass_candidate_may_enter_E2_design"
    result = {"completed": True, "decision": decision, "E1_passed": passed,
              "root_count": len(roots), "root_action_count": sum(r["action_count"] for r in roots),
              "completed_suffixes": len(rows), "positive_roots": len({r["root"] for r in positives}),
              "positive_actions": len(positives), "positive_environments": positive_envs,
              "single_deviation_portfolio_gain_messages": portfolio_gain,
              "single_deviation_portfolio_gain_pp": portfolio_pp,
              "controllability_gate": controllable, "materiality_gate": material,
              "simple_control_gate": simple, "public_predictability_gate": predictability,
              "cost_gate": gate, "elapsed_seconds": time.perf_counter() - START,
              "workers": WORKERS, "training_updates": 0, "optimizer_constructions": 0,
              "development_opened": False, "confirmation_unsealed": False,
              "v1_failure_seconds_preserved": 1200.3442977000013}
    atomic_json(ART / "analysis.json", result); write_report(result)
    atomic_json(ART / "stop_record.json", {"status": "completed", "decision": decision,
                                           "elapsed_seconds": result["elapsed_seconds"],
                                           "completed_suffixes": len(rows), "hard_limits_respected": True})
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        if ART.exists():
            atomic_json(ART / "stop_record.json", {"status": "failed", "error": repr(exc),
                                                    "elapsed_seconds": time.perf_counter() - START,
                                                    "preserved_branch_files": len(list(BRANCH_DIR.glob("*.json"))) if BRANCH_DIR.exists() else 0,
                                                    "no_automatic_retry": True})
        raise
