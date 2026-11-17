from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
BASE = ROOT / "r20_6g_tsn/research/thesis_candidate_r3_e0_e1_long_running_v1.py"
PROTOCOL = ROOT / "r20_6g_tsn/docs/THESIS_CANDIDATE_R3_E1_STATIC_FAIRNESS_AUDIT_PROTOCOL_20261019.md"
PARENT = ROOT / "r20_6g_tsn/artifacts/thesis_candidate_r3_e0_e1_long_running_v1_1/results.json"
OUT = ROOT / "r20_6g_tsn/artifacts/thesis_candidate_r3_e1_static_fairness_audit_v1"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


spec = importlib.util.spec_from_file_location("thesis_candidate_r3_v1_base_fairness", BASE)
if spec is None or spec.loader is None:
    raise RuntimeError("cannot load frozen V1 implementation")
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)
m.FRAME_BUDGET = 10
m.actions_for.cache_clear()


def fair_choose(scores: np.ndarray, budget_left: int, t: int) -> tuple[int, ...]:
    candidates = []
    for action in m.actions_for(len(m.FLOW_NAMES), budget_left):
        score = float(sum(scores[i] for i in action))
        candidates.append((score, m.action_cost(action), action))
    max_score = max(x[0] for x in candidates)
    tied = [x for x in candidates if abs(x[0] - max_score) <= 1e-12]
    min_cost = min(x[1] for x in tied)
    tied = [x for x in tied if x[1] == min_cost]
    rotate = t % 2
    order = (rotate, 1 - rotate, 2 + rotate, 3 - rotate)
    rank = {flow: pos for pos, flow in enumerate(order)}
    return min((x[2] for x in tied), key=lambda action: tuple(sorted(rank[i] for i in action)))


class FairStaticPolicy(m.Policy):
    name = "fair_static"

    def __init__(self, price: float, weights: tuple[float, float]):
        self.price = price
        self.weights = weights

    def choose(self, t: int, radio: int, budget_left: int, q: np.ndarray) -> tuple[int, ...]:
        gains = m.marginal_gains(t, radio)
        scores = np.asarray([
            self.weights[m.FLOW_CLASSES[i]] * gains[i] - self.price * m.FLOW_COSTS[i]
            for i in range(len(m.FLOW_NAMES))
        ])
        return fair_choose(scores, budget_left, t)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=False)
    dev_tapes = [m.make_tape(seed) for seed in m.DEV_SEEDS]
    eval_tapes = [m.make_tape(seed) for seed in m.EVAL_SEEDS]
    configs = []
    for price in m.PRICE_GRID:
        for weights in m.STATIC_CLASS_WEIGHTS:
            config = {"price": price, "weights": list(weights)}
            configs.append((config, lambda p=price, w=weights: FairStaticPolicy(p, w)))
    tuning = m.tune_family("fair_static", configs, dev_tapes)
    selected = tuning["selected"]["config"]
    factory = lambda: FairStaticPolicy(selected["price"], tuple(selected["weights"]))
    rows = [m.simulate(tape, factory) for tape in eval_tapes]
    summary = m.aggregate(rows)

    parent = json.loads(PARENT.read_text(encoding="utf-8"))
    vq = parent["evaluation"]["vq_dpp"]["summary"]
    if summary["feasible"] and vq["feasible"]:
        saved = summary["mean_bytes_per_slot"] - vq["mean_bytes_per_slot"]
        rel = saved / summary["mean_bytes_per_slot"] if summary["mean_bytes_per_slot"] else 0.0
    else:
        saved = None
        rel = None
    vq_gate_after_repair = bool(
        (vq["feasible"] and not summary["feasible"])
        or (vq["feasible"] and summary["feasible"] and saved is not None and saved >= 0.05 and rel >= 0.02)
    )
    decision = "KEEP_PARENT_STOP_SIMPLE_ADAPTATION_COVERS" if vq_gate_after_repair else "STOP_VQ_ROLE_AFTER_BASELINE_REPAIR"
    result = {
        "schema": "thesis-candidate-r3-e1-static-fairness-audit-v1",
        "selected": selected,
        "development": tuning,
        "evaluation": {"summary": summary, "per_tape": rows},
        "parent_vq_summary": vq,
        "vq_savings_vs_fair_static": {"absolute": saved, "relative": rel},
        "vq_gate_after_repair": vq_gate_after_repair,
        "decision": decision,
    }
    (OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    report = [
        "# 候选 R3 无 VQ 静态基线公平性审计结果", "", f"判定：**{decision}**", "",
        f"- 选定参数：`{json.dumps(selected, ensure_ascii=False)}`",
        f"- 公平静态可行：`{summary['feasible']}`；平均副本字节/时隙：`{summary['mean_bytes_per_slot']:.6f}`；最差平均合同余量：`{summary['mean_common_margin']:.6f}`。",
        f"- VQ-DPP可行：`{vq['feasible']}`；平均副本字节/时隙：`{vq['mean_bytes_per_slot']:.6f}`。",
        f"- 修复后 VQ 门：`{vq_gate_after_repair}`。", "",
        "本审计只修复同类同分的固定编号饥饿，不使用VQ或历史服务率。它不改写V1.1原始输出。", "",
    ]
    (OUT / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    manifest = {
        "protocol": {"path": str(PROTOCOL.relative_to(ROOT)), "sha256": sha256(PROTOCOL)},
        "script": {"path": str(HERE.relative_to(ROOT)), "sha256": sha256(HERE)},
        "parent": {"path": str(PARENT.relative_to(ROOT)), "sha256": sha256(PARENT)},
        "outputs": {"results.json": sha256(OUT / "results.json"), "REPORT.md": sha256(OUT / "REPORT.md")},
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"decision": decision, "summary": summary}, ensure_ascii=False))


if __name__ == "__main__":
    main()
