from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
BASE = ROOT / "r20_6g_tsn/research/thesis_candidate_r3_e0_e1_long_running_v1.py"
FAIR = ROOT / "r20_6g_tsn/research/thesis_candidate_r3_e1_static_fairness_audit_v1.py"
PROTOCOL = ROOT / "r20_6g_tsn/docs/THESIS_CANDIDATE_R3_E1_STATIC_EXACT_GRID_AUDIT_PROTOCOL_20261019.md"
OUT = ROOT / "r20_6g_tsn/artifacts/thesis_candidate_r3_e1_static_exact_grid_audit_v1"


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


m = load("r3_static_grid_base", BASE)
m.FRAME_BUDGET = 10
m.actions_for.cache_clear()
f = load("r3_static_grid_fair", FAIR)
f.m.FRAME_BUDGET = 10
f.m.actions_for.cache_clear()


def exact_metrics(policy) -> dict:
    dist = {}
    for mode, pm in ((0, 0.75), (1, 0.25)):
        for radio in (0, 1):
            pr = m.GOOD_EMISSION[mode] if radio else 1.0 - m.GOOD_EMISSION[mode]
            dist[(0, mode, radio, 10)] = pm * pr
    total_cost = 0.0
    total_service = np.zeros(len(m.FLOW_NAMES), dtype=float)
    steps, burn, counted = 4000, 400, 0
    for t in range(steps):
        if t >= burn:
            counted += 1
        nxt = defaultdict(float)
        for (ph, mode, radio, budget), mass in dist.items():
            action = policy.choose(ph, radio, budget, np.zeros(len(m.FLOW_NAMES)))
            cost = m.action_cost(action)
            if t >= burn:
                total_cost += mass * cost
                for i in range(len(m.FLOW_NAMES)):
                    total_service[i] += mass * m.timely_probability(i, radio, "wide" if ph < 2 else "tight", i in action)
            next_ph = (ph + 1) % m.FRAME
            next_budget = 10 if next_ph == 0 else budget - cost
            for next_mode in (0, 1):
                pm = m.MODE_TRANSITION[mode, next_mode]
                for next_radio in (0, 1):
                    pr = m.GOOD_EMISSION[next_mode] if next_radio else 1.0 - m.GOOD_EMISSION[next_mode]
                    nxt[(next_ph, next_mode, next_radio, next_budget)] += mass * pm * pr
        dist = dict(nxt)
    rates = total_service / counted
    margins = rates - m.TARGETS
    return {
        "rates": rates.tolist(), "margins": margins.tolist(),
        "common_margin": float(np.min(margins)), "strict_feasible": bool(np.min(margins) >= -1e-10),
        "bytes_per_slot": float(total_cost / counted),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=False)
    rows = []
    for price in m.PRICE_GRID:
        for weights in m.STATIC_CLASS_WEIGHTS:
            metrics = exact_metrics(f.FairStaticPolicy(price, weights))
            rows.append({"config": {"price": price, "weights": list(weights)}, **metrics})
    feasible = [r for r in rows if r["strict_feasible"]]
    best_feasible = min(feasible, key=lambda r: r["bytes_per_slot"]) if feasible else None
    best_margin = max(rows, key=lambda r: (r["common_margin"], -r["bytes_per_slot"]))
    if best_feasible is None:
        decision = "RESTORE_STOP_SIMPLE_ADAPTATION_COVERS"
    else:
        vq_cost = 2.468890625
        saved = best_feasible["bytes_per_slot"] - vq_cost
        relative = saved / best_feasible["bytes_per_slot"]
        decision = "KEEP_STOP_VQ_ROLE_AFTER_BASELINE_REPAIR" if not (saved >= 0.05 and relative >= 0.02) else "RESTORE_PARENT_VQ_GATE"
    result = {
        "schema": "thesis-candidate-r3-e1-static-exact-grid-audit-v1",
        "rows": rows,
        "strict_feasible_count": len(feasible),
        "best_feasible": best_feasible,
        "best_common_margin": best_margin,
        "decision": decision,
    }
    (OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    report = [
        "# 候选 R3 公平静态网格精确期望审计", "", f"最终审计判定：**{decision}**", "",
        f"- 严格可行策略数：`{len(feasible)}/32`。",
        f"- 最大共同合同余量：`{best_margin['common_margin']:.9f}`；对应字节/时隙：`{best_margin['bytes_per_slot']:.9f}`。",
        f"- 最佳严格可行策略：`{json.dumps(best_feasible, ensure_ascii=False) if best_feasible else '无'}`。", "",
    ]
    (OUT / "REPORT.md").write_text("\n".join(report), encoding="utf-8")
    manifest = {
        "protocol": {"path": str(PROTOCOL.relative_to(ROOT)), "sha256": sha256(PROTOCOL)},
        "script": {"path": str(HERE.relative_to(ROOT)), "sha256": sha256(HERE)},
        "base": {"path": str(BASE.relative_to(ROOT)), "sha256": sha256(BASE)},
        "fair_policy": {"path": str(FAIR.relative_to(ROOT)), "sha256": sha256(FAIR)},
        "outputs": {"results.json": sha256(OUT / "results.json"), "REPORT.md": sha256(OUT / "REPORT.md")},
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"decision": decision, "strict_feasible_count": len(feasible), "best_common_margin": best_margin}, ensure_ascii=False))


if __name__ == "__main__":
    main()
