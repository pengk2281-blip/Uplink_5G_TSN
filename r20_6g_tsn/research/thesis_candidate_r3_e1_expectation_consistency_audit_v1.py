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
PROTOCOL = ROOT / "r20_6g_tsn/docs/THESIS_CANDIDATE_R3_E1_EXPECTATION_CONSISTENCY_AUDIT_PROTOCOL_20261019.md"
OUT = ROOT / "r20_6g_tsn/artifacts/thesis_candidate_r3_e1_expectation_consistency_audit_v1"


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


m = load("r3_expectation_base", BASE)
m.FRAME_BUDGET = 10
m.actions_for.cache_clear()
f = load("r3_expectation_fair", FAIR)
f.m.FRAME_BUDGET = 10
f.m.actions_for.cache_clear()


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=False)
    policy = f.FairStaticPolicy(0.025, (1.0, 1.0))
    # Start mode in its exact stationary distribution and radio from the mode emission.
    dist: dict[tuple[int, int, int, int], float] = {}
    for mode, pm in ((0, 0.75), (1, 0.25)):
        for radio in (0, 1):
            pr = m.GOOD_EMISSION[mode] if radio else 1.0 - m.GOOD_EMISSION[mode]
            dist[(0, mode, radio, 10)] = pm * pr

    total_cost = 0.0
    total_service = np.zeros(len(m.FLOW_NAMES), dtype=float)
    steps = 40000
    burn = 4000
    counted = 0
    max_mass_error = 0.0
    for t in range(steps):
        if t >= burn:
            counted += 1
        nxt: dict[tuple[int, int, int, int], float] = defaultdict(float)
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
        max_mass_error = max(max_mass_error, abs(sum(dist.values()) - 1.0))

    rates = total_service / counted
    cost = total_cost / counted
    result = {
        "schema": "thesis-candidate-r3-e1-expectation-consistency-audit-v1",
        "policy": {"price": 0.025, "weights": [1.0, 1.0], "tie_break": "within_class_slot_parity_rotation"},
        "steps": steps,
        "burn": burn,
        "expected_rates": rates.tolist(),
        "margins": (rates - m.TARGETS).tolist(),
        "strict_feasible": bool(np.min(rates - m.TARGETS) >= -1e-12),
        "expected_bytes_per_slot": float(cost),
        "max_probability_mass_error": max_mass_error,
        "cmdp_reported_lower_bound": 2.206965533113374,
        "contradicts_cmdp_if_strict_feasible": bool(np.min(rates - m.TARGETS) >= -1e-12 and cost < 2.206965533113374 - 1e-9),
    }
    (OUT / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    report = [
        "# 候选 R3 精确期望一致性审计结果", "",
        f"- 严格可行：`{result['strict_feasible']}`",
        f"- 精确期望及时率：`{', '.join(f'{x:.9f}' for x in rates)}`",
        f"- 精确期望副本字节/时隙：`{cost:.9f}`",
        f"- 与 CMDP 下界矛盾：`{result['contradicts_cmdp_if_strict_feasible']}`",
        f"- 最大概率质量误差：`{max_mass_error:.3e}`", "",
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
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
