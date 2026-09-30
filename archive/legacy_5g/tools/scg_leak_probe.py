"""定位 agent 路径 SCG RNG 泄漏点 (R67c 采纳调试, 2026-08-06).

实验: 同一进程内跑两遍 poisson_light agent case (80sf, seed=42):
  pass A: 当前生产代码原样;
  pass B: 与 pass A 完全相同, 但 frameworks['scg'].process_subframe 外包一层,
          在真实 SCG 运行后额外消耗 7 次 np.random (模拟 K-rep 新增抽取)。
每个子帧记录 generate_flows 入口的 RNG 状态哈希。
若隔离正确: 两遍的状态哈希序列、gb/mcg/flow_counts 必须逐位一致
(额外消耗全部落在隔离恢复点之前)。任何首个发散子帧即泄漏证据。
"""
from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from reproduction.entrypoints.generate_paper_figures_v2 import (  # noqa: E402
    agent_model_path,
    get_config_track,
    make_sim,
    paper_t_sub,
    scenario_devices,
)

DISTRIBUTION, SCENARIO = "poisson", "light"
NUM_SUBFRAMES = 80
SEED = 42


def state_hash() -> str:
    s = np.random.get_state()
    raw = s[1].tobytes() + str(s[2]).encode() + str(s[0]).encode()
    return hashlib.md5(raw).hexdigest()[:12]


def build_sim():
    sim = make_sim(
        num_devices=scenario_devices(SCENARIO),
        num_subframes=NUM_SUBFRAMES,
        distribution=DISTRIBUTION,
        scenario=SCENARIO,
        t_sub=paper_t_sub(DISTRIBUTION, SCENARIO),
        fig67_assumption_profile="paper_public",
        config_track="calibration",
    )
    sim.params.cmappo_action_projection_mode = "paper_dynamic_repetition"
    return sim


def run_pass(label: str, poison_scg: bool) -> dict:
    from reproduction.core.cmappo_v3 import CMAPPOAgent, PPOConfig
    from reproduction.core.simulation_v4 import FullSimulationV4

    # seed BEFORE make_sim: FlowGenerator._generate_devices consumes np.random
    np.random.seed(SEED)
    sim = build_sim()
    applied = get_config_track().strip().lower()
    model_path = agent_model_path("artifacts/legacy_5g/models", SCENARIO, DISTRIBUTION, applied)
    agent = CMAPPOAgent(PPOConfig())
    agent.load(str(model_path))

    gen_hashes = []
    probe_points = {}
    orig_generate = sim.flow_generator.generate_flows

    def traced_generate(sf, n):
        gen_hashes.append(state_hash())
        return orig_generate(sf, n)

    sim.flow_generator.generate_flows = traced_generate

    from reproduction.core.cmappo_v3 import CMAPPOAgent as _CA
    orig_select = _CA.select_actions

    def traced_select(self, observations, deterministic=False):
        if len(gen_hashes) == 1 and "select_before_sf0" not in probe_points:
            probe_points["select_before_sf0"] = state_hash()
        res = orig_select(self, observations, deterministic)
        if "select_before_sf0" in probe_points and \
                "select_after_sf0" not in probe_points:
            probe_points["select_after_sf0"] = state_hash()
        return res

    _CA.select_actions = traced_select

    from reproduction.core.mcg_gf_noma_v3 import (GBEnhancedMCGGFNOMA, MCGGFNOMANoGB,
                                SCGGFNOMA)
    wrap_points = {
        GBEnhancedMCGGFNOMA: ("gb_before_sf0", "gb_after_sf0"),
        MCGGFNOMANoGB: ("mcg_before_sf0", "mcg_after_sf0"),
        SCGGFNOMA: ("scg_before_sf0", "scg_after_sf0"),
    }
    originals = {}
    for cls, (bk, ak) in wrap_points.items():
        originals[cls] = cls.process_subframe

        def make_wrapper(cls, bk, ak):
            orig = originals[cls]

            def wrapper(self, devices, flows, sf, *extra):
                if len(gen_hashes) == 1 and bk not in probe_points:
                    probe_points[bk] = state_hash()
                res = orig(self, devices, flows, sf, *extra)
                if bk in probe_points and ak not in probe_points:
                    probe_points[ak] = state_hash()
                return res

            return wrapper

        cls.process_subframe = make_wrapper(cls, bk, ak)

    try:
        if poison_scg:
            real_scg = SCGGFNOMA.process_subframe

            def poisoned(self, devices, flows, sf, *extra):
                res = real_scg(self, devices, flows, sf, *extra)
                np.random.uniform(size=7)
                return res

            SCGGFNOMA.process_subframe = poisoned

        np.random.seed(SEED)
        raw = sim.run_5g_side_comparison_with_agent(agent, num_runs=1)
    finally:
        for cls in wrap_points:
            cls.process_subframe = originals[cls]
        _CA.select_actions = orig_select

    return {
        "label": label,
        "gen_hashes": gen_hashes,
        "probe_points": probe_points,
        "gb": [int(v) for v in raw["gb_enhanced"][0]],
        "mcg": [int(v) for v in raw["mcg_no_gb"][0]],
        "scg": [int(v) for v in raw["scg"][0]],
        "flow_counts": [int(v) for v in raw["flow_counts"][0]],
    }


def main() -> int:
    a = run_pass("A_plain", poison_scg=False)
    b = run_pass("B_poisoned_scg", poison_scg=True)
    c = run_pass("C_plain_again", poison_scg=False)

    def pair_summaries(x, y):
        out = {}
        for key in ("gen_hashes", "flow_counts", "gb", "mcg", "scg"):
            xv, yv = x[key], y[key]
            diff = [i for i, (p, q) in enumerate(zip(xv, yv)) if p != q]
            out[key] = {"first_diff": diff[0] if diff else None,
                        "n_diff": len(diff)}
            if diff:
                i = diff[0]
                out[key]["at_first_diff"] = {"index": i, "X": xv[i], "Y": yv[i]}
        return out

    out = {
        "totals": {"A": {k: sum(a[k]) for k in ("gb", "mcg", "scg")},
                   "B": {k: sum(b[k]) for k in ("gb", "mcg", "scg")},
                   "C": {k: sum(c[k]) for k in ("gb", "mcg", "scg")}},
        "A_vs_C_determinism": pair_summaries(a, c),
        "A_vs_B_isolation": pair_summaries(a, b),
    }
    for pair_name, x, y in (("A_vs_C", a, c), ("A_vs_B", a, b)):
        keys = ["select_before_sf0", "select_after_sf0", "gb_before_sf0",
                "gb_after_sf0", "mcg_before_sf0", "mcg_after_sf0",
                "scg_before_sf0", "scg_after_sf0"]
        out[f"{pair_name}_probe_points"] = {
            k: {"X": x["probe_points"].get(k), "Y": y["probe_points"].get(k),
                "same": x["probe_points"].get(k) == y["probe_points"].get(k)}
            for k in keys
        }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    Path(ROOT / "artifacts/legacy_5g/logs" / "scg_leak_probe.json").write_text(
        json.dumps({"A": a, "B": b, "C": c, "summary": out}, indent=2),
        encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
