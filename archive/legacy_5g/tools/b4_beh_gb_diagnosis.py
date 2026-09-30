"""B4: BeH 5G-side GB-inversion diagnosis + single-variable controls (2026-08-06).

背景 (双轨声明 §5-4):
  R66 校准轨 Fig.6/7 唯一 FAIL = BeH peak 76.60% vs 论文 "~100%" (L2095-2099
  "more than about one and six times", 定性读图值). R62 诊断根因: BeH GB 成功率
  26.0% < PoH 38.2% (倒置) —— 与论文机制叙述矛盾: 论文 L639-641/L2102-2103 称
  "GB-NOMA can avoid collisions occurred during random access", 即 GB 重传应
  在高碰撞场景 (BeH 碰撞率 69.8% vs PoH 54.9%) 更有效而非更差.

机理假设 (本工具 Part A 检验):
  当前实现 gb_assignment_mode="noma_round_robin" 将 polled GB 流按 i % num_rbs
  轮转到 4 个 RB, 同 RB 多流做 SIC (partial_sic 0.80, 解码失败即 break). Beta
  突发使 GB 尝试聚集在少数子帧 → 单子帧 polled 密度高 → 每 RB 5-6 流 → 最强流
  SINR ≈ P/(5P+N) 仍可能低于阈值 → SIC 链整组断裂; Poisson 均匀 → 密度低 →
  成功率高. 即 GB 成功率被"负载聚集度"而非物理信道决定.

Part B 单变量对照 (每个变体有明确论文依据标注, 非数值搜索):
  baseline   : 当前校准轨 heavy 配置 (partial_sic 0.80, collision_only, round_robin)
  full_sic   : gb_sic_mode="full_sic" —— 论文 Algorithm 2 字面 (解码后全额减功率)
  filter_all : gb_failure_filter="all" —— 论文 Algorithm 1 字面
               ("if not successfully transmitted", 含 SINR 失败)
  orthogonal : gb_assignment_mode="orthogonal" —— 解释候选 (polled GB 独占
               (slot,RB), 对应 "GB 避免碰撞" 的强解读; R63 曾试, 当时 PoH 过冲)

约束 (用户铁律 + 双轨声明): 不许回退已达标 3q (BeL/PoL/PoH, PoH 仅 +2.95pp 余量);
不采纳任何"仅因更接近论文值"的旋钮; 论文字面变体若回退 3q 则记录为双轨差距测量.

RNG 对齐: 每个 combo 在变体循环前保存 RNG 状态, 每个变体运行前恢复 →
各变体看到完全相同的流到达/信道/agent 决策序列, 差异仅来自被改变的单个参数.

用法 (沙箱内冒烟): C:/Users/KPP/miniconda3/envs/myenv/python.exe archive/legacy_5g/tools/b4_beh_gb_diagnosis.py --quick
生产 (经 schtasks): C:/Users/KPP/miniconda3/envs/myenv/python.exe archive/legacy_5g/tools/b4_beh_gb_diagnosis.py \
    --subframes 1000 --runs 3 --out artifacts/legacy_5g/logs/b4_beh_diagnosis.json
"""

from __future__ import annotations

import sys as _repo_sys
from pathlib import Path as _RepoPath
_REPO_ROOT = _RepoPath(__file__).resolve().parents[3]
for _path in (_REPO_ROOT, _REPO_ROOT / "extensions/legacy_5g/tools", _REPO_ROOT / "archive/legacy_5g/tools"):
    if str(_path) not in _repo_sys.path:
        _repo_sys.path.insert(0, str(_path))
from extensions.legacy_5g.paths import tool_path

import argparse
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from reproduction.entrypoints import generate_paper_figures_v2 as gp  # noqa: E402
from reproduction.core.mcg_gf_noma_v3 import (  # noqa: E402
    GBEnhancedMCGGFNOMA,
    _reserved_ctu_capacity,
)
from reproduction.scoring import improvement_metrics, normalized_abs_error  # noqa: E402

PAPER_TARGETS = {
    "beta_light": 13.71,
    "poisson_light": 8.68,
    "poisson_heavy": 40.13,
    "beta_heavy": None,  # 定性 "~100" ("more than about one time")
}

# 变体定义: name -> (param overrides, 论文依据)
VARIANTS = {
    "baseline": (
        {},
        "当前校准轨 heavy 配置 (partial_sic f=0.80 / collision_only / "
        "noma_round_robin / polling 4.0)",
    ),
    "full_sic": (
        {"gb_sic_mode": "full_sic"},
        "论文 Algorithm 2 字面: SIC 解码成功后从接收信号中减去该流全部功率",
    ),
    "filter_all": (
        {"gb_failure_filter": "all"},
        "论文 Algorithm 1 字面: 'if not successfully transmitted' 含全部失败原因",
    ),
    "orthogonal": (
        {"gb_assignment_mode": "orthogonal"},
        "解释候选: 'GB-NOMA can avoid collisions' 强读 —— polled 流独占 (slot,RB)",
    ),
}

POLLED_BINS = [(1, 4), (5, 8), (9, 16), (17, 24), (25, 10**9)]


class GBStatsSink:
    """收集 _process_gb_retransmission_shared 逐次调用的密度/成功统计."""

    def __init__(self) -> None:
        self.calls: list = []

    def wrap(self, fn):
        sink = self

        def wrapper(framework, eligible_pairs, current_subframe,
                    total_reserved_slots, cg_config=None):
            cap = _reserved_ctu_capacity(
                framework.params, total_reserved_slots,
                (cg_config or {}).get("ctu_count", 0),
                (cg_config or {}).get("mcg_ctu_slots", 1),
                (cg_config or {}).get("total_slot_count", 0),
            )
            results, success_ids, failed = fn(
                framework, eligible_pairs, current_subframe,
                total_reserved_slots, cg_config)
            sink.calls.append({
                "subframe": current_subframe,
                "eligible": len(eligible_pairs),
                "capacity": cap,
                "polled": min(len(eligible_pairs), cap),
                "success": len(success_ids),
            })
            return results, success_ids, failed

        return wrapper


def install_hook(sink: GBStatsSink):
    original = GBEnhancedMCGGFNOMA._process_gb_retransmission_shared
    GBEnhancedMCGGFNOMA._process_gb_retransmission_shared = sink.wrap(original)
    return original


def uninstall_hook(original) -> None:
    GBEnhancedMCGGFNOMA._process_gb_retransmission_shared = original


def run_variant(distribution: str, scenario: str, overrides: dict,
                subframes: int, runs: int, sink: GBStatsSink | None):
    """单变体运行: make_sim(calibration) → 覆盖参数 → agent 轨 5G 对比."""
    sim = gp.make_sim(
        num_devices=gp.scenario_devices(scenario),
        num_subframes=subframes,
        distribution=distribution,
        scenario=scenario,
        t_sub=gp.paper_t_sub(distribution, scenario),
        config_track="calibration",
    )
    for key, value in overrides.items():
        setattr(sim.params, key, value)
    sim.params.cmappo_action_projection_mode = "paper_dynamic_repetition"
    from reproduction.core.cmappo_v3 import CMAPPOAgent, PPOConfig
    model_path = gp.agent_model_path("artifacts/legacy_5g/models", scenario, distribution,
                                     "calibration")
    agent = CMAPPOAgent(PPOConfig())
    agent.load(str(model_path))
    if sink is not None:
        sink.calls.clear()
    raw = sim.run_5g_side_comparison_with_agent(agent, num_runs=runs)
    return raw


def summarize_bins(calls: list) -> dict:
    out = {}
    for lo, hi in POLLED_BINS:
        sel = [c for c in calls if lo <= c["polled"] <= hi]
        if not sel:
            out[f"{lo}-{hi if hi < 10**9 else 'inf'}"] = None
            continue
        polled = sum(c["polled"] for c in sel)
        succ = sum(c["success"] for c in sel)
        out[f"{lo}-{hi if hi < 10**9 else 'inf'}"] = {
            "n_calls": len(sel),
            "polled": polled,
            "success": succ,
            "gb_rate_pct": 100.0 * succ / max(1, polled),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subframes", type=int, default=1000)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--quick", action="store_true",
                    help="冒烟: 200sf x 1run, 仅 heavy 两组合")
    ap.add_argument("--skip-controls", action="store_true",
                    help="只跑 Part A 机理诊断")
    ap.add_argument("--out", default=str(ROOT / "artifacts/legacy_5g/logs" / "b4_beh_diagnosis.json"))
    args = ap.parse_args()

    subframes, runs = args.subframes, args.runs
    combos = [("beta", "heavy"), ("poisson", "heavy"),
              ("beta", "light"), ("poisson", "light")]
    if args.quick:
        subframes, runs = 200, 1
        combos = [("beta", "heavy"), ("poisson", "heavy")]

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "subframes": subframes,
        "runs": runs,
        "config_track": "calibration",
        "track": "agent",
        "variants": {name: {"overrides": ov, "paper_basis": basis}
                     for name, (ov, basis) in VARIANTS.items()},
    }

    # ---------- Part A: 机理诊断 (baseline 配置 + 统计钩子) ----------
    print("=" * 72)
    print("Part A: GB density mechanism diagnosis (baseline calibration)")
    print("=" * 72)
    part_a = {}
    for distribution, scenario in [("beta", "heavy"), ("poisson", "heavy")]:
        key = f"{distribution}_{scenario}"
        sink = GBStatsSink()
        original = install_hook(sink)
        try:
            rng_np = np.random.get_state()
            rng_py = random.getstate()
            raw = run_variant(distribution, scenario, {}, subframes, runs, sink)
        finally:
            uninstall_hook(original)
        np.random.set_state(rng_np)
        random.seed()  # 不恢复 python rng 避免污染后续; 下面每 combo 重新快照
        calls = list(sink.calls)
        m = improvement_metrics(raw, peak_window_mode="paper_peak")
        total_polled = sum(c["polled"] for c in calls)
        total_succ = sum(c["success"] for c in calls)
        total_elig = sum(c["eligible"] for c in calls)
        # 逐子帧候选聚集度 (以每次调用的 eligible 近似; 多 CG 时同子帧多次调用)
        per_sf: dict = {}
        for c in calls:
            per_sf[c["subframe"]] = per_sf.get(c["subframe"], 0) + c["eligible"]
        sf_vals = np.array(list(per_sf.values())) if per_sf else np.array([0])
        entry = {
            "peak_improvement_pct": m["peak"],
            "overall_improvement_pct": m["overall"],
            "gb_rate_pct": 100.0 * total_succ / max(1, total_polled),
            "eligible": total_elig,
            "polled": total_polled,
            "success": total_succ,
            "capacity_util_pct": 100.0 * total_polled / max(1, total_elig),
            "per_sf_eligible_mean": float(sf_vals.mean()),
            "per_sf_eligible_p95": float(np.percentile(sf_vals, 95)),
            "per_sf_eligible_max": float(sf_vals.max()),
            "burstiness_max_over_mean": float(sf_vals.max() / max(1e-9, sf_vals.mean())),
            "density_bins": summarize_bins(calls),
        }
        part_a[key] = entry
        print(f"\n[{key}] peak={m['peak']:.2f}% overall={m['overall']:.2f}% "
              f"GB_rate={entry['gb_rate_pct']:.1f}% capUtil={entry['capacity_util_pct']:.1f}%")
        print(f"  per-sf eligible: mean={entry['per_sf_eligible_mean']:.1f} "
              f"p95={entry['per_sf_eligible_p95']:.0f} max={entry['per_sf_eligible_max']:.0f} "
              f"(max/mean={entry['burstiness_max_over_mean']:.1f})")
        for bname, b in entry["density_bins"].items():
            if b is None:
                print(f"  polled/RB-call {bname:>9}: (no calls)")
            else:
                print(f"  polled/RB-call {bname:>9}: calls={b['n_calls']:>5} "
                      f"polled={b['polled']:>6} GB_rate={b['gb_rate_pct']:.1f}%")
    payload["part_a_mechanism"] = part_a

    if args.skip_controls:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                                  encoding="utf-8")
        print(f"\n结果已保存: {args.out}")
        return 0

    # ---------- Part B: 单变量对照 ----------
    print("\n" + "=" * 72)
    print("Part B: single-variable controls (RNG-aligned across variants)")
    print("=" * 72)
    part_b: dict = {name: {} for name in VARIANTS}
    for distribution, scenario in combos:
        key = f"{distribution}_{scenario}"
        rng_np = np.random.get_state()
        rng_py = random.getstate()
        for vname, (overrides, _basis) in VARIANTS.items():
            np.random.set_state(rng_np)
            random.setstate(rng_py)
            print(f"\n[{key}] variant={vname} overrides={overrides or '{}'}")
            raw = run_variant(distribution, scenario, overrides,
                              subframes, runs, None)
            m = improvement_metrics(raw, peak_window_mode="paper_peak")
            part_b[vname][key] = {
                "peak": m["peak"],
                "overall": m["overall"],
                "peak_scg": m.get("peak_scg"),
            }
            tgt = PAPER_TARGETS.get(key)
            tgt_txt = f"{tgt:.2f}" if tgt is not None else "~100q"
            print(f"  peak={m['peak']:.2f}% (paper {tgt_txt}%) "
                  f"overall={m['overall']:.2f}%")

    # 汇总: 3q NormL1 + 回退检查
    print("\n" + "=" * 72)
    summary = {}
    for vname in VARIANTS:
        norm = 0.0
        n = 0
        for key, tgt in PAPER_TARGETS.items():
            if tgt is None or key not in part_b[vname]:
                continue
            norm += normalized_abs_error(part_b[vname][key]["peak"], tgt)
            n += 1
        summary[vname] = {"norm_l1_3q": norm / n if n else None,
                          "combos": part_b[vname]}
    header = f"{'variant':<12}" + "".join(f"{k:>16}" for k in PAPER_TARGETS)
    print(header)
    for vname in VARIANTS:
        row = f"{vname:<12}"
        for key in PAPER_TARGETS:
            val = part_b[vname].get(key, {}).get("peak")
            row += f"{(f'{val:.2f}' if val is not None else '-'):>16}"
        print(row)
    tgt_row = f"{'paper':<12}"
    for key, tgt in PAPER_TARGETS.items():
        tgt_row += f"{(f'{tgt:.2f}' if tgt is not None else '~100q'):>16}"
    print(tgt_row)
    for vname, s in summary.items():
        nl = s["norm_l1_3q"]
        print(f"NormL1(3q) {vname:<12} = {nl:.4f}" if nl is not None else
              f"NormL1(3q) {vname:<12} = n/a")
    base = summary["baseline"]
    for vname, s in summary.items():
        if vname == "baseline":
            continue
        regs = []
        for key in ("beta_light", "poisson_light", "poisson_heavy"):
            if key not in base["combos"] or key not in s["combos"]:
                continue
            b_err = abs(base["combos"][key]["peak"] - PAPER_TARGETS[key])
            v_err = abs(s["combos"][key]["peak"] - PAPER_TARGETS[key])
            if v_err > max(b_err, 5.0):
                regs.append(f"{key} {b_err:.2f}->{v_err:.2f}pp")
        verdict = "REGRESSES 3q: " + ", ".join(regs) if regs else "no 3q regression"
        print(f"[constraint] {vname:<12}: {verdict}")
    payload["part_b_controls"] = summary

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                        encoding="utf-8")
    print(f"\n结果已保存: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
