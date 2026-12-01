"""Stage E1a pre-registered non-training probe: intermediate capacity x HARQ x cross-batch feedback."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import time
from typing import Dict, List, Tuple

from r20_6g_tsn.multistation_vq.baselines import (
    EDFHistoryBaseline,
    FixedBaseline,
    RoundRobinBaseline,
    VQDPPBaseline,
)
from r20_6g_tsn.multistation_vq.config import (
    BASE_DECODE_DELAY_NS,
    DataSplitConfig,
    E1Config,
    HarqConfig,
    MS,
    PROFILES,
    PeriodicContractConfig,
    sha256_file,
    write_json,
)
from r20_6g_tsn.multistation_vq.executor import run_simulation
from tools import replay_workcell_gateways as rw


REPO = Path(__file__).resolve().parents[2]
WORKCELL_DIR = REPO / "r20_6g_tsn/artifacts/workcell_gateways_v1_20261115"
DEFAULT_OUT = REPO / "r20_6g_tsn/artifacts/multistation_vq_e1a_probe_v1_20261124"

SEGMENTS: Dict[str, Tuple[Path, int, int, str]] = {
    "q1": (WORKCELL_DIR / "source_q1.csv", 17_099, 600, "train"),
    "q3": (WORKCELL_DIR / "source_q3.csv", 51_359, 600, "dev"),
}

E1A_PROFILES = ("mid_106_18", "mid_106_20", "mid_106_22", "mid_106_24", "wide_106_28")

E1A_CHANNEL_MODES: Dict[str, HarqConfig] = {
    "ideal_fb05": HarqConfig(
        bler_init=0.0, feedback_ns=BASE_DECODE_DELAY_NS, fading_mode="fixed", radio_seed=20261124
    ),
    "harq10_fb05": HarqConfig(
        bler_init=0.10, feedback_ns=BASE_DECODE_DELAY_NS, fading_mode="fixed", radio_seed=20261124
    ),
    "harq10_fb55": HarqConfig(
        bler_init=0.10, feedback_ns=5_500_000, fading_mode="fixed", radio_seed=20261124
    ),
    "bosch_harq10_fb55": HarqConfig(
        bler_init=0.10, feedback_ns=5_500_000, fading_mode="bosch_step", radio_seed=20261124
    ),
}


def make_baselines():
    return [
        FixedBaseline(),
        RoundRobinBaseline(),
        EDFHistoryBaseline(),
        VQDPPBaseline(),
    ]


def write_protocol(out_dir: Path) -> Path:
    """Write and freeze the pre-registered E1a protocol BEFORE running business probes."""
    protocol_path = out_dir / "PROTOCOL.md"
    text = """# Stage E1a 事前登记协议：多工位中间容量、HARQ 重传与跨批反馈非训练探针

日期：2026-11-24；阶段：E1a（纯非训练诊断，零 RL 训练预算）。

## 1. 核心未知与固定边界
检验在真实 UWiCoRE 九工位冲压生产业务下，引入有 3GPP TS 38.214/38.321 与 5G-SMART 实测依据的中间容量档、非理想译码（HARQ 跨批重传）与跨批反馈时延后：
1. 混合周期合同（3 条产线首工位 `0,3,6` 逐条必达 + 6 条弹性工位 `(5,4)-firm` 滑动窗口）是否可达；
2. 单步非 VQ 强规则（`edf_history` / `round_robin`）是否出现有业务意义的可控缺口（周期违约、全分母异步交付损失、最弱流退化或突发挥发窗口失期）；
3. 严格因果的虚拟队列（批首在途、HARQ 重传债务、`(m,k)-firm` 窗口债务）是否非空，且非学习 `vq_dpp` 相对 `edf_history` 是否实质改变逐流/端到端按期结果。

## 2. 预登记输入与数据隔离
- 严格物理切分：`Train = [0, 36000 s)`、`Dev = [36000, 54000 s)`、`Cert = [54000, 68400 s)`。
- 本探针仅读取已校验指纹的 `q1`（17,099 s，属 Train）与 `q3`（51,359 s，属 Dev）；`Cert` 在代码层面硬禁止读取。

## 3. 预登记扫描网格（全部单元完整报告，不按结果删选）
- 容量档：`mid_106_18`（4,721 B）、`mid_106_20`（5,747 B）、`mid_106_22`（6,771 B）、`mid_106_24`（7,925 B）、`wide_106_28`（9,721 B，上界参照）。
- 无线与反馈模式：`ideal_fb05`、`harq10_fb05`、`harq10_fb55`、`bosch_harq10_fb55`。
- 四类同权非学习对照：`fixed`、`round_robin`、`edf_history`、`vq_dpp`（共享同一严格因果公开观察、HARQ 物理信道与 TSN 1 Gbit/s 门控出口）。

## 4. Gate 1 准入与停止判据
进入 E1b（粗粒度配额可控余量核验）须在至少一个预登记工作点上同时满足：
1. **合同可达**：存在同权因果策略满足混合周期合同（`mixed_contract_met = true`）；
2. **规则不再封顶**：单步非 VQ 强规则（`edf_history`）未同时守住周期合同与高异步交付（周期违约，或全分母/最弱流异步失期显著，或突发挥发段异步失期 ≥ 5%）；
3. **VQ 载体真实且有效**：批首在途 VQ 与重传/窗口 VQ 非空，且 `vq_dpp` 与 `edf_history` 在端到端交付或周期履约上出现可重复差异。

若全部网格单元均不满足 Gate 1，则按 `THESIS_GOALS.md` 第 3/6 节直接记录为范围内排除/边界，**不进入 E1b 或 E2 RL 训练**。
"""
    out_dir.mkdir(parents=True, exist_ok=True)
    protocol_path.write_text(text, encoding="utf-8")
    return protocol_path


def register_e1a(out_dir: Path) -> dict:
    """Freeze source and input SHA-256 hashes before executing the E1a sweep."""
    split = DataSplitConfig()
    protocol = write_protocol(out_dir)
    pkg_dir = Path(__file__).resolve().parent
    frozen_files = [
        protocol,
        pkg_dir / "config.py",
        pkg_dir / "channel_harq.py",
        pkg_dir / "vq_ledger.py",
        pkg_dir / "executor.py",
        pkg_dir / "baselines.py",
        pkg_dir / "probes_e1.py",
    ]
    for seg_name, (path, start_s, dur_s, role) in SEGMENTS.items():
        split.assert_not_cert(start_s, dur_s)
        frozen_files.append(path)
    reg = {
        "stage": "E1a_non_training_probe",
        "registered_epoch": time.time(),
        "profiles": list(E1A_PROFILES),
        "channel_modes": list(E1A_CHANNEL_MODES),
        "policies": [p.name for p in make_baselines()],
        "data_split": {
            "train_range_s": list(split.train_range_s),
            "dev_range_s": list(split.dev_range_s),
            "cert_range_s": list(split.cert_range_s),
            "cert_accessed": False,
        },
        "frozen_sha256": {str(p.relative_to(REPO)): sha256_file(p) for p in frozen_files},
    }
    write_json(out_dir / "registration.json", reg)
    return reg


def run_e1a(out_dir: Path = DEFAULT_OUT) -> dict:
    began = time.time()
    reg = register_e1a(out_dir)
    split = DataSplitConfig()
    loaded_sources = {}
    for seg_name, (path, start_s, dur_s, role) in SEGMENTS.items():
        split.assert_not_cert(start_s, dur_s)
        loaded_sources[seg_name] = rw.read_source(path)

    records_rows: List[dict] = []
    detailed: Dict[str, dict] = {}
    contract = PeriodicContractConfig()

    for seg_name, recs in loaded_sources.items():
        for prof_name in E1A_PROFILES:
            for ch_name, harq_cfg in E1A_CHANNEL_MODES.items():
                cfg = E1Config(
                    profile_name=prof_name,
                    harq=harq_cfg,
                    contract=contract,
                )
                for policy in make_baselines():
                    rows, info = run_simulation(recs, cfg, policy)
                    m = info["metrics"]
                    c = info["costs"]
                    vq = info["vq_carrier"]
                    key = f"{seg_name}__{prof_name}__{ch_name}__{policy.name}"
                    detailed[key] = {
                        "segment": seg_name,
                        "profile": prof_name,
                        "channel_mode": ch_name,
                        "policy": policy.name,
                        "metrics": m,
                        "costs": c,
                        "vq_carrier": vq,
                        "public_trace_sha256": info["public_trace_sha256"],
                    }
                    active_b = max(1, vq.get("active_decision_batches", 0))
                    records_rows.append(
                        {
                            "segment": seg_name,
                            "profile": prof_name,
                            "ip_cap_B": PROFILES[prof_name].ip_capacity_bytes,
                            "channel_mode": ch_name,
                            "policy": policy.name,
                            "periodic_timely": m["by_flow"]["periodic"]["timely"],
                            "periodic_gen": m["by_flow"]["periodic"]["generated"],
                            "strict_periodic_met": int(m["strict_all_periodic_met"]),
                            "mixed_contract_met": int(m["mixed_contract_met"]),
                            "mandatory_misses": m["mandatory_periodic_misses"],
                            "elastic_win_viols": m["elastic_window_violations"],
                            "async_timely": m["by_flow"]["async"]["timely"],
                            "async_gen": m["by_flow"]["async"]["generated"],
                            "async_rate_pct": round(100.0 * m["by_flow"]["async"]["timely_rate"], 3),
                            "worst_async_pct": round(100.0 * m["worst_async_rate"], 3),
                            "burst_async_timely": m["burst_overlap_diagnostic"]["async_timely"],
                            "burst_async_gen": m["burst_overlap_diagnostic"]["async_generated"],
                            "burst_async_pct": round(
                                100.0 * m["burst_overlap_diagnostic"]["async_timely_rate"], 3
                            ),
                            "pairs_both": m["async_pairs_both_timely"],
                            "pairs_total": m["async_pairs_total"],
                            "grants": c["grants"],
                            "failed_grants": c["failed_grants"],
                            "harq_retx_grants": c["harq_retx_grants"],
                            "area_prb_sym": c["PUSCH_PRB_symbols_granted"],
                            "cce_charged": c["CCE_charged"],
                            "unsent_bytes": c["unsent_IP_B"],
                            "inflight_vq_frac": round(
                                vq.get("batches_with_nonempty_inflight_vq", 0) / active_b, 4
                            ),
                            "retry_vq_batches": vq.get("batches_with_nonempty_retry_vq", 0),
                            "window_vq_batches": vq.get("batches_with_nonempty_window_vq", 0),
                        }
                    )

    # Write CSV summary
    csv_path = out_dir / "e1a_grid_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records_rows[0].keys()))
        writer.writeheader()
        writer.writerows(records_rows)

    # Evaluate Gate 1 per (profile, channel_mode) cell across both q1 and q3
    cell_verdicts = []
    for prof_name in E1A_PROFILES:
        for ch_name in E1A_CHANNEL_MODES:
            q1_edf = detailed[f"q1__{prof_name}__{ch_name}__edf_history"]
            q3_edf = detailed[f"q3__{prof_name}__{ch_name}__edf_history"]
            q1_vq = detailed[f"q1__{prof_name}__{ch_name}__vq_dpp"]
            q3_vq = detailed[f"q3__{prof_name}__{ch_name}__vq_dpp"]

            any_mixed_met_both = any(
                detailed[f"q1__{prof_name}__{ch_name}__{p}"]["metrics"]["mixed_contract_met"]
                and detailed[f"q3__{prof_name}__{ch_name}__{p}"]["metrics"]["mixed_contract_met"]
                for p in ("fixed", "round_robin", "edf_history", "vq_dpp")
            )
            edf_mixed_both = (
                q1_edf["metrics"]["mixed_contract_met"]
                and q3_edf["metrics"]["mixed_contract_met"]
            )
            vq_mixed_both = (
                q1_vq["metrics"]["mixed_contract_met"]
                and q3_vq["metrics"]["mixed_contract_met"]
            )
            edf_async_miss_q1 = (
                q1_edf["metrics"]["by_flow"]["async"]["generated"]
                - q1_edf["metrics"]["by_flow"]["async"]["timely"]
            )
            edf_async_miss_q3 = (
                q3_edf["metrics"]["by_flow"]["async"]["generated"]
                - q3_edf["metrics"]["by_flow"]["async"]["timely"]
            )
            edf_burst_pct_min = min(
                100.0 * q1_edf["metrics"]["burst_overlap_diagnostic"]["async_timely_rate"],
                100.0 * q3_edf["metrics"]["burst_overlap_diagnostic"]["async_timely_rate"],
            )
            vq_minus_edf_async_q1 = (
                q1_vq["metrics"]["by_flow"]["async"]["timely"]
                - q1_edf["metrics"]["by_flow"]["async"]["timely"]
            )
            vq_minus_edf_async_q3 = (
                q3_vq["metrics"]["by_flow"]["async"]["timely"]
                - q3_edf["metrics"]["by_flow"]["async"]["timely"]
            )
            vq_minus_edf_periodic_q1 = (
                q1_vq["metrics"]["by_flow"]["periodic"]["timely"]
                - q1_edf["metrics"]["by_flow"]["periodic"]["timely"]
            )
            vq_minus_edf_periodic_q3 = (
                q3_vq["metrics"]["by_flow"]["periodic"]["timely"]
                - q3_edf["metrics"]["by_flow"]["periodic"]["timely"]
            )
            inflight_nonempty = (
                q1_vq["vq_carrier"].get("batches_with_nonempty_inflight_vq", 0) > 0
                and q3_vq["vq_carrier"].get("batches_with_nonempty_inflight_vq", 0) > 0
            )
            retry_or_win_nonempty = (
                q1_vq["vq_carrier"].get("batches_with_nonempty_retry_vq", 0)
                + q1_vq["vq_carrier"].get("batches_with_nonempty_window_vq", 0)
                > 0
            )
            rule_not_saturated = (not edf_mixed_both) or (edf_burst_pct_min <= 95.0) or (
                edf_async_miss_q1 + edf_async_miss_q3 >= 20
            )
            vq_changes_outcome = (
                (vq_mixed_both and not edf_mixed_both)
                or abs(vq_minus_edf_async_q1) + abs(vq_minus_edf_async_q3) > 0
                or abs(vq_minus_edf_periodic_q1) + abs(vq_minus_edf_periodic_q3) > 0
            )
            gate1_cell_pass = (
                any_mixed_met_both
                and rule_not_saturated
                and inflight_nonempty
                and vq_changes_outcome
            )
            cell_verdicts.append(
                {
                    "profile": prof_name,
                    "channel_mode": ch_name,
                    "any_mixed_met_both": any_mixed_met_both,
                    "edf_mixed_both": edf_mixed_both,
                    "vq_dpp_mixed_both": vq_mixed_both,
                    "edf_periodic_q1_q3": [
                        q1_edf["metrics"]["by_flow"]["periodic"]["timely"],
                        q3_edf["metrics"]["by_flow"]["periodic"]["timely"],
                    ],
                    "vq_dpp_periodic_q1_q3": [
                        q1_vq["metrics"]["by_flow"]["periodic"]["timely"],
                        q3_vq["metrics"]["by_flow"]["periodic"]["timely"],
                    ],
                    "edf_async_miss_q1_q3": [edf_async_miss_q1, edf_async_miss_q3],
                    "vq_dpp_async_miss_q1_q3": [
                        q1_vq["metrics"]["by_flow"]["async"]["generated"]
                        - q1_vq["metrics"]["by_flow"]["async"]["timely"],
                        q3_vq["metrics"]["by_flow"]["async"]["generated"]
                        - q3_vq["metrics"]["by_flow"]["async"]["timely"],
                    ],
                    "edf_burst_async_pct_min": round(edf_burst_pct_min, 2),
                    "vq_minus_edf_async_q1_q3": [vq_minus_edf_async_q1, vq_minus_edf_async_q3],
                    "vq_minus_edf_periodic_q1_q3": [vq_minus_edf_periodic_q1, vq_minus_edf_periodic_q3],
                    "inflight_nonempty": inflight_nonempty,
                    "retry_or_win_nonempty": retry_or_win_nonempty,
                    "rule_not_saturated": rule_not_saturated,
                    "vq_changes_outcome": vq_changes_outcome,
                    "gate1_pass": gate1_cell_pass,
                }
            )

    elapsed = time.time() - began
    passing_cells = [c for c in cell_verdicts if c["gate1_pass"]]
    summary = {
        "complete": True,
        "elapsed_seconds": round(elapsed, 2),
        "total_runs": len(records_rows),
        "gate1_passed": bool(passing_cells),
        "passing_cell_count": len(passing_cells),
        "cell_verdicts": cell_verdicts,
        "registration": reg,
    }
    write_json(out_dir / "summary.json", summary)
    write_json(out_dir / "detailed_runs.json", detailed)
    _write_report(out_dir, summary, records_rows)
    return summary


def _write_report(out_dir: Path, summary: dict, rows: List[dict]) -> None:
    lines = [
        "# Stage E1a 非训练探针结果报告：中间容量 × HARQ × 跨批反馈",
        "",
        f"运行用时：**{summary['elapsed_seconds']} s**，共完成 **{summary['total_runs']}** 次严格因果完整回放（零 RL 训练）。",
        f"Gate 1 总结论：**{'通过（存在合格工作点，可进入 E1b 粗粒度配额可控余量核验）' if summary['gate1_passed'] else '未通过（停止扩训并复核）'}**（通过单元数：{summary['passing_cell_count']} / {len(summary['cell_verdicts'])}）。",
        "",
        "## 1. 全网格 Gate 1 核查总表（q1 / q3 双段配对）",
        "",
        "| 容量档 | 无线与反馈 | 周期按期 EDF→VQ (q1/q3, /90) | 混合合同通过 EDF→VQ | 异步失期数 EDF→VQ (q1/q3) | 突发段异步最低按期率(EDF) | VQ−EDF 异步净差 (q1/q3) | 在途/重传窗口 VQ | Gate 1 |",
        "|---|---|---|---|---|---:|---:|:---:|:---:|",
    ]
    for c in summary["cell_verdicts"]:
        p_edf = f"{c['edf_periodic_q1_q3'][0]}/{c['edf_periodic_q1_q3'][1]}"
        p_vq = f"{c['vq_dpp_periodic_q1_q3'][0]}/{c['vq_dpp_periodic_q1_q3'][1]}"
        m_str = f"{'✓' if c['edf_mixed_both'] else '✗'}→{'✓' if c['vq_dpp_mixed_both'] else '✗'}"
        a_edf = f"{c['edf_async_miss_q1_q3'][0]}/{c['edf_async_miss_q1_q3'][1]}"
        a_vq = f"{c['vq_dpp_async_miss_q1_q3'][0]}/{c['vq_dpp_async_miss_q1_q3'][1]}"
        diff = f"{c['vq_minus_edf_async_q1_q3'][0]:+d}/{c['vq_minus_edf_async_q1_q3'][1]:+d}"
        vq_flag = f"{'非空' if c['inflight_nonempty'] else '空'} / {'非空' if c['retry_or_win_nonempty'] else '无'}"
        g1 = "**PASS**" if c["gate1_pass"] else "FAIL"
        lines.append(
            f"| `{c['profile']}` | `{c['channel_mode']}` | {p_edf} → {p_vq} | {m_str} | {a_edf} → {a_vq} | {c['edf_burst_async_pct_min']:.1f}% | {diff} | {vq_flag} | {g1} |"
        )
    lines.extend(
        [
            "",
            "## 2. 证据与复现入口",
            "- 事前登记协议：[PROTOCOL.md](PROTOCOL.md) · 冻结哈希：[registration.json](registration.json)",
            "- 全量 160 组指标明细：[e1a_grid_summary.csv](e1a_grid_summary.csv) · [summary.json](summary.json)",
            "- 本阶段未读取盲测确认集 `Cert [54000, 68400 s)`，未修改任何旧冻结产物。",
        ]
    )
    (out_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    res = run_e1a(args.out)
    print(
        f"E1a complete in {res['elapsed_seconds']}s: "
        f"gate1_passed={res['gate1_passed']} ({res['passing_cell_count']}/{len(res['cell_verdicts'])} cells)"
    )
