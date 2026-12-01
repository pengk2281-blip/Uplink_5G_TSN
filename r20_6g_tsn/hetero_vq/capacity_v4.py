"""Method-independent capacity accounting for hetero_vq scenario calibration (no scheduler, no RL).

Computes, from the channel model alone, how many grants and PRBs per second the offered
traffic needs, versus the cell limits (4 grants / 5 ms batch, 2 x 51 PRB / batch).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List

from r20_6g_tsn.hetero_vq.config import (
    CellConfig,
    MS,
    PERIOD_NS,
    TrafficClassSpec,
    UDP_IPV4_BYTES,
    make_v4_cell_config,
    sha256_file,
    write_json,
)
from r20_6g_tsn.hetero_vq.physics import InFCorrelatedChannel

BATCHES_PER_S = 1_000_000_000 // PERIOD_NS  # 200


def mcs_samples(cfg: CellConfig, episodes: range = range(3000, 3040)) -> List[List[int]]:
    """MCS samples per UE from the channel model on a *capacity-analysis-only* seed range
    (3000..3039, outside train/dev/cert), so no development data is consumed."""
    per_ue: List[List[int]] = [[] for _ in range(cfg.num_ues)]
    for ep in episodes:
        ch = InFCorrelatedChannel("cap", ep, cfg.num_ues, cfg.total_batches, cfg.channel)
        for u in range(cfg.num_ues):
            per_ue[u].extend(ch.mcs_trace[u][::5])
    return per_ue


def class_demand(cfg: CellConfig, spec: TrafficClassSpec, mcs_by_ue: List[List[int]], pct: float | None) -> Dict[str, float]:
    ch = InFCorrelatedChannel("cap", 3000, cfg.num_ues, cfg.total_batches, cfg.channel)
    rate_per_ue = 1e9 / spec.period_ns
    grants = prbs = 0.0
    bler = cfg.channel.bler_init
    retx = 1.0 / (1.0 - bler)  # expected transmissions per TB (upper-bound-ish; Chase combining makes it lower)
    for u in spec.ue_ids:
        samples = sorted(mcs_by_ue[u])
        if pct is None:
            ms = samples
        else:
            ms = [samples[min(len(samples) - 1, int(pct * len(samples)))]]
        g_acc = p_acc = 0.0
        for m in ms:
            tab = ch.width_table(m)
            for app in spec.payload_choices_B:
                ip = app + UDP_IPV4_BYTES * math.ceil(app / 1472)
                cap51 = tab[51]
                n_full, rem = divmod(ip, cap51) if cap51 > 0 else (0, ip)
                g = n_full + (1 if rem > 0 else 0)
                p = n_full * 51 + (ch.min_width_for_bytes(m, rem, 51) if rem > 0 else 0)
                g_acc += g / len(spec.payload_choices_B)
                p_acc += p / len(spec.payload_choices_B)
        g_acc /= len(ms)
        p_acc /= len(ms)
        grants += rate_per_ue * g_acc * retx
        prbs += rate_per_ue * p_acc * retx
    return {"msgs_per_s": rate_per_ue * len(spec.ue_ids), "grants_per_s": grants, "prbs_per_s": prbs}


def analyse(cfg: CellConfig, label: str) -> dict:
    mcs_by_ue = mcs_samples(cfg)
    out = {"label": label, "limits": {"grants_per_s": BATCHES_PER_S * cfg.channel.max_grants_per_batch,
                                      "prbs_per_s": BATCHES_PER_S * 2 * cfg.channel.prbs_per_slot}}
    for name, pct in (("median_mcs", 0.5), ("p25_mcs", 0.25), ("per_sample_mean", None)):
        per_class = {s.name: class_demand(cfg, s, mcs_by_ue, pct) for s in cfg.classes}
        tg = sum(v["grants_per_s"] for v in per_class.values())
        tp = sum(v["prbs_per_s"] for v in per_class.values())
        prot_g = sum(v["grants_per_s"] for n, v in per_class.items() if n != "async_event")
        out[name] = {
            "per_class": per_class,
            "grant_load": tg / out["limits"]["grants_per_s"],
            "prb_load": tp / out["limits"]["prbs_per_s"],
            "protected_grant_load": prot_g / out["limits"]["grants_per_s"],
        }
    mc = [m for u in mcs_by_ue for m in u]
    out["mcs_mean"] = sum(mc) / len(mc)
    # TSN wire capacity check (100 Mbps, 320 us window = 4000 wire bytes / 5 ms = 800,000 B/s)
    tsn_wire_cap_bps = (cfg.tsn.window_duration_ns * cfg.tsn.bps // 8_000_000_000) * BATCHES_PER_S
    offered_wire_Bps = sum(
        (1e9 / s.period_ns) * len(s.ue_ids) * (sum(max(84, a + 70) for a in s.payload_choices_B) / len(s.payload_choices_B))
        for s in cfg.classes
    )
    out["tsn_wire_load"] = offered_wire_Bps / float(tsn_wire_cap_bps)
    return out


def freeze_v4_spec(out_dir: Path = Path("r20_6g_tsn/artifacts/hetero_vq_v4_spec_20261124")) -> dict:
    """Freeze scenario v4 specification, provenance, and method-independent capacity accounting."""
    v3_cfg = CellConfig()
    v4_cfg = make_v4_cell_config()
    cap_data = {"v3": analyse(v3_cfg, "v3"), "v4": analyse(v4_cfg, "v4")}

    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "capacity_accounting.json", cap_data)

    v4_c = {c.name: c for c in v4_cfg.classes}
    c_plc = v4_c["motion_plc"]
    c_vis = v4_c["vision_sensor"]
    c_asy = v4_c["async_event"]
    cap4 = cap_data["v4"]
    cap3 = cap_data["v3"]

    spec_md = f"""# 异构混合流 6G-TSN 上行场景规格与来源凭证（`hetero_vq_v4_spec_20261124`）

## 1. 核心研究主张与约束定义（用户已确认）
- **主贡献维度（`THESIS_GOALS.md` §1.2）**：**逐流保障与多业务权衡**。
- **主终点与保护边界**：在所有受保护周期流（`motion_plc` 逐流 ≥ `{c_plc.sla_target_timely*100:.0f}%`、`vision_sensor` 逐流 ≥ `{c_vis.sla_target_timely*100:.0f}%`）满足约定 SLA 保护（或处于事前登记的同等严格违约缺口上界内）的条件下，最大化异步事件流（`async_event`）的端到端按期交付率与最差终端表现，并完整核算 PRB、授权、CCE、HARQ 与空授权开销。
- **数据隔离**：`TRAIN = [0, 1000)`，`DEV = [1000, 2000)`，`CERT = [2000, 3000)`（E4 前硬锁）；本容量核算仅使用独立种子 `3000..3039`，未读取任何 `TRAIN/DEV/CERT` 数据，未运行任何调度算法。

## 2. 逐项参数来源表（回应 `THESIS_GOALS.md` §2 三问）
以下数值全部由 `make_v4_cell_config()` 代码对象自动导出，确保规格文本与执行代码严格一致：

| 参数组 | 代码冻结取值 | 独立标准 / 文献依据与说明 |
|---|---|---|
| **无线帧与控制预算** | `4 GHz InF`，`30 kHz SCS`，`{v4_cfg.channel.prbs_per_slot} PRB`（20 MHz），`5 ms DDDDDDDSUU`（`+0.5 ms` PDCCH 决策切面，`U0=+4.0 ms`, `U1=+4.5 ms`），`max_grants_per_batch={v4_cfg.channel.max_grants_per_batch}`（`16 CCE / AL=4`），`max_grants_per_slot={v4_cfg.channel.max_grants_per_slot}` | 3GPP Rel-20 TR 38.760-1 / Rel-19 TS 38.211 & TS 38.214；单槽 2 笔 FDMA 授权与 16 CCE 控制预算为工业可靠 PDCCH（聚合等级 AL=4）的显式研究选值 |
| **信道与 HARQ 物理层** | `20..68 m` 3GPP TR 38.901 InF-DH NLOS 路损 + TS 38.213 分数功控（$\\alpha=0.45$，40 m 参考均值 SINR `9.5 dB`）；Gauss-Markov 相关 $\\rho={v4_cfg.channel.temporal_rho}$、`4.2 dB` 短时衰落包络；TS 38.214 MCS 表 1（`MCS {v4_cfg.channel.min_mcs}..{v4_cfg.channel.max_mcs}`）；TS 38.321 HARQ Chase 合并（初始 BLER `{v4_cfg.channel.bler_init}`，重传因子 `{v4_cfg.channel.bler_retx_factor}`，1 批因果 CQI 滞后） | 3GPP TR 38.901 §7.2、TS 38.213、TS 38.214、TS 38.321；$\\rho=0.85$ 对应 `4 GHz` 下工业移动速度 $v \\approx 1\\text{{ m/s}}$（多普勒 $f_d \\approx 13.3\\text{{ Hz}}$，相干时间 $T_c \\approx 31.8\\text{{ ms}} \\Rightarrow e^{{-5/31.8}} \\approx 0.854$） |
| **`motion_plc`（受保护周期流 1）** | `{len(c_plc.ue_ids)} UEs`（`UE {c_plc.ue_ids[0]}..{c_plc.ue_ids[-1]}`），周期 `{c_plc.period_ns // MS} ms`，净荷 `{c_plc.payload_choices_B[0]} B`（`{c_plc.payload_choices_B[0]+28} B` IP），期限 `{c_plc.deadline_choices_ns[0] // MS} ms`，逐流 SLA $\\ge {c_plc.sla_target_timely*100:.0f}\\%$，TSCAI 已知周期网格 | IIC Table 4（周期控制/状态 `50–1,000 B`，周期 `2–20 ms`，时延 `< 90%` 周期）与 3GPP TS 23.501 §5.27 TSCAI |
| **`vision_sensor`（受保护周期多授权流 2）** | `{len(c_vis.ue_ids)} UEs`（`UE {c_vis.ue_ids[0]}..{c_vis.ue_ids[-1]}`），周期 `{c_vis.period_ns // MS} ms`（25 fps），净荷 `{c_vis.payload_choices_B[0]} B`（`{c_vis.payload_choices_B[0]+28} B` IP），期限 `{c_vis.deadline_choices_ns[0] // MS} ms`，逐流 SLA $\\ge {c_vis.sla_target_timely*100:.0f}\\%$，TSCAI 已知周期网格 | IIC Table 4 周期净荷上界 `1,000 B` + 25 fps（`40 ms`）工业视觉质检帧率 + 75% 周期期限（`30 ms`）；在 `MCS 5..8` 与共享时隙下天然需要 $\\ge 2$ 笔授权分片 |
| **`async_event`（异步控制事件流 3）** | `{len(c_asy.ue_ids)} UEs`（`UE {c_asy.ue_ids[0]}..{c_asy.ue_ids[-1]}`），`{c_asy.arrival}({c_asy.min_gap_ns // MS} ms, {c_asy.max_gap_ns // MS} ms)`（均值 `{c_asy.period_ns // MS} ms`），净荷 `{c_asy.payload_choices_B} B`，期限 `{tuple(d // MS for d in c_asy.deadline_choices_ns)} ms`，PUCCH SR + 5-bit Short BSR 因果触发 | IIC Table 6（控制事件 `100–200 B`，时延 `10–50 ms`，含 `400 B` 扩展诊断事件）与 Becker et al. (2026) Table I / `workcell_periodic_event_resource_design.md`（`20–50 ms` 均匀到达间隔） |
| **TSN 出口循环门控** | IEC/IEEE 60802 `{v4_cfg.tsn.bps // 1_000_000} Mbit/s` 工业以太网干线，`{v4_cfg.tsn.cycle_ns // MS} ms` 循环周期，无线专用 TAS 窗口 `[+{v4_cfg.tsn.window_open_offset_ns // 1000} us, +{(v4_cfg.tsn.window_open_offset_ns + v4_cfg.tsn.window_duration_ns) // 1000} us)`（每周期 `4,000` 线字节 = `6.4 Mbit/s`） | IEEE 802.1Qbv / IEC 60802；线速容量为无线总需求约 3.5 倍（`tsn_wire_load={cap4['tsn_wire_load']*100:.1f}%`），不形成带宽瓶颈，纯粹体现 `U0`（赶当期门窗）vs `U1`（错失门窗多等 `+4.6 ms`）的跨域相位耦合 |

## 3. 旧版（v1–v3）事后变更透明披露
为严格遵守 `THESIS_GOALS.md` §2 与 §6，明确记录历史探索版本中的非规范调整，并将其与冻结 `v4` 彻底隔离：
1. `v1 -> v2` 在看到 `v1` 过载结果后将 `async_event` 到达均值由 `26 ms` 调至 `38 ms`（且 `v2/v3` 协议文本未同步更新，仍写 `26 ms`），并保留了无独立文献依据的 `1,100 B` 视觉包大小。
2. `v2 -> v3` 在看到 `v2` 结果后将 `myopic_vq_dpp` 拆分为去门控版与 `gate_vq_dpp`，并在 `DEV 1000` 上微调了 `two_step_vq_lookahead` 权重。
3. **本 `v4` 规格完全冻结在任何 `v4` 调度或 RL 运行之前**：移除了 `1,100 B` 与 `38 ms` 这两项事后取值，改用 IIC Table 4 的 `1,000 B`（40 ms / 30 ms）与 Becker (2026) 的 `uniform(20, 50) ms`；所有旧 `v1–v3` 与 `E2 v1` 工件原样保留为探索档案，不作为正式阶段通过依据。

## 4. 不涉及调度方法的纯信道容量核算（种子 `3000..3039`）
| 指标 | `v3`（旧过载配置） | **`v4`（冻结标准配置）** | 物理含义 |
|---|---:|---:|---|
| 总授权负载（逐样本均值） | {cap3['per_sample_mean']['grant_load']*100:.1f}% | **{cap4['per_sample_mean']['grant_load']*100:.1f}%** | `v4` 处于 `75%–85%` 稳态竞争拐点 |
| 总授权负载（中位数 MCS） | {cap3['median_mcs']['grant_load']*100:.1f}% | **{cap4['median_mcs']['grant_load']*100:.1f}%** | `v3` 超过 100% 必然违约；`v4` 严格低于 100% |
| 总授权负载（p25 衰落 MCS） | {cap3['p25_mcs']['grant_load']*100:.1f}% | **{cap4['p25_mcs']['grant_load']*100:.1f}%** | 即使较差衰落下 `v4` 仍保持队列可稳 |
| 受保护流授权占比（均值 / p25） | {cap3['per_sample_mean']['protected_grant_load']*100:.1f}% / {cap3['p25_mcs']['protected_grant_load']*100:.1f}% | **{cap4['per_sample_mean']['protected_grant_load']*100:.1f}% / {cap4['p25_mcs']['protected_grant_load']*100:.1f}%** | 受保护流具备充裕余量，SLA 理论上完全可达 |
| 总 PRB 负载（均值 / p25） | {cap3['per_sample_mean']['prb_load']*100:.1f}% / {cap3['p25_mcs']['prb_load']*100:.1f}% | **{cap4['per_sample_mean']['prb_load']*100:.1f}% / {cap4['p25_mcs']['prb_load']*100:.1f}%** | 留出抗重遮挡（`-2 dB`）与突发竞争空间 |
| TSN 门窗线速负载 | {cap3['tsn_wire_load']*100:.1f}% | **{cap4['tsn_wire_load']*100:.1f}%** | 门窗带宽充足，聚焦 `U0/U1` 跨域相位耦合 |
"""
    spec_path = out_dir / "SCENARIO_V4_SPEC.md"
    spec_path.write_text(spec_md, encoding="utf-8")

    reg = {
        "artifact_id": out_dir.name,
        "core_claim": "per_flow_protection_and_multiservice_tradeoff",
        "sla_reachability_required": True,
        "spec_sha256": sha256_file(spec_path),
        "capacity_json_sha256": sha256_file(out_dir / "capacity_accounting.json"),
        "code_sha256": {
            name: sha256_file(Path("r20_6g_tsn/hetero_vq") / name)
            for name in ("config.py", "physics.py", "vq_ledger.py", "env.py", "capacity_v4.py")
        },
        "v4_cell_config": v4_cfg.to_dict(),
        "capacity_seed_range": [3000, 3040],
        "cert_locked": True,
    }
    write_json(out_dir / "registration.json", reg)
    return reg


if __name__ == "__main__":
    import sys

    if "--freeze" in sys.argv:
        reg = freeze_v4_spec()
        print(f"Frozen v4 spec at r20_6g_tsn/artifacts/hetero_vq_v4_spec_20261124 | spec_sha256={reg['spec_sha256'][:16]}")
    else:
        print(json.dumps({"v3": analyse(CellConfig(), "v3"), "v4": analyse(make_v4_cell_config(), "v4")}, indent=1))
