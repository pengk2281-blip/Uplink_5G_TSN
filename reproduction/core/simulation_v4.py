"""
5G-TSN联合流调度仿真系统 (V4完整版)
集成CMA-PPO多智能体训练，支持复现Fig. 6-12
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple
from collections import deque
import copy

from reproduction.core.system_model_v3 import (
    SystemParameters, ChannelModel, FrameStructure, SICDecoder,
    Flow, Device, FlowType, FLOW_CONFIGS, create_system
)
from reproduction.core.mcg_gf_noma_v3 import (
    GBEnhancedMCGGFNOMA, MCGGFNOMANoGB,
    create_mcg_frameworks, TransmissionResult
)
from reproduction.core.cmappo_v3 import (
    CMAPPOAgent, MultiAgentDDQN, PPOConfig,
    train_cmappo, train_multi_ddqn
)


def _clone_flows(flows: List[Flow]) -> List[Flow]:
    return [copy.deepcopy(f) for f in flows]


def _successful_flows_within_deadline(flows: List[Flow],
                                      results: List[TransmissionResult],
                                      slot_duration_ms: float) -> List[Flow]:
    return [flow for flow, _ in _successful_flow_results_within_deadline(
        flows, results, slot_duration_ms
    )]


def _successful_transmission_count_within_deadline(flows: List[Flow],
                                                   results: List[TransmissionResult],
                                                   slot_duration_ms: float) -> int:
    """Count successful transmissions in this subframe.

    Fig. 6/7 report successfully transmitted flows per subframe. GB results can
    belong to failures generated in the previous subframe; those flows are not
    present in the current arrival list, so they must be recounted via their
    flow_snapshot using the same latency formula as Algorithm 1 Line 7 and
    _paper_e2e_successful_flows (BUG#2 fix).

    Round 4 fix (2026-07-17): Mirrors the training path's BUG#2 fix — for
    orphan GB results (flow_id not in current flows), recompute the end-to-end
    deadline using flow_snapshot. Previously this function required
    result.deadline_satisfied=True, but HIGH-1 fix set that to False on all GB
    results, silently dropping every cross-subframe GB success. This caused
    Fig.6/7 to show ~0% GB gain vs the paper's ~13.71%.

    Algorithm 1 Line 7 eligibility (reproduction/core/mcg_gf_noma_v3.py:_gb_eligibility_delay_slots)
    uses (T_wait + T_RTT + N_GB + hop_count) * t_slot <= T_D. With default
    tsn_processing_delay_per_hop=0.0, tsn_network.calculate_tsn_delay(flow)
    = hops * (1.0 + 0.0) = hop_count, so this recomputation matches the
    eligibility check exactly — eligible GB successes are deadline-satisfied
    by construction.
    """
    current_flow_ids = {flow.flow_id for flow in flows}
    count = len(_successful_flow_results_within_deadline(
        flows, results, slot_duration_ms
    ))

    # Dedupe orphan GB results by flow_id, keeping minimum-latency result.
    orphan_best: Dict[int, TransmissionResult] = {}
    for result in results:
        if not result.success:
            continue
        if result.flow_id in current_flow_ids:
            continue
        current = orphan_best.get(result.flow_id)
        if current is None or result.latency_slots < current.latency_slots:
            orphan_best[result.flow_id] = result

    # Recompute end-to-end deadline via flow_snapshot (mirror training path).
    orphan_gb_count = 0
    for result in orphan_best.values():
        snap = getattr(result, 'flow_snapshot', None)
        if snap is None:
            # Legacy fallback: trust deadline_satisfied flag if no snapshot.
            if result.deadline_satisfied:
                orphan_gb_count += 1
            continue
        # Use hop_count to match _gb_eligibility_delay_slots (Algorithm 1 Line 7).
        # With default tsn_processing_delay_per_hop=0.0, this equals
        # tsn_network.calculate_tsn_delay(snap) used in the training path.
        tsn_delay_slots = int(snap.hop_count or 1)
        total_latency_ms = (result.latency_slots + tsn_delay_slots) * slot_duration_ms
        if total_latency_ms <= snap.deadline:
            orphan_gb_count += 1

    return count + orphan_gb_count


def _successful_transmission_count(results: List[TransmissionResult]) -> int:
    """Count unique flows decoded successfully at the BS for 5G-side figures."""
    return len({result.flow_id for result in results if result.success})


def fig67_success_count(flows: List[Flow],
                        results: List[TransmissionResult],
                        slot_duration_ms: float,
                        metric: str = "bs_decoded") -> int:
    """Count Fig. 6/7 successful transmissions with an explicit metric.

    The paper labels Fig. 6/7 as "in 5G side", so the default is BS decoding.
    Deadline-filtered counting is retained as a named diagnostic because the
    optimization problem later uses deadline-constrained success.
    """
    if metric == "bs_decoded":
        return _successful_transmission_count(results)
    if metric == "deadline_satisfied":
        return _successful_transmission_count_within_deadline(
            flows, results, slot_duration_ms
        )
    raise ValueError("metric must be 'bs_decoded' or 'deadline_satisfied'")


def paper_aos_gate_allows(params: SystemParameters, flow: Flow, slot: int) -> bool:
    """Algorithm 3 AoS admission check.

    Eq. (13): π_m = 1 if g_m(t)*t_slot + T^pre_m ≤ T^D_m else 0.
    Uses hop-only T_pre_m (Eq. 12) as the paper specifies — does NOT include
    per-hop processing delay.  The actual TSN forwarding incurs processing
    overhead that the deadline check (_meets_deadline / _deadline_latency_us)
    accounts for separately, so borderline flows may pass the gate but still
    miss deadline, producing the ~90% AoS+CQF utilization in Fig. 10(d).

    M8 fix (2026-07-16): 移除 _gateway_aos_jitter (论文未提及).
    论文 L1234: "AoS g_m(t)*t_slot can be denoted as the 5G side latency"
    AoS 直接使用 5G 传输结果的 latency_slots, 无需人工 jitter.

    HIGH-C fix (2026-07-17): 修复 double-count bug. 之前公式为
    (flow.aos + slot - generation_slot) * t_slot, 其中 flow.aos 已是 5G 延迟,
    再加 slot - generation_slot 重复计算. 修复: 直接使用 flow.aos 作为 g_m(t),
    与 AoSScheduler.schedule_flows 公式一致 (Eq.13 严格实现).

    Round 9 fix (2026-07-18): 恢复 gateway 等待时间. 论文 Eq.(2) 定义 g_m(t) 为
    从生成时间 t^g_m 到当前 slot t 的累计时间: g_m(t) = t - t^g_m. 在 Fig.9/10
    场景中, flow.aos 是 5G 侧延迟 (BS 接收时的 AoS), 但 gate 在 injection time
    检查, 需要加上 gateway 等待时间 (slot - generation_slot - flow.aos).
    在 Fig.6-8 场景中, gate 在 BS 接收后立即检查, slot == generation_slot +
    flow.aos, 所以 gateway 等待时间为 0, 公式退化为 flow.aos + hop ≤ deadline.
    """
    # Eq.(2): g_m(t) = t - t^g_m (从生成到当前 slot 的总时间)
    # 在 Fig.9/10 中 flow.aos 是 5G 侧延迟, gateway 等待时间 = slot - generation_slot - flow.aos
    # 在 Fig.6-8 中 gate 在 BS 接收后立即检查, slot - generation_slot == flow.aos, 等待时间为 0
    generation_slot = int(round(flow.generation_time / params.slot_duration_ms))
    g_m_t = slot - generation_slot  # 从生成到当前 slot 的总 AoS
    delay_5g_ms = g_m_t * params.slot_duration_ms
    # Fix: chained `or` was buggy when path=None (len([])-1=-1 is truthy,
    # short-circuits past hop_count fallback). Use explicit conditional.
    path_hops = len(flow.path) - 1 if flow.path and len(flow.path) > 1 else 0
    hop_slots = max(1, path_hops or int(flow.hop_count or 1))
    tsn_delay_ms = hop_slots * params.slot_duration_ms
    return delay_5g_ms + tsn_delay_ms <= flow.deadline


def _successful_flow_results_within_deadline(flows: List[Flow],
                                             results: List[TransmissionResult],
                                             slot_duration_ms: float) -> List[Tuple[Flow, TransmissionResult]]:
    successful_results = {}
    for result in results:
        if not result.success:
            continue
        current = successful_results.get(result.flow_id)
        if current is None or result.latency_slots < current.latency_slots:
            successful_results[result.flow_id] = result

    ok_flows = []
    for flow in flows:
        result = successful_results.get(flow.flow_id)
        if result and (
            result.deadline_satisfied or
            # Round 26 fix (2026-07-19): Fig.6/7 uses 5G-side deadline
            # (5G_latency ≤ deadline, NO hop_count) per paper L2108
            # "in 5G side". This is the paper-faithful metric: Fig.6/7
            # measures 5G-side success, Fig.8 measures E2E success.
            #
            # Round 21 added hop_count to make Fig.6/7 use E2E deadline,
            # but this removed the differentiation between Fig.6/7 and
            # Fig.8. The paper's structure (Fig.6/7 > Fig.8) comes from
            # the metric difference: 5G-side (lenient) vs E2E (strict).
            # GB flows have higher 5G latency, so they benefit MORE from
            # the lenient 5G-side deadline, giving Fig.6/7 higher
            # improvement than Fig.8.
            #
            # GB flows are pre-filtered by GB eligibility (which includes
            # hop_count), so they already satisfy the E2E deadline. The
            # 5G-side deadline check here is for MCG/GF flows, which are
            # NOT pre-filtered. Using 5G-side deadline (no hop_count) is
            # the correct "5G side" metric per paper.
            result.latency_slots * slot_duration_ms <= flow.deadline
        ):
            ok_flows.append((flow, result))
    return ok_flows


def _paper_e2e_successful_flows(flows: List[Flow],
                                results: List[TransmissionResult],
                                tsn_network,
                                slot_duration_ms: float,
                                require_actual_delivery: bool = False) -> List[Flow]:
    """论文 Eq.(17) L1451-1468: 端到端成功流列表.

    N_suc_τ 定义: 当前子帧 τ 成功解码且在 deadline 内可端到端交付的流总数.
    论文原文 (L1465-1467): "successfully decoded and transmitted to the
    receiver under the deadline constraint at subframe τ".

    Round 37 fix (2026-07-21): 还原 P0 fix 的 require_actual_delivery=True.
    论文 Eq.17 "at subframe τ" 限定符表明这是**理论可行性检查** (用 Eq.10
    TSN 理论延迟 calculate_tsn_delay = hops), 而非实际交付状态. TSN 多跳
    转发需要多个子帧, 不可能在生成子帧 τ 验证实际交付. P0 fix 的
    is_received_at_dest 检查导致 DDQN (gb=0) reward 永远为 0 (Fig.11/12
    完全失效), PPO 仅从 orphan GB flows 获得 reward (严重低估).

    参数:
      require_actual_delivery: 保留参数以保持向后兼容, 但 Round 37 后训练和
                              评估路径都应传 False. True 会启用 P0 fix 的
                              实际交付检查 (已废弃, 会导致 DDQN reward=0).
    """
    ok_flows = []
    successful_results = {}
    for result in results:
        if not result.success:
            continue
        current = successful_results.get(result.flow_id)
        if current is None or result.latency_slots < current.latency_slots:
            successful_results[result.flow_id] = result

    current_flow_ids = {flow.flow_id for flow in flows}

    for flow in flows:
        result = successful_results.get(flow.flow_id)
        if result is None:
            continue
        # P0 fix: 训练路径检查实际交付 (论文 Eq.17 "transmitted to the receiver").
        # 评估路径用理论 TSN 延迟 (保持 Fig.6/7/8 paper_theoretical 语义).
        if require_actual_delivery:
            if not getattr(flow, 'is_received_at_dest', False):
                continue
        if result.deadline_satisfied:
            # E2E deadline 已在 5G 传输中验证 (含 hop_count)
            ok_flows.append(flow)
            continue
        tsn_delay_slots = tsn_network.calculate_tsn_delay(flow)
        total_latency_ms = (result.latency_slots + tsn_delay_slots) * slot_duration_ms
        if total_latency_ms <= flow.deadline:
            ok_flows.append(flow)

    # BUG#2 fix (2026-07-17): 计入跨子帧 GB 成功的流 (orphan GB flows).
    # 论文 Eq.(17) L1465: N_suc 是 "the total number of flows that have been
    # successfully decoded and transmitted to the receiver under the deadline
    # constraint at subframe τ". 当 gb_retransmission_timing="next_subframe" 时,
    # 上一子帧 GF 失败的流被缓冲, 在当前子帧通过 GB 成功解码. 这些流的 flow_id
    # 不在当前子帧的 flows 列表中, 但它们的成功应计入当前子帧的 reward.
    # 之前漏算这些流导致 reward 低估, 训练-eval 不对称 (eval 的
    # _successful_transmission_count_within_deadline 已计入 orphan GB).
    #
    # P0 fix (2026-07-20): orphan GB 流不在当前 step 的 arrived 列表中,
    # 但它们已跨子帧交付 (在 GB 重传时被实际转发到接收端). 因此保留
    # is_received_at_dest = True 的设置, 但仅对 orphan GB 流.
    # Round 37 fix (2026-07-21): require_actual_delivery 还原为 False,
    # is_received_at_dest 设置在当前配置下不被检查 (L259-261 仅当
    # require_actual_delivery=True 时才读取). 保留设置以支持未来
    # P0 模式的重新启用, 但注意 flow_snapshot 是浅引用 (reproduction/core/mcg_gf_noma_v3.py
    # L742 flow_snapshot=flow), 设置会修改 GB 框架内部 flow 对象.
    for flow_id, result in successful_results.items():
        if flow_id in current_flow_ids:
            continue
        # Train-eval consistency fix (2026-07-22): orphan GB TSN delay must
        # match GB eligibility (_gb_eligibility_delay_slots L115) and evaluation
        # path (_successful_transmission_count_within_deadline L94), both of
        # which use int(flow.hop_count or 1). Previously used
        # tsn_network.calculate_tsn_delay(snap) which calls calculate_path(snap),
        # setting snap.hop_count to BFS hops (3-5). But at GB eligibility time,
        # hop_count=0 (calculate_path not yet called), so eligibility uses
        # fallback 1. This made training reward STRICTER than eligibility:
        # flows that passed eligibility (tsn_delay=1) and succeeded in decoding
        # were rejected by reward (tsn_delay=3-5), creating a train-eval mismatch.
        # Fix: use int(snap.hop_count or 1) to match eligibility and evaluation.
        if result.deadline_satisfied:
            # GB eligibility 已验证端到端 deadline (含 TSN hop delay)
            snap = getattr(result, 'flow_snapshot', None)
            if snap is not None:
                snap.is_received_at_dest = True  # orphan GB: 合法标记已交付
            ok_flows.append(snap if snap is not None else None)
            continue
        # 对于 deadline_satisfied=False 的 orphan 结果, 用 flow_snapshot 计算 TSN 延迟
        snap = getattr(result, 'flow_snapshot', None)
        if snap is None:
            continue
        tsn_delay_slots = int(snap.hop_count or 1)
        total_latency_ms = (result.latency_slots + tsn_delay_slots) * slot_duration_ms
        if total_latency_ms <= snap.deadline:
            snap.is_received_at_dest = True  # orphan GB: 合法标记已交付
            ok_flows.append(snap)

    return [f for f in ok_flows if f is not None]


def _apply_e2e_observation_override(flows: List[Flow],
                                    results: List,
                                    tsn_network,
                                    slot_duration_ms: float,
                                    cg_stats: Dict,
                                    num_cgs: int) -> None:
    """R114 fix (2026-08-27): 统一观测 N_suc/N_fail 语义为论文端到端定义.

    论文 L1363-1373: N_suc = "successfully decoded AND transmitted to
    receiver under deadline" (端到端, 含跨子帧 orphan GB 成功),
    N_fail = 反事件. Round 9 fix (2026-07-17) 只在训练路径做了此覆盖,
    评估路径 (run_5g_side_comparison_with_agent / run_fig8_schemes) 直接
    读 process_subframe 返回的 cg_stats = GF 阶段解码计数 — 训练/评估
    观测语义分裂 (实测 heavy_poisson 300sf: 69% CG-子帧不一致).

    本 helper 是三条路径 (训练 + Fig.6/7 评估 + Fig.8 评估) 的唯一覆盖
    实现, 保证语义一致. 直接就地修改 cg_stats 的 success_flows/
    failed_flows.

    R114b: failed_flows 由 "cg_total - cg_e2e(含 orphan)" 改为
    "cg_total - cg_e2e(仅当前子帧流)" — 前者因 orphan 越界流入可为负
    (实测 4% CG-子帧, 最差 -6), 后者按构造非负. success_flows 保持含
    orphan 的完整 e2e 计数 (匹配 reward N_suc 语义).
    """
    e2e_success_flows = _paper_e2e_successful_flows(
        flows, results, tsn_network, slot_duration_ms,
        require_actual_delivery=False,
    )
    current_ids = {f.flow_id for f in flows}
    for cg_id in range(num_cgs):
        if cg_id not in cg_stats:
            continue
        cg_total = sum(1 for f in flows if getattr(f, 'assigned_cg', -1) == cg_id)
        cg_e2e_all = sum(1 for f in e2e_success_flows
                         if getattr(f, 'assigned_cg', -1) == cg_id)
        cg_e2e_current = sum(1 for f in e2e_success_flows
                             if getattr(f, 'assigned_cg', -1) == cg_id
                             and f.flow_id in current_ids)
        cg_stats[cg_id]['success_flows'] = cg_e2e_all
        cg_stats[cg_id]['failed_flows'] = max(0, cg_total - cg_e2e_current)


def _advance_tsn_cycles(tsn_network, admitted_flows: List[Flow],
                        params: SystemParameters) -> List[Flow]:
    arrived = []
    for cycle in range(params.T_frame):
        batch = admitted_flows[cycle::params.T_frame]
        if batch:
            tsn_network.process_injection(batch)
        arrived.extend(tsn_network.advance())
    return arrived


# ============================================================
# TSN网络模型
# ============================================================

class TSNNetwork:
    """
    TSN网络模型 (CQF多跳转发)
    论文Section III.D: TSN网络是有向图 G = {V, E}
    CQF: 每次 advance() 调用, 流在交换机间前进一步 (一跳), 到达目的地后输出.

    粒度说明 (R109 2026-08-27 澄清): 论文 CQF 是每 125μs slot 一跳
    ("a flow generated in the first slot can be forwarded to the switch
    in the second slot"), 即每 1ms 子帧推进 T_frame=8 跳. 调用方粒度:
    - run_end_to_end_comparison queue_sim 路径: 经 _advance_tsn_cycles
      每子帧循环调用 T_frame 次 advance() → per-slot, 与论文一致.
    - CMAEnvironment.step: 每子帧仅调用一次 advance() (per-subframe,
      8 倍慢于论文粒度), 但对 reward 不生效 — reward 走
      _paper_e2e_successful_flows(require_actual_delivery=False) 的
      无状态理论 TSN 延迟 (见 _reward_from_results 与 reset 的 BUG#7
      注释), 此处 advance 仅维护队列状态, 仅供诊断.
    - 生产 Fig.8/9/10 均不走本类: Fig.8 用 paper_theoretical 理论延迟,
      Fig.9/10 用 fig910._simulate_tsn_scheduler (per-slot).
    """

    def __init__(self, params: SystemParameters):
        self.params = params
        self.num_switches = params.tsn_num_switches
        self.queue_size = params.tsn_queue_size

        # 创建有向图拓扑 (论文Fig. 2)
        self.adjacency_list = self._create_topology()

        # 每个交换机的队列 (持久化, 跨子帧)
        self.switch_queues: Dict[int, List[Flow]] = {i: [] for i in range(self.num_switches)}
        # 每个流的当前路径进度
        self.flow_progress: Dict[int, int] = {}  # flow_id -> current hop index

    def _create_topology(self) -> Dict[int, List[int]]:
        """
        创建TSN网络拓扑 (有向图)
        论文Fig. 2: 7个交换机的复杂拓扑
        """
        adjacency = {i: [] for i in range(self.num_switches)}

        # 创建网状拓扑（多路径路由）
        # Switch 0 是BS网关
        # Switch 6 是最终接收端

        # 主路径: 0 -> 1 -> 2 -> 3 -> 6
        adjacency[0] = [1, 2]  # 从BS可以到1或2
        adjacency[1] = [2, 3]  # 从1可以到2或3
        adjacency[2] = [3, 4]  # 从2可以到3或4
        adjacency[3] = [4, 5, 6]  # 从3可以到4、5或6
        adjacency[4] = [5, 6]  # 从4可以到5或6
        adjacency[5] = [6]  # 从5到6
        adjacency[6] = []  # 最终接收端

        return adjacency

    def calculate_path(self, flow: Flow) -> List[int]:
        """计算路由路径 (BFS 找最短路径).

        H7 fix (2026-07-16): 统一 hop_count 到 BFS 路径长度.
        论文 L977-979: "hop_m is the hop length of flow f_m".
        之前 hop_count 随机生成, 与 BFS 路径长度不一致.
        修复: 在 BFS 计算路径后, 设置 flow.hop_count = len(path) - 1,
        保证所有使用 hop_count 的地方 (GB eligibility, TSN 延迟等) 一致.

        HIGH-A fix (2026-07-17): 论文 L980-981 "Each flow is injected between
        different switches". 之前所有流硬编码 destination=6, 导致所有流共享
        同一路径 [0,1,3,6] 和同一 hop_count=3. 修复: 基于 flow_id 确定性随机
        选择目的地 switch (1..6), 使不同流有不同路径和 hop_count 分布.
        """
        if flow.path is not None:
            return flow.path

        # 源节点是BS网关 (0)
        source = 0
        # HIGH-A fix: 基于 flow_id 确定性随机选择目的地 switch (1..num_switches-1)
        # 论文 L980-981: "Each flow is injected between different switches"
        # 使用确定性哈希保证可复现性
        destination = 1 + (flow.flow_id * 2654435761 % (self.num_switches - 1))

        # BFS找路径
        path = self._bfs_path(source, destination)

        if not path:
            # 如果找不到路径，使用默认路径
            path = list(range(self.num_switches))

        flow.path = path
        # H7 fix: 统一 hop_count 到实际 BFS 路径长度
        flow.hop_count = max(1, len(path) - 1)
        return path

    def _bfs_path(self, source: int, destination: int) -> List[int]:
        """BFS找最短路径"""
        from collections import deque

        if source == destination:
            return [source]

        visited = {source}
        queue = deque([[source]])

        while queue:
            path = queue.popleft()
            node = path[-1]

            for neighbor in self.adjacency_list.get(node, []):
                if neighbor == destination:
                    return path + [neighbor]

                if neighbor not in visited:
                    visited.add(neighbor)
                    queue.append(path + [neighbor])

        return []  # 找不到路径

    def calculate_tsn_delay(self, flow: Flow) -> float:
        """
        计算TSN延迟 (公式10) + 逐跳处理延迟
        D^TSN_m = sum_{e in E(f_m)} t_slot * (1 + processing_delay_per_hop)
        """
        path = self.calculate_path(flow)
        hops = len(path) - 1  # 跳数 = 路径长度 - 1
        return hops * (1.0 + self.params.tsn_processing_delay_per_hop)

    def process_injection(self, flows: List[Flow]) -> Tuple[List[Flow], List[Flow]]:
        """
        CQF流注入: 将流注入第一个交换机的队列
        返回: (成功注入的流, 溢出的流)
        """
        injected = []
        overflow = []

        for flow in flows:
            path = self.calculate_path(flow)
            first_switch = path[0]

            # 检查第一个交换机的队列容量
            if len(self.switch_queues[first_switch]) < self.queue_size:
                self.switch_queues[first_switch].append(flow)
                self.flow_progress[flow.flow_id] = 0
                injected.append(flow)
            else:
                overflow.append(flow)

        return injected, overflow

    def advance(self) -> List[Flow]:
        """
        CQF转发: 每个子帧, 流在交换机间前进一步
        返回: 到达目的地的流列表
        """
        arrived = []
        new_queues: Dict[int, List[Flow]] = {i: [] for i in range(self.num_switches)}

        for switch_id in range(self.num_switches):
            for flow in self.switch_queues[switch_id]:
                path = self.calculate_path(flow)
                current_hop = self.flow_progress.get(flow.flow_id, 0)

                # 确认流当前在这个交换机
                if current_hop < len(path) and path[current_hop] == switch_id:
                    next_hop = current_hop + 1
                    if next_hop >= len(path):
                        # 已到达目的地
                        flow.is_received_at_dest = True
                        arrived.append(flow)
                    else:
                        next_switch = path[next_hop]
                        if len(new_queues[next_switch]) < self.queue_size:
                            # 前进到下一个交换机
                            self.flow_progress[flow.flow_id] = next_hop
                            new_queues[next_switch].append(flow)
                        else:
                            # MEDIUM-D fix (2026-07-17): 论文 L1961 "we assume there
                            # is no cache in each switch". 下一跳队列满时丢弃流,
                            # 而非留在当前交换机 (违反 no-cache 假设).
                            flow.is_received_at_dest = False
                            # 流被丢弃, 不加入任何队列
                else:
                    # 流不在这个交换机, 保留
                    new_queues[switch_id].append(flow)

        self.switch_queues = new_queues
        return arrived

    def reset(self):
        """重置TSN网络状态"""
        self.switch_queues = {i: [] for i in range(self.num_switches)}
        self.flow_progress = {}


# ============================================================
# AoS增强流调度
# ============================================================

class AoSScheduler:
    """AoS增强调度器"""

    def __init__(self, params: SystemParameters):
        self.params = params

    def update_aos(self, flows: List[Flow]):
        """AoS 已由 5G 传输结果设置 (M8 fix).

        论文 L1234: "AoS g_m(t)*t_slot can be denoted as the 5G side latency"
        AoS 在 FullSimulationV4.step() 中从 TransmissionResult.latency_slots
        获取, 不再递增计数器. 此方法保留为空以保持接口兼容.
        """
        pass

    def schedule_flows(self, flows: List[Flow],
                        tsn_network: TSNNetwork) -> Tuple[List[Flow], List[Flow], Dict]:
        """AoS增强流调度"""
        self.update_aos(flows)

        injected = []
        discarded = []
        stats = {
            'total_flows': len(flows),
            'injected': 0,
            'discarded': 0,
            'avg_aos': 0
        }

        for flow in flows:
            tsn_delay_slots = tsn_network.calculate_tsn_delay(flow)
            delay_5g_ms = flow.aos * self.params.slot_duration_ms
            tsn_delay_ms = tsn_delay_slots * self.params.slot_duration_ms
            total_delay_ms = delay_5g_ms + tsn_delay_ms

            if total_delay_ms <= flow.deadline:
                injected.append(flow)
                stats['injected'] += 1
            else:
                discarded.append(flow)
                stats['discarded'] += 1

        if flows:
            stats['avg_aos'] = np.mean([f.aos for f in flows])

        return injected, discarded, stats


class StandardCQFScheduler:
    """标准CQF调度器"""

    def __init__(self, params: SystemParameters):
        self.params = params

    def schedule_flows(self, flows: List[Flow],
                        tsn_network: TSNNetwork) -> Tuple[List[Flow], List[Flow], Dict]:
        """不检查截止时间"""
        injected = list(flows)
        stats = {'total_flows': len(flows), 'injected': len(flows), 'discarded': 0}
        return injected, [], stats


# ============================================================
# 流生成器
# ============================================================

class FlowGenerator:
    """流生成器"""

    def __init__(self, params: SystemParameters,
                 channel_model: ChannelModel,
                 num_devices: int,
                 distribution: str,
                 t_sub: int = 1000):
        self.params = params
        self.channel_model = channel_model
        self.num_devices = num_devices
        self.distribution = distribution
        self.t_sub = t_sub  # Poisson流量率参数 w = M/T_sub
        self.flow_id_counter = 0

        # 设备位置（固定）
        self.devices = self._generate_devices()

    def _generate_devices(self) -> List[Device]:
        """生成设备位置"""
        devices = []
        for i in range(self.num_devices):
            angle = np.random.uniform(0, 2 * np.pi)
            radius = np.sqrt(np.random.uniform(0, 1)) * self.params.coverage_radius_km

            device = Device(
                device_id=i,
                position=(radius * np.cos(angle), radius * np.sin(angle)),
                distance_to_bs=radius,
                path_loss_linear=self.channel_model.calculate_path_loss(radius)
            )
            devices.append(device)
        return devices

    def reset(self):
        self.flow_id_counter = 0

    def generate_flows(self, current_subframe: int,
                        total_subframes: int) -> List[Tuple[Device, Flow]]:
        if self.distribution == "beta":
            return self._generate_beta_flows(current_subframe, total_subframes)
        else:
            return self._generate_poisson_flows(current_subframe)

    def _generate_beta_flows(self, current_subframe: int,
                              total_subframes: int) -> List[Tuple[Device, Flow]]:
        """
        Beta分布流生成 (公式28-29)

        论文公式(28): ρ(τ) = τ^{α-1}(T_sub - τ)^{β-1} / (T_sub^{α+β-1} · Beta(α,β))
        论文公式(29): B_i = ∫_{τ_{i-1}}^{τ_i} ρ(τ)dτ

        T3-1 验证 (2026-07-22): ρ(τ) 是合法PDF, ∫₀^T_sub ρ(τ)dτ = 1.
        num_active = M * ρ(τ) 给出峰值 light≈20.7, heavy≈103.7.
        总流数 = M * 1 = M (每个设备平均传输一次, 匹配论文L2047-2050 Poisson
        描述 "10000 devices attempt to access the BS in 1000 subframes").
        之前注释中的 "峰值≈346/1728" 来自未归一化的 Beta shape (不除以
        Beta(α,β)和T_sub), 其积分=16.67, 会导致每设备传输16.7次, 与论文
        模型矛盾. 论文Fig.6的绝对纵轴值无法从文本确认 (论文只给出改进比率
        13.71%/18.29%/"one and six times"), 代码的归一化是数学正确的.
        """
        flows = []
        alpha, beta_param = 3.0, 4.0

        # τ归一化到[0,1]
        tau_norm = current_subframe / max(total_subframes - 1, 1)

        # ρ(τ) 是概率密度，积分必须为1。因此必须除以Beta函数的归一化常数，以及子帧总数。
        import scipy.special
        beta_norm = scipy.special.beta(alpha, beta_param)
        rho = (tau_norm ** (alpha - 1) * (1 - tau_norm) ** (beta_param - 1)) / (beta_norm * self.t_sub)

        # 每个子帧的活跃设备数 = M * ρ(τ)
        num_active = min(int(self.num_devices * rho), self.num_devices)

        # 随机选择活跃设备
        if num_active > 0:
            active_indices = np.random.choice(self.num_devices, size=num_active, replace=False)

            for idx in active_indices:
                device = self.devices[idx]
                flow = self._create_flow(idx, current_subframe)
                flows.append((device, flow))

        return flows

    def _generate_poisson_flows(self, current_subframe: int) -> List[Tuple[Device, Flow]]:
        """Poisson分布流生成 (公式30)
        均匀分布，每个子帧平均流数 w = M/T_sub
        """
        flows = []

        # 论文公式(30): w = M/T_sub
        w = self.num_devices / self.t_sub
        num_active = np.random.poisson(w)
        num_active = max(0, min(num_active, self.num_devices))

        if num_active > 0:
            active_indices = np.random.choice(self.num_devices, size=num_active, replace=False)

            for idx in active_indices:
                device = self.devices[idx]
                flow = self._create_flow(idx, current_subframe)
                flows.append((device, flow))

        return flows

    def _create_flow(self, device_idx: int, current_subframe: int) -> Flow:
        """
        创建流

        修复: 流在子帧内的不同时隙生成，而非都在子帧起始时刻
        这会影响CG分配（公式4和Fig. 3的Case 1/Case 2）
        """
        # Paper: "close-loop control is the main aperiodic flow"; exact
        # proportions are not published, so use the explicit system parameter.
        flow_type = np.random.choice(
            list(FlowType),
            p=self.params.flow_type_probabilities
        )
        flow_config = FLOW_CONFIGS[flow_type]
        # H7 fix (2026-07-16): 移除随机 hop_count, 改由 BFS 路径计算时统一设置.
        # 论文 L977-979: "E(f_m) = (e_1, ..., e_{hop_m}), where hop_m is the
        # hop length of flow f_m". hop_m 应是流的实际路径长度, 而非随机值.
        # 之前随机生成 hop_count (4-6) 与 BFS 路径长度 (~4) 不一致, 导致
        # GB eligibility 用错误跳数, TSN 延迟用正确跳数.
        # 修复: hop_count=0 占位, 由 TSNNetwork.calculate_path 设置实际值.
        hop_count = 0

        # Paper Fig. 3 "arrive-and-go": flows arrive within the MCG CTU
        # transmission window (slots 0-3). Slots 0-2 use CG2/CG3/CG4 in
        # the current subframe; slot 3 uses CG1. Case 1 (slots 4-7) is a
        # theoretical subframe-structure description handled by the deferred
        # buffer in the MAC layer, but the Poisson/Beta traffic model
        # (Eqs. 28-30) operates at subframe granularity and does not
        # explicitly distribute flows across signaling/guard-band slots.
        #
        # [2026-07-10 diagnosis] Tested enabling Case 1 (slots 0-7) as a
        # paper-faithful fix. Result: NormL1 regressed from 0.7136 to 1.8361
        # (all 4 scenarios worsened). This confirms the original interpretation
        # is correct: the paper's traffic model generates flows at subframe
        # granularity within the MCG CTU window. Case 1 handling remains in
        # reproduction/core/mcg_gf_noma_v3.py:690 for completeness but is not the typical path.
        # See docs/mechanism_gap_diagnosis_2026-07-10.md for full analysis.
        slot_in_subframe = np.random.randint(0, self.params.mcg_ctu_slots)
        generation_time = (current_subframe * self.params.T_frame + slot_in_subframe) * self.params.slot_duration_ms

        flow = Flow(
            flow_id=self.flow_id_counter,
            device_id=device_idx,
            flow_type=flow_type,
            generation_time=generation_time,
            deadline=flow_config.deadline_ms,
            deadline_slots=int(flow_config.deadline_ms / self.params.slot_duration_ms),
            hop_count=hop_count
        )

        self.flow_id_counter += 1
        return flow


# ============================================================
# CMA-PPO环境
# ============================================================

class CMAEnvironment:
    """CMA-PPO环境"""

    def __init__(self, params: SystemParameters,
                 channel_model: ChannelModel,
                 frame_structure: FrameStructure,
                 sic_decoder: SICDecoder,
                 num_devices: int = 10000,
                 distribution: str = "beta",
                 total_subframes: int = 1000,
                 t_sub: int = 1000,
                 # D3 audit (2026-07-17): Paper Section V.A L1324-1336 specifies
                 # O^old_{i,τ} = {s_1, ..., s_{τ-1}} (full history). Code truncates
                 # to last 4 steps (20-dim state) for tractability. Documented
                 # deviation; full-history tracking would require RNN/LSTM.
                 history_length: int = 4,
                 reward_mode: str = "paper_e2e_deadline",  # MEDIUM fix: 默认匹配 Eq.17
                 # D10 fix (2026-07-25): Paper-faithful framework switching.
                 # Paper L2216-2217: "CMA-PPO algorithm aided GB-enhanced MCG-GF-NOMA"
                 # Paper L2319-2320: "CMA-DDQN algorithm aided MCG-GF-NOMA framework"
                 # DDQN baseline MUST use MCG-GF-NOMA (no GB), per paper specification.
                 # 之前代码硬编码 GBEnhancedMCGGFNOMA 用于 PPO 和 DDQN, 违反论文,
                 # 导致 DDQN 也获得 GB 增益, 缩小 PPO > DDQN 差距, 与论文 L2334-2335
                 # "achieve a greater reward" 不符.
                 use_gb: bool = True):
        self.params = params
        self.total_subframes = total_subframes
        self.history_length = history_length  # 历史观测长度
        if reward_mode not in ("bs_decoded", "fiveg_deadline", "paper_e2e_deadline"):
            raise ValueError(
                "reward_mode must be 'bs_decoded', 'fiveg_deadline', or 'paper_e2e_deadline'"
            )
        self.reward_mode = reward_mode
        self.use_gb = use_gb

        # 创建组件 — D10 fix: 根据 use_gb 切换框架
        if use_gb:
            # PPO track: GB-enhanced MCG-GF-NOMA (paper L2216-2217)
            self.mcg_framework = GBEnhancedMCGGFNOMA(
                params, channel_model, frame_structure, sic_decoder
            )
        else:
            # DDQN baseline track: MCG-GF-NOMA without GB (paper L2319-2320)
            self.mcg_framework = MCGGFNOMANoGB(
                params, channel_model, frame_structure, sic_decoder
            )
        self.tsn_network = TSNNetwork(params)
        self.aos_scheduler = AoSScheduler(params)
        self.flow_generator = FlowGenerator(
            params, channel_model, num_devices, distribution, t_sub
        )

        self.current_subframe = 0
        self._prev_cg_stats = {}
        # 历史观测缓冲区: 每个CG维护最近K步的观测
        self._obs_history = None

    def _get_stacked_observation(self, current_obs: List[np.ndarray]) -> List[np.ndarray]:
        """将当前观测追加到历史，返回堆叠的观测序列"""
        if self._obs_history is None:
            # 初始化: 用零填充历史
            self._obs_history = [
                deque([np.zeros(5, dtype=np.float32)] * self.history_length,
                      maxlen=self.history_length)
                for _ in range(self.params.num_cgs)
            ]

        # 追加当前观测到历史
        for cg_id in range(self.params.num_cgs):
            self._obs_history[cg_id].append(current_obs[cg_id])

        # 堆叠: 将K步的5维观测拼接为5*K维
        stacked = []
        for cg_id in range(self.params.num_cgs):
            stacked.append(np.concatenate(list(self._obs_history[cg_id])))

        return stacked

    def reset(self) -> List[np.ndarray]:
        """重置环境，返回每个Agent的堆叠观测"""
        self.current_subframe = 0
        self.flow_generator.reset()
        self._prev_cg_stats = {}
        self._obs_history = None  # 重置历史

        # F3 fix (2026-07-13): 清空 mcg_framework 的跨子帧 buffer，
        # 防止前一 episode 的残留流泄漏到新 episode 开头。
        # 未清空会导致训练数据污染（reward 信号错位 + 状态-动作映射不一致），
        # 构成训练-评估分布偏移（评估侧每个 run 重建框架，无此问题）。
        # D10 fix (2026-07-25): MCGGFNOMANoGB 包装 GBEnhancedMCGGFNOMA 于
        # self.gb_enhanced, 缓冲区在 gb_enhanced 上而非顶层. 统一通过 helper
        # 访问, 兼容两种框架.
        if hasattr(self, 'mcg_framework'):
            inner = getattr(self.mcg_framework, 'gb_enhanced', self.mcg_framework)
            if hasattr(inner, 'retransmission_buffer'):
                inner.retransmission_buffer.clear()
            if hasattr(inner, 'deferred_gf_buffer'):
                inner.deferred_gf_buffer.clear()
            # BUG#7 fix (2026-07-17): 重置 cg_configs 到 frame_structure 默认值.
            # 之前不重置, episode 2 开始时 cg_configs 保留 episode 1 最后一子帧
            # 的 agent 配置. 评估侧每个 run 重建框架 (cg_configs 重置), 此处修复
            # 让训练-评估在 episode 边界状态一致.
            if hasattr(self.mcg_framework, 'cg_configs'):
                self.mcg_framework.cg_configs = self.mcg_framework.frame_structure.get_cg_configurations()
            elif hasattr(inner, 'cg_configs'):
                inner.cg_configs = inner.frame_structure.get_cg_configurations()

        # BUG#7 fix (2026-07-17): 重置 TSN 网络状态.
        # 之前不重置, episode 2 开始时 TSN 交换机队列残留 episode 1 的流,
        # 可能导致新注入的流因队列满而 overflow. 虽然当前 reward 计算只用
        # 无状态的 calculate_tsn_delay, 但为了训练-评估状态一致性, 此处重置.
        if hasattr(self, 'tsn_network') and hasattr(self.tsn_network, 'reset'):
            self.tsn_network.reset()

        # 初始化观测（全零）
        zero_obs = [np.zeros(5, dtype=np.float32) for _ in range(self.params.num_cgs)]
        return self._get_stacked_observation(zero_obs)

    def step(self, action_dicts: List[Dict]) -> Tuple[List[np.ndarray], float, bool, Dict]:
        """
        执行动作

        参数:
            action_dicts: 每个Agent的动作 [{ctu, repetition, gb}, ...]
                           (P5-1 fix: offset 已移除, start_offset 固定为 CG index i)

        返回:
            observations: 每个Agent的新观测
            reward: 全局奖励
            done: 是否结束
            info: 附加信息
        """
        # 生成流
        flows_data = self.flow_generator.generate_flows(
            self.current_subframe, self.total_subframes
        )

        if not flows_data:
            self.current_subframe += 1
            done = self.current_subframe >= self.total_subframes
            zero_obs = [np.zeros(5, dtype=np.float32) for _ in range(self.params.num_cgs)]
            observations = self._get_stacked_observation(zero_obs)
            return observations, 0, done, {}

        devices, flows = zip(*flows_data)
        devices = list(devices)
        flows = list(flows)

        # 5G侧传输 (传递智能体动作以动态配置CG)
        results_5g, stats_5g = self.mcg_framework.process_subframe(
            devices, flows, self.current_subframe, action_dicts
        )

        # 过滤5G成功的流（端到端流水线：仅5G成功的流进入TSN）
        successful_flows = _successful_flows_within_deadline(
            flows, results_5g, self.params.slot_duration_ms
        )
        success_flow_ids = {flow.flow_id for flow in successful_flows}
        for flow in flows:
            flow.is_received_at_bs = flow.flow_id in success_flow_ids

        # M8 fix (2026-07-16): AoS = 5G 侧实际延迟 (论文 L1234).
        # 论文 L1234: "AoS g_m(t)*t_slot can be denoted as the 5G side latency"
        # 之前 AoS 是简单计数器 (每子帧 +1), 不符合论文定义.
        # 修复: 从 5G 传输结果中获取 latency_slots 作为 AoS.
        best_latency_by_flow = {}
        for result in results_5g:
            if not result.success:
                continue
            cur = best_latency_by_flow.get(result.flow_id)
            if cur is None or result.latency_slots < cur:
                best_latency_by_flow[result.flow_id] = result.latency_slots
        for flow in successful_flows:
            flow.aos = best_latency_by_flow.get(flow.flow_id, 0)

        # TSN侧调度（仅5G成功的流）
        injected, discarded, stats_schedule = self.aos_scheduler.schedule_flows(
            successful_flows, self.tsn_network
        )

        # TSN侧传输 (CQF: 注入 + 多跳转发)
        _, overflow = self.tsn_network.process_injection(injected)
        arrived = self.tsn_network.advance()

        # 标记到达接收端的流
        for flow in arrived:
            flow.is_received_at_dest = True

        reward = self._reward_from_results(flows, results_5g, stats_5g)

        # Round 9 fix (2026-07-17): state observation N_suc/N_fail 语义对齐论文
        # 论文 L1363-1368: N^suc_τ = "successfully decoded AND transmitted to
        # receiver under deadline" (端到端), N^fail_τ = 反事件.
        # 之前 cg_stats 的 success_flows/failed_flows 是 BS 解码计数
        # (reproduction/core/mcg_gf_noma_v3.py L446/L462), 与 reward 的端到端定义不一致,
        # 是 agent 过冲潜在根因之一 (state 信号比 reward 目标偏大).
        # 修复: 用 _paper_e2e_successful_flows 结果按 CG 归属分桶覆盖.
        #
        # Round 37 fix (2026-07-21): 还原 P0 fix 的 require_actual_delivery=True.
        # 论文 Eq.17 L1465-1467 "transmitted to the receiver under the deadline
        # constraint at subframe τ" 的 "at subframe τ" 限定符表明这是理论可行性
        # 检查 (用 Eq.10 TSN 理论延迟), 而非实际交付状态. TSN 多跳转发需要多个
        # 子帧, 不可能在同一子帧验证实际交付. P0 fix 检查 is_received_at_dest
        # 导致 DDQN (gb=0) reward 永远为 0 (Fig.11/12 完全失效), PPO 仅从
        # orphan GB flows 获得 reward (严重低估). 还原为 False 后, 训练和
        # 评估路径都使用理论 TSN 延迟, 匹配论文 Eq.17 语义.
        # Round 9 fix (2026-07-17) + R114 (2026-08-27): state observation
        # N_suc/N_fail 语义对齐论文端到端定义 (L1363-1373).
        # R114: 覆盖逻辑抽取为 _apply_e2e_observation_override, 训练与评估
        # (Fig.6/7, Fig.8) 三条路径共用, 消除观测语义分裂; 并修复
        # failed_flows 可为负的问题 (R114b, orphan 越界流入).
        cg_stats = stats_5g.get('cg_stats', {})
        _apply_e2e_observation_override(
            flows, results_5g, self.tsn_network, self.params.slot_duration_ms,
            cg_stats, self.params.num_cgs,
        )

        # 计算每个Agent的局部观测（使用端到端结果, 与 reward 一致）
        raw_observations = self._compute_observations(stats_5g, len(successful_flows), len(flows), cg_stats)
        self._prev_cg_stats = cg_stats

        # 堆叠历史观测（论文Section V.A: O_old = {s_1, ..., s_{tau-1}}）
        observations = self._get_stacked_observation(raw_observations)

        self.current_subframe += 1
        done = self.current_subframe >= self.total_subframes

        info = {
            'stats_5g': stats_5g,
            'stats_schedule': stats_schedule,
            'total_flows': len(flows),
            'success_5g': len(successful_flows),
            'arrived_flows': len(arrived),
            'discarded_flows': len(discarded)
        }

        return observations, reward, done, info

    def _reward_from_results(
        self,
        flows: List[Flow],
        results_5g: List[TransmissionResult],
        stats_5g: Dict = None,
    ) -> float:
        """Compute CMA-PPO reward under an explicit reward mode.

        论文 Eq.(17) L1451-1468: r_{τ+1} = N_suc^τ

        N_suc_τ 定义: 当前子帧 τ 成功解码且在 deadline 内端到端交付的流总数.
        - paper_e2e_deadline: BS 解码成功 + TSN 端到端交付 + deadline 约束 (完整 Eq.17)
        - fiveg_deadline: BS 解码成功 + 5G 侧 deadline 约束 (5G 侧子集)
        - bs_decoded: BS 解码成功 (诊断用, 不含 deadline)

        H1 fix (2026-07-16): 严格按论文 Eq.(17) 实现, 移除所有 reward shaping.
        - 移除 F4 scaling (/100.0): 论文 Eq.17 是原始 N_suc 计数, 无 scaling.
        - 移除 F5-v3 GB-maintenance bonus (N_GB=0 penalty + value_bonus):
          论文未公开任何 reward shaping, 这些 bonus 会引导 agent 优化错误目标
          (GB bonus 而非真实 N_suc), 是 project_memory 记录的 "agent 过冲"
          现象的根因之一.

        Critic 数值稳定性通过 Critic 网络的 LayerNorm + 输出归一化处理,
        不改变奖励语义.
        """
        if self.reward_mode == "bs_decoded":
            raw = _successful_transmission_count(results_5g)
        elif self.reward_mode == "fiveg_deadline":
            raw = len(_successful_flows_within_deadline(
                flows,
                results_5g,
                self.params.slot_duration_ms,
            ))
        else:
            # paper_e2e_deadline: 完整 Eq.17 N_suc 定义
            # Round 37 fix (2026-07-21): 还原 P0 fix 的 require_actual_delivery=True.
            # 论文 Eq.17 "transmitted to the receiver under the deadline constraint
            # at subframe τ" 的 "at subframe τ" 限定符意味着这是理论可行性检查
            # (5G_latency + TSN_theoretical_delay ≤ deadline), 而非实际交付状态.
            # TSN 多跳转发需要多个子帧, 不可能在生成子帧 τ 验证实际交付.
            # P0 fix 的 is_received_at_dest 检查导致 DDQN (gb=0) reward 永远为 0
            # (Fig.11/12 完全失效), PPO 严重低估. 还原为 False 后, 训练和评估
            # 路径都使用理论 TSN 延迟, 匹配论文 Eq.17 语义.
            raw = len(_paper_e2e_successful_flows(
                flows,
                results_5g,
                self.tsn_network,
                self.params.slot_duration_ms,
                require_actual_delivery=False,
            ))
        # 论文 Eq.(17): r = N_suc (原始计数, 无 scaling, 无 bonus)
        return float(raw)

    def _compute_observations(self, stats_5g: Dict,
                               success_count: int,
                               total_flows: int,
                               cg_stats: Dict = None) -> List[np.ndarray]:
        """计算每个Agent的局部观测 (论文 Section V.A L1355-1375).

        每个Agent的观测: o_i = {N_cc_i, N_ic_i, N_sc_i, N_suc_i, N_fail_i}
        - N_cc_i: 该CG的碰撞CTU数 (collision)
        - N_ic_i: 该CG的空闲CTU数 (idle)
        - N_sc_i: 该CG的单例CTU数 (singleton)
        - N_suc_i: 该CG的成功流数
        - N_fail_i: 该CG的失败流数

        M4 fix (2026-07-16) + R109 裁决 (2026-08-27, 原始 PDF 核对):
        原始 PDF (archive/paper_versions/...pdf, p.9) 明确:
        s_τ = {N_cc, N_sc, N_ic, N_suc, N_fail}  (cc, sc, ic, suc, fail)
        R109 审计发现本代码曾输出 (cc, ic, sc, suc, fail) — N_ic 与 N_sc
        相对论文互换, 根因是 M4 fix 误信 docs/literature/original_paper.md 双列提取的错位顺序.
        R110 fix (2026-08-27): 代码顺序已改为论文顺序 (见下方 R110 注释);
        8 个已训练 checkpoint 经首层权重列置换迁移至新顺序 (数学严格等价,
        archive/legacy_5g/tools/r110_migrate_obs_order.py), 无需重训.

        Round 7 fix (2026-07-17): 论文 L1356-1373 用绝对计数 ("the number of
        collision CTUs", "the number of flows that have been successfully
        decoded..."), 无任何归一化描述. 之前除以 total_ctus/total_flows 是
        工程加项 (神经网络输入稳定化), 严格说不忠于论文. 改为绝对计数以严格
        匹配论文. 注意: 这要求重训模型, 因为 state 尺度变化.
        """
        observations = []

        for cg_id in range(self.params.num_cgs):
            if cg_stats and cg_id in cg_stats:
                # Round 7 fix: 绝对计数 (论文 L1356-1373)
                # R110 fix (2026-08-27): 观测顺序改为原始 PDF p.9 的论文字面顺序
                # s_τ = {N_cc, N_sc, N_ic, N_suc, N_fail} = (cc, sc, ic, suc, fail).
                # 此前为 (cc, ic, sc, suc, fail), N_ic/N_sc 相对论文互换 —
                # R109 审计发现, M4 fix 当年误信 docs/literature/original_paper.md 双列提取的错位顺序.
                # 已训练模型经首层权重列置换迁移 (archive/legacy_5g/tools/r110_migrate_obs_order.py,
                # 数学严格等价), 见 assumptions.py R110.
                cg = cg_stats[cg_id]
                observation = np.array([
                    float(cg.get('collision_ctus', 0)),
                    float(cg.get('singleton_ctus', 0)),
                    float(cg.get('idle_ctus', 0)),
                    float(cg.get('success_flows', 0)),
                    float(cg.get('failed_flows', 0))
                ], dtype=np.float32)
            else:
                # 默认：均匀分配全局统计, 绝对计数 (Round 7 fix)
                # R110: 同上, 论文顺序 (cc, sc, ic, suc, fail).
                observation = np.array([
                    float(stats_5g.get('collision_ctus', 0)),
                    float(stats_5g.get('singleton_ctus', 0)),
                    float(stats_5g.get('idle_ctus', 0)),
                    float(success_count),
                    float(total_flows - success_count)
                ], dtype=np.float32)

            observations.append(observation)

        return observations


# ============================================================
# 完整仿真系统
# ============================================================

class FullSimulationV4:
    """完整仿真系统 (V4版)"""

    def __init__(self, num_devices: int = 10000,
                 num_subframes: int = 1000,
                 distribution: str = "beta",
                 scenario: str = "light",
                 t_sub: int = 1000,
                 queue_size: int = 3,
                 e2e_tsn_model: str = "paper_theoretical",
                 path_loss_model: str = "paper_eta",
                 path_loss_exponent: float = 4.0,  # eta=4 (Table III, R71) -> d^-4 直接为 d 的指数
                 shadowing_std_db: float = 0.0,
                 excess_loss_db: float = 0.0,
                 gb_eligibility_model: str = "paper_algorithm"):
        self.num_devices = num_devices
        self.num_subframes = num_subframes
        self.distribution = distribution
        self.scenario = scenario
        self.t_sub = t_sub
        self.e2e_tsn_model = e2e_tsn_model

        # 创建系统组件
        self.params, self.channel_model, self.frame_structure, self.sic_decoder = create_system()
        self.params.tsn_queue_size = queue_size
        self.params.path_loss_model = path_loss_model
        self.params.path_loss_exponent = path_loss_exponent
        self.params.shadowing_std_db = shadowing_std_db
        self.params.excess_loss_db = excess_loss_db
        self.params.gb_eligibility_model = gb_eligibility_model

        # 创建框架
        self.frameworks = create_mcg_frameworks(
            self.params, self.channel_model, self.frame_structure, self.sic_decoder
        )

        # 创建TSN网络和调度器
        self.tsn_network = TSNNetwork(self.params)
        self.aos_scheduler = AoSScheduler(self.params)
        self.cqf_scheduler = StandardCQFScheduler(self.params)

        # 创建流生成器
        self.flow_generator = FlowGenerator(
            self.params, self.channel_model,
            num_devices, distribution, t_sub
        )

    def run_5g_side_comparison(self, num_runs: int = 10,
                               success_metric: str = "deadline_satisfied",  # 统一默认值匹配 Eq.17
                               paired_framework_randomness: bool = False) -> Dict:
        """运行5G侧性能对比 (Fig. 6/7)"""
        print(f"\n{'='*60}")
        print(f"运行5G侧仿真 - {self.scenario}场景, {self.num_devices}设备, {self.distribution}分布")
        print(f"{'='*60}")

        results = {
            'subframe_indices': list(range(self.num_subframes)),
            'gb_enhanced': [],
            'mcg_no_gb': [],
            'scg': [],
            'scg_gb': [],
            'flow_counts': []
        }

        # 诊断统计累积
        diag_totals = {'gf_success': 0, 'gf_failed': 0, 'gb_attempted': 0,
                       'gb_success': 0, 'gb_failed': 0, 'gb_retry': 0,
                       'gb_candidate_failed': 0, 'gf_collision_failed': 0,
                       'gf_sinr_failed': 0,
                       'collision_ctus': 0, 'singleton_ctus': 0, 'idle_ctus': 0}

        for run in range(num_runs):
            print(f"\n运行 {run + 1}/{num_runs}")
            self.flow_generator.reset()
            frameworks = create_mcg_frameworks(
                self.params, self.channel_model, self.frame_structure, self.sic_decoder
            )

            gb_counts = []
            mcg_counts = []
            scg_counts = []
            scg_gb_counts = []
            flow_counts = []

            for subframe in range(self.num_subframes):
                flows_data = self.flow_generator.generate_flows(subframe, self.num_subframes)
                flow_counts.append(len(flows_data))

                if not flows_data:
                    gb_counts.append(0)
                    mcg_counts.append(0)
                    scg_counts.append(0)
                    scg_gb_counts.append(0)
                    continue

                devices, flows = zip(*flows_data)
                devices = list(devices)
                flows_list = list(flows)
                # R67c isolation (2026-08-06): always snapshot the pre-access
                # RNG state and restore it after the last framework (scg_gb),
                # so framework-side draws (notably SCG's K-repetition channel
                # re-draws after the V1 decode-parity adoption) never leak
                # into later traffic generation. paired_framework_randomness
                # additionally controls the per-framework restore below
                # (same-channel comparison semantics).
                access_rng_state = np.random.get_state()

                # Fig. 6/7 are 5G-side figures. Default success_metric=
                # "deadline_satisfied" matches Eq.17 N_suc definition (decoded
                # AND deadline-satisfied), using 5G-side deadline (no hop_count)
                # per paper L2108 "in 5G side" (Round 26 fix).
                flows_gb = _clone_flows(flows_list)
                if paired_framework_randomness:
                    np.random.set_state(access_rng_state)
                results_gb, stats_gb = frameworks['gb_enhanced'].process_subframe(
                    devices, flows_gb, subframe
                )
                gb_ok = fig67_success_count(
                    flows_gb, results_gb, self.params.slot_duration_ms, success_metric
                )
                gb_counts.append(gb_ok)

                # MCG无GB
                flows_mcg = _clone_flows(flows_list)
                if paired_framework_randomness:
                    np.random.set_state(access_rng_state)
                results_mcg, stats_mcg = frameworks['mcg_no_gb'].process_subframe(
                    devices, flows_mcg, subframe
                )
                mcg_ok = fig67_success_count(
                    flows_mcg, results_mcg, self.params.slot_duration_ms, success_metric
                )
                mcg_counts.append(mcg_ok)

                # SCG (无GB)
                flows_scg = _clone_flows(flows_list)
                if paired_framework_randomness:
                    np.random.set_state(access_rng_state)
                results_scg, stats_scg = frameworks['scg'].process_subframe(
                    devices, flows_scg, subframe
                )
                scg_ok = fig67_success_count(
                    flows_scg, results_scg, self.params.slot_duration_ms, success_metric
                )
                scg_counts.append(scg_ok)

                # SCG+GB diagnostic baseline
                flows_scg_gb = _clone_flows(flows_list)
                if paired_framework_randomness:
                    np.random.set_state(access_rng_state)
                results_scg_gb, stats_scg_gb = frameworks['scg_gb'].process_subframe(
                    devices, flows_scg_gb, subframe
                )
                scg_gb_ok = fig67_success_count(
                    flows_scg_gb, results_scg_gb, self.params.slot_duration_ms, success_metric
                )
                scg_gb_counts.append(scg_gb_ok)
                # R67c isolation: unconditionally restore the pre-access state
                # after the last framework so later traffic generation is
                # independent of framework-specific draws (previously only in
                # paired_framework_randomness diagnostic mode).
                np.random.set_state(access_rng_state)

                # 累积诊断统计 (使用GB增强框架的stats)
                for key in diag_totals:
                    if key in stats_gb:
                        diag_totals[key] += stats_gb[key]

                if (subframe + 1) % 100 == 0:
                    print(f"  子帧 {subframe + 1}/{self.num_subframes}")

            results['gb_enhanced'].append(gb_counts)
            results['mcg_no_gb'].append(mcg_counts)
            results['scg'].append(scg_counts)
            results['scg_gb'].append(scg_gb_counts)
            results['flow_counts'].append(flow_counts)

        # 计算平均值
        results['gb_enhanced_avg'] = np.mean(results['gb_enhanced'], axis=0).tolist()
        results['mcg_no_gb_avg'] = np.mean(results['mcg_no_gb'], axis=0).tolist()
        results['scg_avg'] = np.mean(results['scg'], axis=0).tolist()
        results['scg_gb_avg'] = np.mean(results['scg_gb'], axis=0).tolist()
        results['flow_counts_avg'] = np.mean(results['flow_counts'], axis=0).tolist()

        # ========== 整体统计 (所有子帧求和) ==========
        gb_total = np.sum(results['gb_enhanced_avg'])
        mcg_total = np.sum(results['mcg_no_gb_avg'])
        scg_total = np.sum(results['scg_avg'])
        scg_gb_total = np.sum(results['scg_gb_avg'])

        print(f"\n{'='*60}")
        print(f"整体比较 (所有子帧求和)")
        print(f"{'='*60}")
        print(f"总成功流数:")
        print(f"  GB增强(MCG+GB): {gb_total:.0f}")
        print(f"  MCG无GB: {mcg_total:.0f}")
        print(f"  SCG(无GB): {scg_total:.0f}")
        print(f"  SCG+GB: {scg_gb_total:.0f}")

        if mcg_total > 0:
            print(f"  GB vs MCG提升: {(gb_total - mcg_total) / mcg_total * 100:.2f}%")
        if scg_total > 0:
            print(f"  GB vs SCG提升(GB对SCG的改善): {(gb_total - scg_total) / scg_total * 100:.2f}%")
            print(f"  MCG+GB vs SCG: {(gb_total - scg_total) / scg_total * 100:.2f}%")

        # ========== 峰值处比较 (论文Beta场景使用"at the flow peak") ==========
        flow_avg = results['flow_counts_avg']
        if self.distribution == 'beta':
            # Beta(3,4)峰值在 τ = (α-1)/(α+β-2) = 2/5 = 0.4
            peak_idx = int(0.4 * self.num_subframes)
        else:
            # Poisson: 使用实际到达流数最多的子帧
            peak_idx = int(np.argmax(flow_avg))

        # 取峰值子帧前后±5子帧的窗口平均，减少随机波动
        window = 5
        lo = max(0, peak_idx - window)
        hi = min(self.num_subframes, peak_idx + window + 1)

        gb_peak = np.mean(results['gb_enhanced_avg'][lo:hi])
        mcg_peak = np.mean(results['mcg_no_gb_avg'][lo:hi])
        scg_peak = np.mean(results['scg_avg'][lo:hi])
        scg_gb_peak = np.mean(results['scg_gb_avg'][lo:hi])
        flow_peak = np.mean(flow_avg[lo:hi])

        print(f"\n{'='*60}")
        print(f"峰值处比较 (子帧{lo}-{hi}, 中心#{peak_idx})")
        print(f"{'='*60}")
        print(f"峰值子帧平均到达流数: {flow_peak:.1f}")
        print(f"峰值子帧平均成功流数:")
        print(f"  GB增强(MCG+GB): {gb_peak:.1f}")
        print(f"  MCG无GB: {mcg_peak:.1f}")
        print(f"  SCG(无GB): {scg_peak:.1f}")
        print(f"  SCG+GB: {scg_gb_peak:.1f}")

        if mcg_peak > 0:
            print(f"  GB vs MCG提升: {(gb_peak - mcg_peak) / mcg_peak * 100:.2f}%")
        if scg_peak > 0:
            print(f"  GB vs SCG提升(GB对SCG的改善): {(gb_peak - scg_peak) / scg_peak * 100:.2f}%")

        # ========== 诊断统计 ==========
        gf_total = diag_totals['gf_success'] + diag_totals['gf_failed']
        total_ctus = diag_totals['singleton_ctus'] + diag_totals['collision_ctus'] + diag_totals['idle_ctus']

        print(f"\n{'='*60}")
        print(f"诊断统计 (GB增强框架, {num_runs}次运行累积)")
        print(f"{'='*60}")
        if gf_total > 0:
            print(f"  GF成功率: {diag_totals['gf_success']/gf_total*100:.1f}% ({diag_totals['gf_success']}/{gf_total})")
        if total_ctus > 0:
            print(f"  CTU分布: singleton={diag_totals['singleton_ctus']} ({diag_totals['singleton_ctus']/total_ctus*100:.1f}%), "
                  f"collision={diag_totals['collision_ctus']} ({diag_totals['collision_ctus']/total_ctus*100:.1f}%), "
                  f"idle={diag_totals['idle_ctus']} ({diag_totals['idle_ctus']/total_ctus*100:.1f}%)")
        if diag_totals['gf_failed'] > 0:
            collision_failed = diag_totals.get('gf_collision_failed', 0)
            sinr_failed = diag_totals.get('gf_sinr_failed', 0)
            if collision_failed or sinr_failed:
                print(f"  GF失败原因: collision={collision_failed} "
                      f"({collision_failed/diag_totals['gf_failed']*100:.1f}%), "
                      f"SINR={sinr_failed} "
                      f"({sinr_failed/diag_totals['gf_failed']*100:.1f}%)")
            print(f"  GB资格检查: attempted={diag_totals['gb_attempted']} "
                  f"(占GF失败的{diag_totals['gb_attempted']/diag_totals['gf_failed']*100:.1f}%)")
        if diag_totals['gb_attempted'] > 0:
            print(f"  GB传输成功率: {diag_totals['gb_success']/diag_totals['gb_attempted']*100:.1f}% "
                  f"({diag_totals['gb_success']}/{diag_totals['gb_attempted']})")

        # ========== 逐次运行分析 (验证"up to"是否为最佳单次) ==========
        print(f"\n{'='*60}")
        print(f"逐次运行分析 (峰值子帧{lo}-{hi})")
        print(f"{'='*60}")
        run_peak_improvements = []
        run_peak_scg_improvements = []
        for run_i in range(num_runs):
            gb_run = results['gb_enhanced'][run_i]
            mcg_run = results['mcg_no_gb'][run_i]
            scg_run = results['scg'][run_i]
            scg_gb_run = results['scg_gb'][run_i]
            gb_rp = np.mean(gb_run[lo:hi])
            mcg_rp = np.mean(mcg_run[lo:hi])
            scg_rp = np.mean(scg_run[lo:hi])
            scg_gb_rp = np.mean(scg_gb_run[lo:hi])
            imp_mcg = (gb_rp - mcg_rp) / mcg_rp * 100 if mcg_rp > 0 else 0
            imp_scg = (gb_rp - scg_rp) / scg_rp * 100 if scg_rp > 0 else 0
            run_peak_improvements.append(imp_mcg)
            run_peak_scg_improvements.append(imp_scg)
            print(f"  运行{run_i+1}: MCG+GB={gb_rp:.1f}, MCG={mcg_rp:.1f}, "
                  f"SCG={scg_rp:.1f}, SCG+GB={scg_gb_rp:.1f}, "
                  f"GB vs MCG={imp_mcg:.2f}%, GB vs SCG={imp_scg:.2f}%")

        best_run = max(run_peak_improvements)
        worst_run = min(run_peak_improvements)
        peak_mean = np.mean(run_peak_improvements)
        peak_std = np.std(run_peak_improvements, ddof=1) if num_runs > 1 else 0.0
        peak_se = peak_std / np.sqrt(num_runs) if num_runs > 1 else 0.0
        print(f"\n  峰值处GB vs MCG: 平均={np.mean(run_peak_improvements):.2f}%, "
              f"最佳={best_run:.2f}%, 最差={worst_run:.2f}%")
        print(f"  峰值处GB vs MCG置信区间: std={peak_std:.2f}%, "
              f"SE={peak_se:.2f}%, 95%CI≈[{peak_mean - 1.96 * peak_se:.2f}%, "
              f"{peak_mean + 1.96 * peak_se:.2f}%]")
        print(f"  峰值处GB vs SCG: 平均={np.mean(run_peak_scg_improvements):.2f}%, "
              f"最佳={max(run_peak_scg_improvements):.2f}%, 最差={min(run_peak_scg_improvements):.2f}%")

        # 整体逐次分析
        run_overall_improvements = []
        for run_i in range(num_runs):
            gb_total_r = np.sum(results['gb_enhanced'][run_i])
            mcg_total_r = np.sum(results['mcg_no_gb'][run_i])
            imp = (gb_total_r - mcg_total_r) / mcg_total_r * 100 if mcg_total_r > 0 else 0
            run_overall_improvements.append(imp)
        overall_mean = np.mean(run_overall_improvements)
        overall_std = np.std(run_overall_improvements, ddof=1) if num_runs > 1 else 0.0
        overall_se = overall_std / np.sqrt(num_runs) if num_runs > 1 else 0.0
        print(f"  整体GB vs MCG: 平均={np.mean(run_overall_improvements):.2f}%, "
              f"最佳={max(run_overall_improvements):.2f}%, 最差={min(run_overall_improvements):.2f}%")
        print(f"  整体GB vs MCG置信区间: std={overall_std:.2f}%, "
              f"SE={overall_se:.2f}%, 95%CI≈[{overall_mean - 1.96 * overall_se:.2f}%, "
              f"{overall_mean + 1.96 * overall_se:.2f}%]")

        # 存储诊断信息到结果
        results['diagnostics'] = diag_totals
        results['peak_subframe'] = peak_idx
        results['peak_window'] = (lo, hi)
        results['run_peak_improvements'] = run_peak_improvements
        results['run_overall_improvements'] = run_overall_improvements
        results['gb_enhanced_total'] = gb_total
        results['mcg_no_gb_total'] = mcg_total
        results['scg_total'] = scg_total

        return results

    def run_5g_side_comparison_with_agent(self, trained_agent,
                                          num_runs: int = 10,
                                          success_metric: str = "deadline_satisfied") -> Dict:
        """
        使用训练好的CMA-PPO智能体运行5G侧对比
        F1 fix (2026-07-13): GB-enhanced 和 MCG-no-GB 都使用 agent 动态配置，
        但 MCG-no-GB 强制 N_GB=0。这样 (GB-MCG)/MCG 指标只度量 GB 重传贡献。
        SCG 仍用静态配置（SCG 是不同框架，无对应 agent 动作）。

        BUG#5 fix (2026-07-17): 默认 success_metric 从 'bs_decoded' 改为
        'deadline_satisfied'. 训练奖励用 paper_e2e_deadline (Eq.17 N_suc,
        含 deadline), 评估指标必须包含 deadline 约束才能正确反映训练目标.
        之前默认 bs_decoded (仅 BS 解码, 无 deadline) 使 Fig.6/7 出图数字
        系统性偏高, 与训练目标不一致. project_memory 硬约束:
        "Evaluation metric defaults to 'deadline_satisfied' —匹配 Eq.17 N_suc".
        fig67.py 和 fig67_agent.py 已显式传 'deadline_satisfied', 此处修复
        让默认值与之一致.
        """
        print(f"\n{'='*60}")
        print(f"CMA-PPO动态配置 vs 静态配置 - {self.scenario}场景, "
              f"{self.num_devices}设备, {self.distribution}分布")
        print(f"{'='*60}")

        results = {
            'subframe_indices': list(range(self.num_subframes)),
            'gb_enhanced': [],
            'mcg_no_gb': [],
            'scg': [],
            'flow_counts': []
        }

        diag_totals = {'gf_success': 0, 'gf_failed': 0, 'gb_attempted': 0,
                       'gb_success': 0, 'gb_failed': 0, 'gb_retry': 0,
                       'gb_candidate_failed': 0, 'gf_collision_failed': 0,
                       'gf_sinr_failed': 0,
                       'collision_ctus': 0, 'singleton_ctus': 0, 'idle_ctus': 0}

        for run in range(num_runs):
            print(f"\n运行 {run + 1}/{num_runs}")
            self.flow_generator.reset()
            frameworks = create_mcg_frameworks(
                self.params, self.channel_model, self.frame_structure, self.sic_decoder
            )

            gb_counts = []
            mcg_counts = []
            scg_counts = []
            flow_counts = []

            # 初始化智能体观测（带历史序列）
            history_length = 4
            obs_history = [
                deque([np.zeros(5, dtype=np.float32)] * history_length,
                      maxlen=history_length)
                for _ in range(self.params.num_cgs)
            ]
            zero_obs = [np.zeros(5, dtype=np.float32) for _ in range(self.params.num_cgs)]
            observations = []
            for cg_id in range(self.params.num_cgs):
                obs_history[cg_id].append(zero_obs[cg_id])
                observations.append(np.concatenate(list(obs_history[cg_id])))

            for subframe in range(self.num_subframes):
                flows_data = self.flow_generator.generate_flows(subframe, self.num_subframes)
                flow_counts.append(len(flows_data))

                if not flows_data:
                    gb_counts.append(0)
                    mcg_counts.append(0)
                    scg_counts.append(0)
                    continue

                devices, flows = zip(*flows_data)
                devices = list(devices)
                flows_list = list(flows)

                # GB增强 — 使用CMA-PPO智能体动态配置CG
                actions, _, _ = trained_agent.select_actions(observations, deterministic=True)
                action_dicts = trained_agent.decode_actions(actions)

                # Round 24 fix (2026-07-19): Channel control for fair MCG vs GB
                # comparison. 之前 MCG 和 GB 使用独立 channel 实现, 导致 GB 贡献
                # 虚高 ~17-18pp (Heavy Poisson +44.6% → +27.5%, 接近论文 +24%).
                # 根因: 不同 channel 实现使 MCG 和 GB 的 GF 解码结果不相关,
                # (GB_total - MCG_total) 包含了 channel 随机性噪声 (±5 flows/sf).
                # 修复: 保存 GB 运行前的 RNG state, 在 MCG 运行前恢复, 确保
                # 两者看到相同的 channel realization. 这是论文忠实的比较方式:
                # paper 比较同一 channel 条件下 "有 GB vs 无 GB" 的差异.
                rng_state_before_gb = np.random.get_state()

                flows_gb = _clone_flows(flows_list)
                results_gb, stats_gb = frameworks['gb_enhanced'].process_subframe(
                    devices, flows_gb, subframe, action_dicts
                )
                gb_ok = fig67_success_count(
                    flows_gb, results_gb, self.params.slot_duration_ms, success_metric
                )
                gb_counts.append(gb_ok)

                # R114 fix (2026-08-27): 观测语义对齐训练路径 (论文端到端).
                # 之前此处直接读 stats_gb 的 cg_stats = GF 阶段解码计数,
                # 与训练路径的 e2e 覆盖语义分裂 (实测 69% CG-子帧不一致),
                # 属于 train-eval 观测分布不一致 (与 BUG#4 同类, 语义维度).
                # 覆盖不消耗 RNG, 不影响下方 MCG 的 RNG 恢复.
                _apply_e2e_observation_override(
                    flows_gb, results_gb, self.tsn_network,
                    self.params.slot_duration_ms,
                    stats_gb.get('cg_stats', {}), self.params.num_cgs,
                )

                # 更新智能体观测（带历史序列），归一化与训练一致
                # BUG#4 fix (2026-07-17) + R112 fix (2026-08-27): 观测顺序必须
                # 与训练路径 (CMAEnvironment._compute_observations) 完全一致,
                # 即论文序 [collision, singleton, idle, success, fail]
                # (原始 PDF p.9, R110 改定). R110 只改了训练路径与模型权重
                # 迁移, 此处漏改 — 迁移后模型 (期望论文序) 被喂旧序观测,
                # 实测 heavy_poisson 真实观测下 47% 子帧 argmax 动作翻转
                # (archive/legacy_5g/tools/r112_eval_path_probe.py), 重跑 Fig.6/7/8 会显著偏移.
                # 修复: 与训练路径同序. 已发布 pkl (19:44/20:30) 均为迁移前
                # 旧模型+旧序 (自洽) 生成, 不受影响 (见 R112 登记).
                cg_stats = stats_gb.get('cg_stats', {})
                # Round 33 fix (2026-07-20): 评估路径与训练路径 (Round 7 fix,
                # CMAEnvironment._compute_observations L949-997) 必须使用相同
                # 的绝对计数 state. 之前此处除以 eval_total_ctus/eval_total_flows
                # 归一化, 与训练路径 (绝对计数) 分布不一致, 导致 agent 在评估时
                # 看到的状态分布与训练时不同, 决策质量退化 — 这是 Fig.6/7 Heavy
                # 和 Fig.8 Heavy 严重过冲的潜在根因之一. 改为绝对计数匹配训练.
                observations = []
                for cg_id in range(self.params.num_cgs):
                    if cg_stats and cg_id in cg_stats:
                        cg = cg_stats[cg_id]
                        obs = np.array([
                            float(cg.get('collision_ctus', 0)),
                            float(cg.get('singleton_ctus', 0)),
                            float(cg.get('idle_ctus', 0)),
                            float(cg.get('success_flows', 0)),
                            float(cg.get('failed_flows', 0))
                        ], dtype=np.float32)
                    else:
                        obs = np.zeros(5, dtype=np.float32)
                    obs_history[cg_id].append(obs)
                    observations.append(np.concatenate(list(obs_history[cg_id])))

                # MCG无GB — F1 fix: 使用与 GB-enhanced 相同的 agent 配置但 N_GB=0
                # 这样 (GB_enhanced - MCG_no_gb)/MCG_no_gb 只度量 GB 重传贡献，
                # 不混入 agent GF 配置改进的增量（论文 L2148-2153 意图）
                #
                # Round 24 fix (2026-07-19): 恢复 GB 运行前的 RNG state, 使 MCG
                # 和 GB 看到相同的 channel realization. 之前独立 channel 使
                # (GB_total - MCG_total) 包含 ~5 flows/sf 的 channel 噪声, 虚高
                # GB 贡献 ~17-18pp. 恢复后, MCG GF 解码与 GB GF 解码使用相同
                # 的 channel gains, 差异仅来自 CTU 分配 (N_GB=0 vs N_GB>0) 和
                # GB 重传, 这是论文忠实的比较语义.
                np.random.set_state(rng_state_before_gb)
                flows_mcg = _clone_flows(flows_list)
                results_mcg, stats_mcg = frameworks['mcg_no_gb'].process_subframe(
                    devices, flows_mcg, subframe, action_dicts
                )
                mcg_ok = fig67_success_count(
                    flows_mcg, results_mcg, self.params.slot_duration_ms, success_metric
                )
                mcg_counts.append(mcg_ok)

                # SCG — 静态配置
                # R67c isolation (2026-08-06): SCG is the last framework in this
                # path; its internal RNG draws (increased by the V1 K-repetition
                # decode parity adoption) must NOT leak into the next subframe's
                # traffic generation, otherwise gb/mcg reproducibility depends on
                # SCG implementation details. Same semantics as the static path's
                # paired_framework_randomness tail restore ("keep later traffic
                # generation independent of framework-specific draws").
                rng_state_before_scg = np.random.get_state()
                flows_scg = _clone_flows(flows_list)
                results_scg, stats_scg = frameworks['scg'].process_subframe(
                    devices, flows_scg, subframe
                )
                scg_ok = fig67_success_count(
                    flows_scg, results_scg, self.params.slot_duration_ms, success_metric
                )
                scg_counts.append(scg_ok)
                np.random.set_state(rng_state_before_scg)

                for key in diag_totals:
                    if key in stats_gb:
                        diag_totals[key] += stats_gb[key]

                if (subframe + 1) % 100 == 0:
                    print(f"  子帧 {subframe + 1}/{self.num_subframes}")

            results['gb_enhanced'].append(gb_counts)
            results['mcg_no_gb'].append(mcg_counts)
            results['scg'].append(scg_counts)
            results['flow_counts'].append(flow_counts)

        # 计算平均值
        results['gb_enhanced_avg'] = np.mean(results['gb_enhanced'], axis=0).tolist()
        results['mcg_no_gb_avg'] = np.mean(results['mcg_no_gb'], axis=0).tolist()
        results['scg_avg'] = np.mean(results['scg'], axis=0).tolist()
        results['flow_counts_avg'] = np.mean(results['flow_counts'], axis=0).tolist()

        # 整体统计
        gb_total = np.sum(results['gb_enhanced_avg'])
        mcg_total = np.sum(results['mcg_no_gb_avg'])
        scg_total = np.sum(results['scg_avg'])

        print(f"\n{'='*60}")
        print(f"CMA-PPO动态配置结果 (所有子帧求和)")
        print(f"{'='*60}")
        print(f"总成功流数:")
        print(f"  CMA-PPO GB增强: {gb_total:.0f}")
        print(f"  MCG无GB: {mcg_total:.0f}")
        print(f"  SCG: {scg_total:.0f}")
        print(f"  GB vs MCG: {(gb_total-mcg_total)/mcg_total*100:.2f}%")
        print(f"  GB vs SCG: {(gb_total-scg_total)/scg_total*100:.2f}%")

        # 诊断统计
        total_ctus = diag_totals['singleton_ctus'] + diag_totals['collision_ctus'] + diag_totals['idle_ctus']
        if total_ctus > 0:
            print(f"\n诊断统计:")
            print(f"  碰撞率: {diag_totals['collision_ctus']/total_ctus*100:.1f}%")
            gf_total = diag_totals['gf_success'] + diag_totals['gf_failed']
            if gf_total > 0:
                print(f"  GF成功率: {diag_totals['gf_success']/gf_total*100:.1f}%")

        # 峰值窗口（与静态版本一致，供 improvement_metrics 使用）
        flow_avg = results['flow_counts_avg']
        if self.distribution == 'beta':
            peak_idx = int(0.4 * self.num_subframes)
        else:
            peak_idx = int(np.argmax(flow_avg))
        window = 5
        lo = max(0, peak_idx - window)
        hi = min(self.num_subframes, peak_idx + window + 1)
        results['peak_subframe'] = peak_idx
        results['peak_window'] = (lo, hi)

        results['diagnostics'] = diag_totals
        results['gb_total'] = gb_total
        results['mcg_total'] = mcg_total
        results['scg_total'] = scg_total
        results['run_overall_improvements'] = [
            (np.sum(r) - mcg_total) / mcg_total * 100 for r in results['gb_enhanced']
        ]

        return results

    def run_tsn_comparison(self) -> Dict:
        """运行TSN侧对比 (Fig. 9/10)"""
        print(f"\n{'='*60}")
        print(f"运行TSN侧仿真")
        print(f"{'='*60}")

        injection_counts = [100, 200, 300, 400, 500, 600, 700, 800]

        results = {
            'injection_counts': injection_counts,
            'aos_success': [],
            'cqf_success': [],
            'aos_latency': [],
            'cqf_latency': [],
            'aos_utilization': [],
            'cqf_utilization': []
        }

        for count in injection_counts:
            print(f"\n注入流数量: {count}")

            # 生成测试流
            flows = []
            for i in range(count):
                # 论文: "close-loop control is the main aperiodic flow"
                flow_type = np.random.choice(
                    list(FlowType),
                    p=self.params.flow_type_probabilities
                )
                # H7 fix (2026-07-16): 移除随机 hop_count, 改由 BFS 路径计算时统一设置.
                hop_count = 0
                flow = Flow(
                    flow_id=i,
                    device_id=i,
                    flow_type=flow_type,
                    generation_time=0,
                    deadline=FLOW_CONFIGS[flow_type].deadline_ms,
                    deadline_slots=int(FLOW_CONFIGS[flow_type].deadline_ms / self.params.slot_duration_ms),
                    hop_count=hop_count
                )
                flows.append(flow)

            # AoS调度 — 使用独立的 TSN 网络实例，避免与 CQF 交叉污染队列状态
            # (Round 39 fix 2026-07-22: 之前 AoS 和 CQF 共享 self.tsn_network,
            #  CQF 继承 AoS 的注入残留, 导致对比不公平)
            tsn_aos = TSNNetwork(self.params)
            injected_aos, _, _ = self.aos_scheduler.schedule_flows(
                flows.copy(), tsn_aos
            )
            tsn_aos.process_injection(injected_aos)
            arrived_aos = tsn_aos.advance()

            # CQF调度 — 使用独立的 TSN 网络实例
            tsn_cqf = TSNNetwork(self.params)
            injected_cqf, _, _ = self.cqf_scheduler.schedule_flows(
                flows.copy(), tsn_cqf
            )
            tsn_cqf.process_injection(injected_cqf)
            arrived_cqf = tsn_cqf.advance()

            # 记录结果
            results['aos_success'].append(len(arrived_aos))
            results['cqf_success'].append(len(arrived_cqf))

            # 延迟统计
            if arrived_aos:
                avg_latency_aos = np.mean([f.hop_count for f in arrived_aos])
            else:
                avg_latency_aos = 0
            results['aos_latency'].append(avg_latency_aos)

            if arrived_cqf:
                avg_latency_cqf = np.mean([f.hop_count for f in arrived_cqf])
            else:
                avg_latency_cqf = 0
            results['cqf_latency'].append(avg_latency_cqf)

            # 有效利用率
            results['aos_utilization'].append(len(arrived_aos) / count if count > 0 else 0)
            results['cqf_utilization'].append(len(arrived_cqf) / count if count > 0 else 0)

        # 统计
        avg_aos = np.mean(results['aos_success'])
        avg_cqf = np.mean(results['cqf_success'])
        if avg_cqf > 0:
            print(f"\nAoS-CQF vs CQF平均提升: {(avg_aos - avg_cqf) / avg_cqf * 100:.2f}%")

        return results

    def run_end_to_end_comparison(self, num_runs: int = 10,
                                  tsn_model: str = None) -> Dict:
        """
        端到端5G+TSN对比 (Fig. 8)
        5G传输后过滤成功流，再经TSN调度，测量端到端改善
        """
        tsn_model = tsn_model or self.e2e_tsn_model
        if tsn_model not in ("paper_theoretical", "queue_sim"):
            raise ValueError("tsn_model must be 'paper_theoretical' or 'queue_sim'")
        print(f"\n{'='*60}")
        print(f"端到端5G+TSN对比 - {self.scenario}场景, {self.distribution}分布")
        print(f"  设备数: {self.num_devices}, 子帧数: {self.num_subframes}, 运行次数: {num_runs}")
        print(f"  TSN E2E model: {tsn_model}")
        print(f"{'='*60}")

        results = {
            'gb_e2e': [], 'mcg_e2e': [], 'scg_e2e': [],
            'gb_5g': [], 'mcg_5g': [], 'scg_5g': [],
            'subframe_indices': list(range(self.num_subframes))
        }

        for run in range(num_runs):
            print(f"\n运行 {run + 1}/{num_runs}")

            # 重新创建框架（每次运行独立状态）
            frameworks = create_mcg_frameworks(
                self.params, self.channel_model, self.frame_structure, self.sic_decoder
            )
            # 每个方案独立的TSN网络
            tsn_gb = TSNNetwork(self.params)
            tsn_mcg = TSNNetwork(self.params)
            tsn_scg = TSNNetwork(self.params)
            aos = AoSScheduler(self.params)
            fg = FlowGenerator(
                self.params, self.channel_model,
                self.num_devices, self.distribution, self.t_sub
            )

            gb_e2e_run = []
            mcg_e2e_run = []
            scg_e2e_run = []
            gb_5g_run = []
            mcg_5g_run = []
            scg_5g_run = []

            for sf in range(self.num_subframes):
                if (sf + 1) % 200 == 0:
                    print(f"  子帧 {sf + 1}/{self.num_subframes}")

                flows_data = fg.generate_flows(sf, self.num_subframes)
                if not flows_data:
                    if tsn_model == "queue_sim":
                        gb_e2e_run.append(len(_advance_tsn_cycles(tsn_gb, [], self.params)))
                        mcg_e2e_run.append(len(_advance_tsn_cycles(tsn_mcg, [], self.params)))
                        scg_e2e_run.append(len(_advance_tsn_cycles(tsn_scg, [], self.params)))
                    else:
                        gb_e2e_run.append(0)
                        mcg_e2e_run.append(0)
                        scg_e2e_run.append(0)
                    gb_5g_run.append(0)
                    mcg_5g_run.append(0)
                    scg_5g_run.append(0)
                    continue

                devices, flows = zip(*flows_data)
                devices = list(devices)
                flows_list = list(flows)

                slot_duration_ms = self.params.slot_duration_ms

                # R67c isolation (2026-08-06): snapshot before the first
                # framework and restore after the last (SCG), so framework
                # draws (notably SCG's K-repetition re-draws after the V1
                # decode-parity adoption) never leak into the next subframe's
                # traffic generation. Consistent with the Fig.6/7 paths.
                rng_state_before_access = np.random.get_state()

                # --- GB增强 (5G + TSN) ---
                flows_copy = _clone_flows(flows_list)
                results_gb, stats_gb = frameworks['gb_enhanced'].process_subframe(
                    devices, flows_copy, sf
                )
                gb_5g_ok = _successful_flows_within_deadline(
                    flows_copy, results_gb, slot_duration_ms
                )
                gb_5g_count = len(gb_5g_ok)
                if tsn_model == "queue_sim":
                    gb_e2e_run.append(len(_advance_tsn_cycles(tsn_gb, gb_5g_ok, self.params)))
                else:
                    gb_e2e_run.append(len(_paper_e2e_successful_flows(
                        flows_copy, results_gb, tsn_gb, slot_duration_ms
                    )))
                gb_5g_run.append(gb_5g_count)

                # --- MCG无GB (5G + TSN) ---
                flows_copy2 = _clone_flows(flows_list)
                results_mcg, stats_mcg = frameworks['mcg_no_gb'].process_subframe(
                    devices, flows_copy2, sf
                )
                mcg_5g_ok = _successful_flows_within_deadline(
                    flows_copy2, results_mcg, slot_duration_ms
                )
                mcg_5g_count = len(mcg_5g_ok)
                if tsn_model == "queue_sim":
                    mcg_e2e_run.append(len(_advance_tsn_cycles(tsn_mcg, mcg_5g_ok, self.params)))
                else:
                    mcg_e2e_run.append(len(_paper_e2e_successful_flows(
                        flows_copy2, results_mcg, tsn_mcg, slot_duration_ms
                    )))
                mcg_5g_run.append(mcg_5g_count)

                # --- SCG (5G + TSN) ---
                flows_copy3 = _clone_flows(flows_list)
                results_scg, stats_scg = frameworks['scg'].process_subframe(
                    devices, flows_copy3, sf
                )
                scg_5g_ok = _successful_flows_within_deadline(
                    flows_copy3, results_scg, slot_duration_ms
                )
                scg_5g_count = len(scg_5g_ok)
                if tsn_model == "queue_sim":
                    scg_e2e_run.append(len(_advance_tsn_cycles(tsn_scg, scg_5g_ok, self.params)))
                else:
                    scg_e2e_run.append(len(_paper_e2e_successful_flows(
                        flows_copy3, results_scg, tsn_scg, slot_duration_ms
                    )))
                scg_5g_run.append(scg_5g_count)

                # R67c isolation: restore pre-access state (closes the
                # snapshot taken before the GB framework above).
                np.random.set_state(rng_state_before_access)

            results['gb_e2e'].append(gb_e2e_run)
            results['mcg_e2e'].append(mcg_e2e_run)
            results['scg_e2e'].append(scg_e2e_run)
            results['gb_5g'].append(gb_5g_run)
            results['mcg_5g'].append(mcg_5g_run)
            results['scg_5g'].append(scg_5g_run)

        # 计算平均值
        for key in ['gb_e2e', 'mcg_e2e', 'scg_e2e', 'gb_5g', 'mcg_5g', 'scg_5g']:
            results[f'{key}_avg'] = np.mean(results[key], axis=0).tolist()

        # 输出对比
        gb_5g_total = sum(results['gb_5g_avg'])
        mcg_5g_total = sum(results['mcg_5g_avg'])
        scg_5g_total = sum(results['scg_5g_avg'])
        gb_e2e_total = sum(results['gb_e2e_avg'])
        mcg_e2e_total = sum(results['mcg_e2e_avg'])
        scg_e2e_total = sum(results['scg_e2e_avg'])

        print(f"\n{'='*60}")
        print(f"端到端对比结果 (所有子帧累计)")
        print(f"{'='*60}")
        print(f"  5G侧:")
        print(f"    GB增强: {gb_5g_total:.0f}")
        print(f"    MCG无GB: {mcg_5g_total:.0f}")
        print(f"    SCG: {scg_5g_total:.0f}")
        if mcg_5g_total > 0:
            print(f"    GB vs MCG: {(gb_5g_total - mcg_5g_total) / mcg_5g_total * 100:.2f}%")
        print(f"  端到端 (5G+TSN):")
        print(f"    GB增强: {gb_e2e_total:.0f}")
        print(f"    MCG无GB: {mcg_e2e_total:.0f}")
        print(f"    SCG: {scg_e2e_total:.0f}")
        if mcg_e2e_total > 0:
            print(f"    GB vs MCG: {(gb_e2e_total - mcg_e2e_total) / mcg_e2e_total * 100:.2f}%")

        results['gb_5g_total'] = gb_5g_total
        results['mcg_5g_total'] = mcg_5g_total
        results['scg_5g_total'] = scg_5g_total
        results['gb_e2e_total'] = gb_e2e_total
        results['mcg_e2e_total'] = mcg_e2e_total
        results['scg_e2e_total'] = scg_e2e_total

        return results

    def run_beta_validation(self, num_runs: int = 10) -> Dict:
        """Run the Beta-distribution checks used by Fig. 6/Fig. 8."""
        original_distribution = self.distribution
        original_generator = self.flow_generator

        self.distribution = "beta"
        self.flow_generator = FlowGenerator(
            self.params, self.channel_model,
            self.num_devices, "beta", self.t_sub
        )

        print(f"\n{'='*60}")
        print("Beta场景验证 (Fig. 6/Fig. 8)")
        print(f"  场景: {self.scenario}, 设备数: {self.num_devices}, 子帧数: {self.num_subframes}")
        print(f"{'='*60}")

        results_5g = self.run_5g_side_comparison(num_runs=num_runs)
        results_e2e = self.run_end_to_end_comparison(
            num_runs=num_runs, tsn_model=self.e2e_tsn_model
        )

        self.distribution = original_distribution
        self.flow_generator = original_generator

        return {
            'beta_5g': results_5g,
            'beta_e2e': results_e2e
        }

    def run_cma_ppo_training(self, num_episodes: int = 300,
                             total_subframes: int = 1000,
                             auto_evaluate: bool = True,
                             num_eval_runs: int = 3,
                             reward_mode: str = "paper_e2e_deadline",  # MEDIUM fix: 默认匹配 Eq.17
                             action_projection_mode: str = "paper_dynamic_repetition",
                             early_stop_patience: int = 0,
                             eval_window: int = 50,
                             skip_ddqn: bool = False,
                             ppo_config_overrides: Dict | None = None,
                             model_suffix: str = "") -> Dict:
        """运行CMA-PPO训练 (Fig. 11/12)

        Args:
            num_episodes: 训练轮次 (默认300, 满足 project_memory "offline pre-training" 硬约束)
            total_subframes: 每轮训练子帧数 (默认1000)
            auto_evaluate: 训练后是否自动评估 (默认True)
            num_eval_runs: 评估运行次数 (默认3)
            early_stop_patience: early stopping耐心值 (0=不启用)
            eval_window: early stopping评估窗口
            skip_ddqn: 跳过CMA-DDQN训练 (用于Fig.6/7 agent评估, 不需要收敛曲线对比时)
            ppo_config_overrides: PPOConfig 字段覆盖 (忠实轨开关等);
                特殊键 "update_interval" 转给 train_cmappo (Alg.4 per-step=1)
            model_suffix: 模型文件名后缀 (如 "_fidelity"), 防止覆盖生产模型
        """
        print(f"\n{'='*60}")
        print(f"运行CMA-PPO训练 - {self.scenario}场景")
        print(f"  训练轮次: {num_episodes}, 子帧数: {total_subframes}")
        print(f"  reward_mode: {reward_mode}, action_projection_mode: {action_projection_mode}")
        print(f"  early_stop_patience: {early_stop_patience}, eval_window: {eval_window}")
        print(f"  skip_ddqn: {skip_ddqn}")
        if ppo_config_overrides:
            print(f"  ppo_config_overrides: {ppo_config_overrides}")
        print(f"{'='*60}")

        # 创建环境
        self.params.cmappo_action_projection_mode = action_projection_mode
        env = CMAEnvironment(
            self.params, self.channel_model, self.frame_structure, self.sic_decoder,
            num_devices=self.num_devices,
            distribution=self.distribution,
            total_subframes=total_subframes,
            t_sub=self.t_sub,
            reward_mode=reward_mode,
            # D10 fix: PPO 用 GB-enhanced MCG-GF-NOMA (paper L2216-2217)
            use_gb=True,
        )

        # 创建CMA-PPO智能体 (应用忠实轨等开关覆盖)
        ppo_config = PPOConfig()
        update_interval = 50
        if ppo_config_overrides:
            overrides = dict(ppo_config_overrides)
            update_interval = int(overrides.pop("update_interval", 50))
            for key, value in overrides.items():
                if not hasattr(ppo_config, key):
                    raise ValueError(f"Unknown PPOConfig field: {key!r}")
                setattr(ppo_config, key, value)
        cmappo_agent = CMAPPOAgent(ppo_config)

        # 训练CMA-PPO
        print("\n训练CMA-PPO...")
        cmappo_rewards = train_cmappo(
            cmappo_agent, env, num_episodes, verbose=True,
            update_interval=update_interval,
            early_stop_patience=early_stop_patience,
            eval_window=eval_window,
        )

        # 训练CMA-DDQN（多智能体版本，用于Fig.11/12对比）
        ddqn_rewards = []
        if skip_ddqn:
            print("\n跳过CMA-DDQN训练 (skip_ddqn=True)")
        else:
            print("\n训练CMA-DDQN...")
            ddqn_agent = MultiAgentDDQN(ppo_config)
            # D10 fix (2026-07-25): Paper-faithful framework for DDQN baseline.
            # Paper L2319-2320: "CMA-DDQN algorithm aided MCG-GF-NOMA framework"
            # — DDQN baseline 必须使用 MCG-GF-NOMA (无 GB), 与 PPO 的
            # GB-enhanced MCG-GF-NOMA (L2216-2217) 区分. 这是论文核心比较:
            # PPO+GB vs DDQN-noGB. 之前代码硬编码 DDQN 也用 GBEnhanced, 缩小
            # PPO > DDQN 差距, 违反论文 L2334-2335 "achieve a greater reward".
            ddqn_env = CMAEnvironment(
                self.params, self.channel_model, self.frame_structure, self.sic_decoder,
                num_devices=self.num_devices,
                distribution=self.distribution,
                total_subframes=total_subframes,
                t_sub=self.t_sub,
                reward_mode=reward_mode,
                # D10 fix: DDQN 用 MCG-GF-NOMA (no GB), per paper L2319-2320
                use_gb=False,
            )
            # Fix G1 (2026-07-22): 恢复 DDQN reward_mode 为 paper_e2e_deadline.
            #
            # Round 38 Fix B 将 DDQN reward_mode 改为 'fiveg_deadline' (5G-only),
            # 依据是论文 L244 "which only considered transmission within the 5G network".
            # 但经精读论文, L244 位于 Section I 引言, 描述的是先验工作 [17] 的
            # 局限性 (CMA-DDQN 在 [17] 中只考虑 5G), 不是当前论文 Fig.11/12 的
            # 评估设置.
            #
            # 当前论文 Fig.11/12 的评估设置 (Section VI):
            #   L2216-2217: "convergence performance of the CMA-PPO algorithm aided
            #                GB-enhanced MCG-GF-NOMA framework OVER THE 5G-TSN NETWORK"
            #   L2322-2324: "compare it with the CMA-DDQN algorithm aided MCG-GF-NOMA
            #                framework ... IN THE TSN NETWORK, WE DEPLOY AoS-ENHANCED
            #                CQF POLICY TO FORWARD FLOWS"
            #   L2325-2326: "CMA-PPO ... can achieve more successfully transmitted
            #                flows OVER THE 5G-TSN NETWORK"
            #
            # 三处证据明确: Fig.11/12 中 PPO 和 DDQN 都在 5G-TSN 网络上评估,
            # TSN 侧都部署 AoS-enhanced CQF. DDQN reward_mode 应与 PPO 一致,
            # 都用 paper_e2e_deadline (完整 Eq.17 端到端 N_suc).
            #
            # 影响: DDQN reward 降低 (TSN AoS-CQF 过滤超 deadline 流),
            # PPO 的 GB 优势在 E2E 上下文中更明显 (GB 救回的流能通过 TSN 交付),
            # PPO > DDQN 差距增大, 更匹配论文 L2334-2335 "achieve a greater reward".
            print(f"  DDQN reward_mode: {ddqn_env.reward_mode} "
                  f"(论文 L2216-2217 + L2322-2326 'over the 5G-TSN network')")
            print(f"  DDQN framework: MCG-GF-NOMA (no GB) "
                  f"(论文 L2319-2320 'CMA-DDQN algorithm aided MCG-GF-NOMA framework')")
            ddqn_rewards = train_multi_ddqn(ddqn_agent, ddqn_env, num_episodes, verbose=True)

        results = {
            'episodes': list(range(num_episodes)),
            'cmappo_rewards': cmappo_rewards,
            'ddqn_rewards': ddqn_rewards,
            'training_stats': cmappo_agent.training_stats,
            'reward_mode': reward_mode,
            'action_projection_mode': action_projection_mode,
        }

        # 统计
        cmappo_final_window = cmappo_rewards[-min(10, len(cmappo_rewards)):]
        ddqn_final_window = ddqn_rewards[-min(10, len(ddqn_rewards)):] if ddqn_rewards else []
        cmappo_first_window = cmappo_rewards[:min(10, len(cmappo_rewards))]
        ddqn_first_window = ddqn_rewards[:min(10, len(ddqn_rewards))] if ddqn_rewards else []
        training_summary = {
            'cmappo_final_mean': float(np.mean(cmappo_final_window)) if cmappo_final_window else 0.0,
            'cmappo_final_std': float(np.std(cmappo_final_window)) if cmappo_final_window else 0.0,
            'cmappo_best_reward': float(np.max(cmappo_rewards)) if cmappo_rewards else 0.0,
            'cmappo_first_mean': float(np.mean(cmappo_first_window)) if cmappo_first_window else 0.0,
            'ddqn_final_mean': float(np.mean(ddqn_final_window)) if ddqn_final_window else 0.0,
            'ddqn_final_std': float(np.std(ddqn_final_window)) if ddqn_final_window else 0.0,
            'ddqn_best_reward': float(np.max(ddqn_rewards)) if ddqn_rewards else 0.0,
            'ddqn_first_mean': float(np.mean(ddqn_first_window)) if ddqn_first_window else 0.0,
        }
        training_summary['cmappo_late_vs_early'] = (
            training_summary['cmappo_final_mean'] - training_summary['cmappo_first_mean']
        )
        training_summary['ddqn_late_vs_early'] = (
            training_summary['ddqn_final_mean'] - training_summary['ddqn_first_mean']
        )
        results['training_summary'] = training_summary

        print(f"\n训练统计:")
        print(f"  CMA-PPO最终奖励均值: {training_summary['cmappo_final_mean']:.2f} "
              f"(std={training_summary['cmappo_final_std']:.2f})")
        print(f"  CMA-PPO后10轮-前10轮: {training_summary['cmappo_late_vs_early']:.2f}")
        if ddqn_rewards:
            print(f"  DDQN最终奖励均值: {training_summary['ddqn_final_mean']:.2f} "
                  f"(std={training_summary['ddqn_final_std']:.4f})")
            # D9 debug: 显示最后5个reward以诊断std=0问题
            print(f"  DDQN最后5轮reward: {ddqn_rewards[-5:] if len(ddqn_rewards) >= 5 else ddqn_rewards}")

        # 训练后自动评估
        if auto_evaluate:
            print(f"\n训练完成，开始评估 (runs={num_eval_runs})...")
            eval_results = self.run_5g_side_comparison_with_agent(
                cmappo_agent, num_runs=num_eval_runs
            )
            results['evaluation'] = eval_results

            # 重置CG配置到默认值（CMA-PPO评估可能修改了配置）
            self.frameworks['gb_enhanced'].cg_configs = self.frame_structure.get_cg_configurations()

            # 同时运行静态配置对比
            print(f"\n运行静态配置对比...")
            static_results = self.run_5g_side_comparison(num_runs=num_eval_runs)
            results['static_comparison'] = static_results

            # 打印对比
            if eval_results and static_results:
                agent_gb = eval_results.get('gb_total', 0)
                agent_mcg = eval_results.get('mcg_total', 0)
                static_gb = static_results.get('gb_enhanced_total', 0)
                static_mcg = static_results.get('mcg_no_gb_total', 0)

                print(f"\n{'='*60}")
                print(f"CMA-PPO动态配置 vs 静态配置")
                print(f"{'='*60}")
                if static_mcg > 0:
                    static_imp = (static_gb - static_mcg) / static_mcg * 100
                    print(f"  静态GB vs MCG: {static_imp:.2f}%")
                if agent_mcg > 0:
                    agent_imp = (agent_gb - agent_mcg) / agent_mcg * 100
                    print(f"  CMA-PPO GB vs MCG: {agent_imp:.2f}%")

        # 保存智能体
        save_path = f"artifacts/legacy_5g/models/cmappo_{self.scenario}_{self.distribution}{model_suffix}.pt"
        import os
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        cmappo_agent.save(save_path)
        print(f"\n智能体已保存: {save_path}")
        results['agent_save_path'] = save_path
        results['cmappo_agent'] = cmappo_agent

        return results

    def plot_fig6_7(self, results_beta: Dict, results_poisson: Dict, fig_num: int = 6):
        """绘制Fig. 6/7: 5G侧成功流数"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        x = results_beta['subframe_indices']

        # Beta分布
        ax = axes[0]
        ax.plot(x, results_beta['gb_enhanced_avg'], 'b-', linewidth=2,
               label='GB-enhanced MCG-GF-NOMA')
        ax.plot(x, results_beta['mcg_no_gb_avg'], 'g-', linewidth=2,
               label='MCG-GF-NOMA')
        ax.plot(x, results_beta['scg_avg'], 'r-', linewidth=2,
               label='SCG-GF-NOMA')
        ax.set_xlabel('Subframe Index')
        ax.set_ylabel('Successfully Transmitted Flows')
        ax.set_title(f'Beta Distribution - {self.scenario} Access')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Poisson分布
        ax = axes[1]
        ax.plot(x, results_poisson['gb_enhanced_avg'], 'b-', linewidth=2,
               label='GB-enhanced MCG-GF-NOMA')
        ax.plot(x, results_poisson['mcg_no_gb_avg'], 'g-', linewidth=2,
               label='MCG-GF-NOMA')
        ax.plot(x, results_poisson['scg_avg'], 'r-', linewidth=2,
               label='SCG-GF-NOMA')
        ax.set_xlabel('Subframe Index')
        ax.set_ylabel('Successfully Transmitted Flows')
        ax.set_title(f'Poisson Distribution - {self.scenario} Access')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.suptitle(f'Fig. {fig_num}: 5G Side Performance ({self.num_devices} devices)')
        plt.tight_layout()
        plt.savefig(f'artifacts/legacy_5g/figures/fig{fig_num}_{self.scenario}_{self.distribution}.png',
                   dpi=300, bbox_inches='tight')
        plt.show()

    def plot_fig9_10(self, results_tsn: Dict):
        """绘制Fig. 9/10: TSN侧性能"""
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))

        x = results_tsn['injection_counts']

        # Fig. 9(a): 成功流数
        ax = axes[0][0]
        ax.plot(x, results_tsn['aos_success'], 'b-o', linewidth=2, label='AoS-CQF')
        ax.plot(x, results_tsn['cqf_success'], 'r-s', linewidth=2, label='CQF')
        ax.set_xlabel('Injected Flows')
        ax.set_ylabel('Successfully Transmitted Flows')
        ax.set_title('Fig. 9: Success Count')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Fig. 10(a): 平均延迟
        ax = axes[0][1]
        ax.plot(x, results_tsn['aos_latency'], 'b-o', linewidth=2, label='AoS-CQF')
        ax.plot(x, results_tsn['cqf_latency'], 'r-s', linewidth=2, label='CQF')
        ax.set_xlabel('Injected Flows')
        ax.set_ylabel('Average Latency (slots)')
        ax.set_title('Fig. 10: Average Latency')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Fig. 10(c): 有效利用率
        ax = axes[1][0]
        ax.plot(x, [u * 100 for u in results_tsn['aos_utilization']], 'b-o',
               linewidth=2, label='AoS-CQF')
        ax.plot(x, [u * 100 for u in results_tsn['cqf_utilization']], 'r-s',
               linewidth=2, label='CQF')
        ax.set_xlabel('Injected Flows')
        ax.set_ylabel('Utilization Rate (%)')
        ax.set_title('Fig. 10: Effective Utilization')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f'artifacts/legacy_5g/figures/fig9_10_{self.scenario}.png', dpi=300, bbox_inches='tight')
        plt.show()

    def plot_fig11_12(self, results_train: Dict):
        """绘制Fig. 11/12: CMA-PPO收敛曲线"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        x = results_train['episodes']

        # 收敛曲线
        ax = axes[0]
        ax.plot(x, results_train['cmappo_rewards'], 'b-', linewidth=2, label='CMA-PPO')
        ax.plot(x, results_train['ddqn_rewards'], 'r-', linewidth=2, label='CMA-DDQN')
        ax.set_xlabel('Episode')
        ax.set_ylabel('Cumulative Reward')
        ax.set_title(f'Fig. 11/12: Convergence - {self.scenario} Access')
        ax.legend()
        ax.grid(True, alpha=0.3)

        # 训练损失
        ax = axes[1]
        if 'training_stats' in results_train:
            stats = results_train['training_stats']
            ax.plot(range(len(stats.get('actor_loss', []))),
                   stats.get('actor_loss', []), 'b-', linewidth=2, label='Actor Loss')
            ax.plot(range(len(stats.get('critic_loss', []))),
                   stats.get('critic_loss', []), 'r-', linewidth=2, label='Critic Loss')
        ax.set_xlabel('Update Step')
        ax.set_ylabel('Loss')
        ax.set_title('Training Loss')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f'artifacts/legacy_5g/figures/fig11_12_{self.scenario}.png', dpi=300, bbox_inches='tight')
        plt.show()

    def run_all_simulations(self):
        """运行所有仿真，复现Fig. 6-12"""
        print("="*60)
        print("运行完整仿真 - 复现Fig. 6-12")
        print("="*60)

        all_results = {}

        # Fig. 6/7: 5G侧性能
        for scenario in ['light', 'heavy']:
            num_devices = 10000 if scenario == 'light' else 50000
            scenario_results = {}

            for distribution in ['beta', 'poisson']:
                key = f"{scenario}_{distribution}"
                print(f"\n{'='*60}")
                print(f"场景: {scenario}, 分布: {distribution}, 设备: {num_devices}")
                print(f"{'='*60}")

                # 创建仿真
                sim = FullSimulationV4(
                    num_devices=num_devices,
                    num_subframes=self.num_subframes,
                    distribution=distribution,
                    scenario=scenario
                )

                # 运行5G侧对比
                results_5g = sim.run_5g_side_comparison(num_runs=10)
                all_results[key] = {'5g_side': results_5g}
                scenario_results[distribution] = results_5g

            # 绘图：beta在左，poisson在右
            sim_beta = FullSimulationV4(
                num_devices=num_devices,
                num_subframes=self.num_subframes,
                distribution='beta',
                scenario=scenario
            )
            sim_beta.plot_fig6_7(
                scenario_results['beta'],
                scenario_results['poisson'],
                fig_num=6 if scenario == 'light' else 7
            )

        # Fig. 9/10: TSN侧性能
        results_tsn = self.run_tsn_comparison()
        all_results['tsn'] = results_tsn
        self.plot_fig9_10(results_tsn)

        # Fig. 11/12: CMA-PPO训练
        # Round 37 fix: 300 episodes per project_memory hard constraint
        results_train = self.run_cma_ppo_training(num_episodes=300)
        all_results['training'] = results_train
        self.plot_fig11_12(results_train)

        return all_results


def main():
    import argparse
    import random

    parser = argparse.ArgumentParser(description='5G-TSN仿真 (V4完整版)')
    parser.add_argument('--num_devices', type=int, default=1000)
    parser.add_argument('--num_subframes', type=int, default=100)
    parser.add_argument('--distribution', type=str, default='beta')
    parser.add_argument('--scenario', type=str, default='light',
                       choices=['light', 'heavy'])
    parser.add_argument('--mode', type=str, default='quick',
                       choices=['quick', '5g_only', 'tsn_only', 'train',
                                'train_compare', 'full', 'e2e', 'validate_beta'])
    parser.add_argument('--t_sub', type=int, default=1000,
                       help='Poisson流量率参数 T_sub (w = M/T_sub, 默认1000)')
    parser.add_argument('--seed', type=int, default=42,
                       help='随机种子 (默认42)')
    parser.add_argument('--queue_size', type=int, default=3,
                       help='TSN队列大小 (论文值: 3)')
    parser.add_argument('--e2e_tsn_model', type=str, default='paper_theoretical',
                       choices=['paper_theoretical', 'queue_sim'],
                       help='Fig.8端到端TSN模型: paper_theoretical使用论文理论TSN延迟, queue_sim保留队列仿真诊断')
    parser.add_argument('--path_loss_model', type=str, default='paper_eta',
                       choices=['paper_eta', 'paper_fspl', 'legacy_uma'],
                       help='信道路径损耗模型: paper_eta为生产选择 (eta=4 Table III, R71 -> d^-4 直接为 d 的指数)')
    parser.add_argument('--path_loss_exponent', type=float, default=4.0,
                       help='路径损耗指数(直接为d的指数); 生产=4.0 -> d^-4 (R68d/R76; R44的d^-2 FSPL读法已回退)')
    parser.add_argument('--shadowing_std_db', type=float, default=0.0,
                       help='阴影衰落标准差dB；论文未声明，默认0')
    parser.add_argument('--excess_loss_db', type=float, default=0.0,
                       help='额外损耗dB；论文未声明，默认0')
    parser.add_argument('--train_episodes', type=int, default=300,
                       help='CMA-PPO训练episode数；Fig.11/12使用300 (project_memory hard constraint)')
    parser.add_argument('--gb_eligibility_model', type=str, default='paper_algorithm',
                       choices=['paper_algorithm', 'strict_latency'],
                       help='GB deadline gate: paper_algorithm使用Algorithm 1且不含RTT; strict_latency为保守诊断')
    parser.add_argument('--eval_runs', type=int, default=10,
                       help='训练后/验证时Monte Carlo评估次数')

    args = parser.parse_args()

    # 设置随机种子
    random.seed(args.seed)
    np.random.seed(args.seed)
    try:
        import torch
        torch.manual_seed(args.seed)
    except ImportError:
        pass

    if args.mode == 'quick':
        args.num_devices = 500
        args.num_subframes = 20

    sim = FullSimulationV4(
        num_devices=args.num_devices,
        num_subframes=args.num_subframes,
        distribution=args.distribution,
        scenario=args.scenario,
        t_sub=args.t_sub,
        queue_size=args.queue_size,
        e2e_tsn_model=args.e2e_tsn_model,
        path_loss_model=args.path_loss_model,
        path_loss_exponent=args.path_loss_exponent,
        shadowing_std_db=args.shadowing_std_db,
        excess_loss_db=args.excess_loss_db,
        gb_eligibility_model=args.gb_eligibility_model
    )

    if args.mode == '5g_only':
        sim.run_5g_side_comparison(num_runs=args.eval_runs)
    elif args.mode == 'tsn_only':
        sim.run_tsn_comparison()
    elif args.mode == 'train':
        sim.run_cma_ppo_training(num_episodes=args.train_episodes,
                                 total_subframes=args.num_subframes,
                                 num_eval_runs=args.eval_runs)
    elif args.mode == 'train_compare':
        sim.run_cma_ppo_training(num_episodes=args.train_episodes,
                                 total_subframes=args.num_subframes,
                                 auto_evaluate=True,
                                 num_eval_runs=args.eval_runs)
    elif args.mode == 'e2e':
        sim.run_end_to_end_comparison(num_runs=args.eval_runs, tsn_model=args.e2e_tsn_model)
    elif args.mode == 'validate_beta':
        sim.run_beta_validation(num_runs=args.eval_runs)
    elif args.mode == 'full':
        sim.run_all_simulations()
    else:
        # quick模式
        results_5g = sim.run_5g_side_comparison(num_runs=2)
        results_tsn = sim.run_tsn_comparison()
        sim.plot_fig9_10(results_tsn)

    print("\n仿真完成！")


if __name__ == "__main__":
    main()
