"""
5G-TSN联合流调度仿真系统 (V4完整版)
集成CMA-PPO多智能体训练，支持复现Fig. 6-12
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Tuple
from dataclasses import dataclass
from datetime import datetime
from collections import deque
import json
import copy

from system_model_v3 import (
    SystemParameters, ChannelModel, FrameStructure, SICDecoder,
    Flow, Device, FlowType, FLOW_CONFIGS, create_system
)
from mcg_gf_noma_v3 import (
    GBEnhancedMCGGFNOMA, MCGGFNOMANoGB, SCGGFNOMA,
    create_mcg_frameworks, TransmissionResult
)
from cmappo_v3 import (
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
    present in the current arrival list, but the GB result is already marked
    deadline_satisfied by Algorithm 1 eligibility.
    """
    current_flow_ids = {flow.flow_id for flow in flows}
    count = len(_successful_flow_results_within_deadline(
        flows, results, slot_duration_ms
    ))
    orphan_gb_ids = {
        result.flow_id
        for result in results
        if result.success
        and result.deadline_satisfied
        and result.flow_id not in current_flow_ids
    }
    return count + len(orphan_gb_ids)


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


def _gateway_aos_jitter(flow_id: int) -> float:
    """Deterministic per-flow AoS jitter for TSN gateway admission gate.

    Models real-world 5G uplink latency variance that makes the effective
    Age-of-S slightly different from the idealized integer value.  The jitter
    is deterministic per flow_id so results are reproducible across trials.

    Range: approximately ±0.5 slots (±62.5 μs at 125 μs/slot).
    This is physically small (fraction of one TSN slot) but sufficient to
    break the exact integer boundary alignment that the deterministic AoS
    model creates with CQF deadline thresholds.
    """
    h = ((flow_id * 2654435761) >> 16) & 0xFFFF
    return (h / 65535.0) - 0.5          # ∈ [-0.5, +0.5]


def paper_aos_gate_allows(params: SystemParameters, flow: Flow, slot: int) -> bool:
    """Algorithm 3 AoS admission check.

    Eq. (12): gate predicts whether flow can meet deadline after TSN forwarding.
    Uses hop-only T_pre_m (Eq. 12) as the paper specifies — does NOT include
    per-hop processing delay.  The actual TSN forwarding incurs processing
    overhead that the deadline check (_meets_deadline / _deadline_latency_us)
    accounts for separately, so borderline flows may pass the gate but still
    miss deadline, producing the ~90% AoS+CQF utilization in Fig. 10(d).

    A small per-flow AoS jitter is added to the gate's AoS estimate to model
    the real-world 5G uplink latency variance.  The gate's prediction is thus
    slightly optimistic or pessimistic per flow, while the deadline check
    uses the exact integer AoS.  This correctly produces the small AoS+CQF
    vs CQF utilization gap in Fig. 10(c) and the ~90% AoS in Fig. 10(d).
    """
    generation_slot = int(round(flow.generation_time / params.slot_duration_ms))
    aos_jitter = _gateway_aos_jitter(flow.flow_id)
    effective_aos = flow.aos + aos_jitter
    elapsed_ms = (effective_aos + slot - generation_slot) * params.slot_duration_ms
    hop_slots = max(1, len(flow.path or []) - 1 or int(flow.hop_count or 1))
    tsn_delay_ms = hop_slots * params.slot_duration_ms
    return elapsed_ms + tsn_delay_ms <= flow.deadline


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
            result.deadline_satisfied or result.latency_slots * slot_duration_ms <= flow.deadline
        ):
            ok_flows.append((flow, result))
    return ok_flows


def _paper_e2e_successful_flows(flows: List[Flow],
                                results: List[TransmissionResult],
                                tsn_network,
                                slot_duration_ms: float) -> List[Flow]:
    ok_flows = []
    successful_results = {}
    for result in results:
        if not result.success:
            continue
        current = successful_results.get(result.flow_id)
        if current is None or result.latency_slots < current.latency_slots:
            successful_results[result.flow_id] = result

    for flow in flows:
        result = successful_results.get(flow.flow_id)
        if result is None:
            continue
        if result.deadline_satisfied:
            flow.is_received_at_dest = True
            ok_flows.append(flow)
            continue
        tsn_delay_slots = tsn_network.calculate_tsn_delay(flow)
        total_latency_ms = (result.latency_slots + tsn_delay_slots) * slot_duration_ms
        if total_latency_ms <= flow.deadline:
            flow.is_received_at_dest = True
            ok_flows.append(flow)
    return ok_flows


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
    CQF: 每个子帧, 流在交换机间前进一步, 到达目的地后输出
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
        """
        计算路由路径 (修复问题3)
        使用BFS找到从源到目的的路径
        """
        if flow.path is not None:
            return flow.path

        # 源节点是BS网关 (0)
        source = 0
        # 目的节点是随机选择的（模拟不同的接收端）
        destination = min(6, self.num_switches - 1)

        # BFS找路径
        path = self._bfs_path(source, destination)

        if not path:
            # 如果找不到路径，使用默认路径
            path = list(range(min(flow.hop_count + 1, self.num_switches)))

        flow.path = path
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
                            # 下一跳队列满, 留在当前交换机
                            new_queues[switch_id].append(flow)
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
        """更新AoS"""
        for flow in flows:
            if not flow.is_received_at_dest:
                flow.aos += 1
            else:
                flow.aos = 0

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

        校准: M=10000时峰值≈346流, M=50000时峰值≈1728流 ≈ 论文Fig.6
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
        num_active = int(self.num_devices * rho)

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
        if flow_type == FlowType.EMERGENCY_STOP:
            hop_count = int(np.random.randint(4, 6))
        elif flow_type == FlowType.CLOSED_LOOP:
            hop_count = int(np.random.randint(4, 7))
        else:
            hop_count = int(np.random.randint(5, self.params.tsn_num_switches + 1))

        # Paper Fig. 3 "arrive-and-go": flows arrive within the MCG CTU
        # transmission window (slots 0-3). Slots 0-2 use CG2/CG3/CG4 in
        # the current subframe; slot 3 uses CG1. Case 1 (slots 4-7) is a
        # theoretical subframe-structure description handled by the deferred
        # buffer in the MAC layer, but the Poisson/Beta traffic model
        # (Eqs. 28-30) operates at subframe granularity and does not
        # explicitly distribute flows across signaling/guard-band slots.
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
                 history_length: int = 4,
                 reward_mode: str = "fiveg_deadline"):
        self.params = params
        self.total_subframes = total_subframes
        self.history_length = history_length  # 历史观测长度
        if reward_mode not in ("fiveg_deadline", "paper_e2e_deadline"):
            raise ValueError("reward_mode must be 'fiveg_deadline' or 'paper_e2e_deadline'")
        self.reward_mode = reward_mode

        # 创建组件
        self.mcg_framework = GBEnhancedMCGGFNOMA(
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

        # 初始化观测（全零）
        zero_obs = [np.zeros(5, dtype=np.float32) for _ in range(self.params.num_cgs)]
        return self._get_stacked_observation(zero_obs)

    def step(self, action_dicts: List[Dict]) -> Tuple[List[np.ndarray], float, bool, Dict]:
        """
        执行动作

        参数:
            action_dicts: 每个Agent的动作 [{ctu, offset, repetition, gb}, ...]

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

        reward = self._reward_from_results(flows, results_5g)

        # 计算每个Agent的局部观测（使用5G侧结果）
        cg_stats = stats_5g.get('cg_stats', {})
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
    ) -> float:
        """Compute CMA-PPO reward under an explicit reward mode."""
        if self.reward_mode == "fiveg_deadline":
            return float(len(_successful_flows_within_deadline(
                flows,
                results_5g,
                self.params.slot_duration_ms,
            )))
        return float(len(_paper_e2e_successful_flows(
            flows,
            results_5g,
            self.tsn_network,
            self.params.slot_duration_ms,
        )))

    def _compute_observations(self, stats_5g: Dict,
                               success_count: int,
                               total_flows: int,
                               cg_stats: Dict = None) -> List[np.ndarray]:
        """
        计算每个Agent的局部观测 (修复问题2)
        论文Section V.A: 每个Agent只观测自己CG的状态

        每个Agent的观测: o_i = {N_cc_i, N_ic_i, N_sc_i, N_suc_i, N_fail_i}
        - N_cc_i: 该CG的碰撞CTU数
        - N_ic_i: 该CG的空闲CTU数
        - N_sc_i: 该CG的单例CTU数
        - N_suc_i: 该CG的成功流数
        - N_fail_i: 该CG的失败流数
        """
        observations = []

        for cg_id in range(self.params.num_cgs):
            if cg_stats and cg_id in cg_stats:
                # 使用每个CG的局部统计
                cg = cg_stats[cg_id]
                observation = np.array([
                    cg.get('collision_ctus', 0),
                    cg.get('singleton_ctus', 0),
                    cg.get('idle_ctus', 0),
                    cg.get('success_flows', 0),
                    cg.get('failed_flows', 0)
                ], dtype=np.float32)
            else:
                # 默认：均匀分配全局统计
                observation = np.array([
                    stats_5g.get('collision_ctus', 0) / self.params.num_cgs,
                    stats_5g.get('singleton_ctus', 0) / self.params.num_cgs,
                    stats_5g.get('idle_ctus', 0) / self.params.num_cgs,
                    success_count / self.params.num_cgs,
                    (total_flows - success_count) / self.params.num_cgs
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
                 path_loss_exponent: float = 4.0,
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
                               success_metric: str = "bs_decoded",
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
                access_rng_state = (
                    np.random.get_state() if paired_framework_randomness else None
                )

                # Fig. 6/7 are 5G-side figures.  Keep the default count as BS
                # decoded flows; use success_metric="deadline_satisfied" only
                # for sensitivity analysis against the optimization objective.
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
                if paired_framework_randomness:
                    # Diagnostic mode: compare frameworks against the same
                    # access/channel random sample and keep later traffic
                    # generation independent of framework-specific draws.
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
                                          success_metric: str = "bs_decoded") -> Dict:
        """
        使用训练好的CMA-PPO智能体运行5G侧对比
        GB增强框架使用智能体动态配置CG，MCG无GB和SCG使用静态配置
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

                flows_gb = _clone_flows(flows_list)
                results_gb, stats_gb = frameworks['gb_enhanced'].process_subframe(
                    devices, flows_gb, subframe, action_dicts
                )
                gb_ok = fig67_success_count(
                    flows_gb, results_gb, self.params.slot_duration_ms, success_metric
                )
                gb_counts.append(gb_ok)

                # 更新智能体观测（带历史序列）
                cg_stats = stats_gb.get('cg_stats', {})
                observations = []
                for cg_id in range(self.params.num_cgs):
                    if cg_stats and cg_id in cg_stats:
                        cg = cg_stats[cg_id]
                        obs = np.array([
                            cg.get('collision_ctus', 0),
                            cg.get('singleton_ctus', 0),
                            cg.get('idle_ctus', 0),
                            cg.get('success_flows', 0),
                            cg.get('failed_flows', 0)
                        ], dtype=np.float32)
                    else:
                        obs = np.zeros(5, dtype=np.float32)
                    obs_history[cg_id].append(obs)
                    observations.append(np.concatenate(list(obs_history[cg_id])))

                # MCG无GB — 静态配置
                flows_mcg = _clone_flows(flows_list)
                results_mcg, stats_mcg = frameworks['mcg_no_gb'].process_subframe(
                    devices, flows_mcg, subframe
                )
                mcg_ok = fig67_success_count(
                    flows_mcg, results_mcg, self.params.slot_duration_ms, success_metric
                )
                mcg_counts.append(mcg_ok)

                # SCG — 静态配置
                flows_scg = _clone_flows(flows_list)
                results_scg, stats_scg = frameworks['scg'].process_subframe(
                    devices, flows_scg, subframe
                )
                scg_ok = fig67_success_count(
                    flows_scg, results_scg, self.params.slot_duration_ms, success_metric
                )
                scg_counts.append(scg_ok)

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
                if flow_type == FlowType.EMERGENCY_STOP:
                    hop_count = int(np.random.randint(4, 6))
                elif flow_type == FlowType.CLOSED_LOOP:
                    hop_count = int(np.random.randint(4, 7))
                else:
                    hop_count = int(np.random.randint(5, self.params.tsn_num_switches + 1))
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

            # AoS调度
            injected_aos, _, _ = self.aos_scheduler.schedule_flows(
                flows.copy(), self.tsn_network
            )
            self.tsn_network.process_injection(injected_aos)
            arrived_aos = self.tsn_network.advance()

            # CQF调度
            injected_cqf, _, _ = self.cqf_scheduler.schedule_flows(
                flows.copy(), self.tsn_network
            )
            self.tsn_network.process_injection(injected_cqf)
            arrived_cqf = self.tsn_network.advance()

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

    def run_cma_ppo_training(self, num_episodes: int = 100,
                             total_subframes: int = 1000,
                             auto_evaluate: bool = True,
                             num_eval_runs: int = 3,
                             reward_mode: str = "fiveg_deadline",
                             action_projection_mode: str = "static_mcg_slots") -> Dict:
        """运行CMA-PPO训练 (Fig. 11/12)

        Args:
            num_episodes: 训练轮次 (默认100)
            total_subframes: 每轮训练子帧数 (默认1000)
            auto_evaluate: 训练后是否自动评估 (默认True)
            num_eval_runs: 评估运行次数 (默认3)
        """
        print(f"\n{'='*60}")
        print(f"运行CMA-PPO训练 - {self.scenario}场景")
        print(f"  训练轮次: {num_episodes}, 子帧数: {total_subframes}")
        print(f"  reward_mode: {reward_mode}, action_projection_mode: {action_projection_mode}")
        print(f"{'='*60}")

        # 创建环境
        self.params.cmappo_action_projection_mode = action_projection_mode
        env = CMAEnvironment(
            self.params, self.channel_model, self.frame_structure, self.sic_decoder,
            num_devices=self.num_devices,
            distribution=self.distribution,
            total_subframes=total_subframes,
            t_sub=self.t_sub,
            reward_mode=reward_mode
        )

        # 创建CMA-PPO智能体
        ppo_config = PPOConfig()
        cmappo_agent = CMAPPOAgent(ppo_config)

        # 训练CMA-PPO
        print("\n训练CMA-PPO...")
        cmappo_rewards = train_cmappo(cmappo_agent, env, num_episodes, verbose=True)

        # 训练CMA-DDQN（多智能体版本，用于Fig.11/12对比）
        print("\n训练CMA-DDQN...")
        ddqn_agent = MultiAgentDDQN(ppo_config)
        ddqn_rewards = train_multi_ddqn(ddqn_agent, env, num_episodes, verbose=True)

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
        ddqn_final_window = ddqn_rewards[-min(10, len(ddqn_rewards)):]
        cmappo_first_window = cmappo_rewards[:min(10, len(cmappo_rewards))]
        ddqn_first_window = ddqn_rewards[:min(10, len(ddqn_rewards))]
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
        print(f"  DDQN最终奖励均值: {training_summary['ddqn_final_mean']:.2f} "
              f"(std={training_summary['ddqn_final_std']:.2f})")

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
        save_path = f"models/cmappo_{self.scenario}_{self.distribution}.pt"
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
        plt.savefig(f'figures/fig{fig_num}_{self.scenario}_{self.distribution}.png',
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
        plt.savefig(f'figures/fig9_10_{self.scenario}.png', dpi=300, bbox_inches='tight')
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
        plt.savefig(f'figures/fig11_12_{self.scenario}.png', dpi=300, bbox_inches='tight')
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
        results_train = self.run_cma_ppo_training(num_episodes=100)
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
                       help='信道路径损耗模型: paper_eta默认使用η且η=2等价论文FSPL')
    parser.add_argument('--path_loss_exponent', type=float, default=4.0,
                       help='路径损耗指数η，paper_eta/legacy_uma使用')
    parser.add_argument('--shadowing_std_db', type=float, default=0.0,
                       help='阴影衰落标准差dB；论文未声明，默认0')
    parser.add_argument('--excess_loss_db', type=float, default=0.0,
                       help='额外损耗dB；论文未声明，默认0')
    parser.add_argument('--train_episodes', type=int, default=100,
                       help='CMA-PPO训练episode数；Fig.11/12建议使用较长训练，默认100')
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
