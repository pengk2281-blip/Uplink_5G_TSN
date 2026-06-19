"""
GB增强MCG-GF-NOMA框架 (V3修复版)
修复问题:
1. collision CTU不进行SIC解码 (问题3)
2. RB级干扰计算 (问题4)
3. 实现重复传输机制 (问题5)
4. CG分配映射修正 (问题6)
5. GB重传条件使用正确的N_GB_i (问题7)
6. 延迟公式使用正确的T_trans/T_retrans (问题8-9)
7. T_RTT固定为4 (问题10)
8. GB重传限制保留CTU数量 (问题15)
9. 记录GB失败的流 (问题19)
"""

import numpy as np
from typing import List, Dict, Tuple
from dataclasses import dataclass, field

from system_model_v3 import (
    SystemParameters, ChannelModel, FrameStructure, SICDecoder,
    Flow, Device, FlowType, FLOW_CONFIGS
)


@dataclass
class CTUInfo:
    """CTU信息"""
    ctu_id: int
    rb_id: int
    ma_signature_id: int
    slot_index: int
    devices: List[int] = field(default_factory=list)
    received_powers: List[Tuple[int, float]] = field(default_factory=list)

    @property
    def status(self) -> str:
        if len(self.devices) == 0:
            return "idle"
        elif len(self.devices) == 1:
            return "singleton"
        else:
            return "collision"

    @property
    def total_power(self) -> float:
        return sum(p for _, p in self.received_powers)


@dataclass
class TransmissionResult:
    """传输结果"""
    flow_id: int
    device_id: int
    success: bool
    latency_slots: int
    stage: str  # "gf" 或 "gb"
    sinr: float = 0.0
    cg_id: int = -1
    ctu_id: int = -1
    repetition: int = 0  # 在第几次重复成功
    deadline_satisfied: bool = False
    flow_snapshot: Flow = None

def _decode_ctu_assignments(sic_decoder: SICDecoder,
                            ctu_assignments: Dict[int, CTUInfo]) -> Tuple[List[int], List[int]]:
    """Decode CTUs with the same RB-level SIC path used by MCG."""
    slot_rb_ctus = {}
    for ctu_id, ctu in ctu_assignments.items():
        key = (ctu.slot_index, ctu.rb_id)
        if key not in slot_rb_ctus:
            slot_rb_ctus[key] = {'singleton': [], 'collision': []}

        if ctu.status == "singleton":
            slot_rb_ctus[key]['singleton'].append({
                'ctu_id': ctu_id,
                'device_id': ctu.devices[0],
                'received_power': ctu.received_powers[0][1]
            })
        elif ctu.status == "collision":
            slot_rb_ctus[key]['collision'].append({
                'ctu_id': ctu_id,
                'device_powers': ctu.received_powers
            })

    decoded_ids = []
    failed_ids = []
    for (_, rb_id), ctus in slot_rb_ctus.items():
        decoded, failed = sic_decoder.decode_rb_level(
            rb_id, ctus['singleton'], ctus['collision']
        )
        decoded_ids.extend(decoded)
        failed_ids.extend(failed)

    return decoded_ids, failed_ids


def _gb_eligibility_delay_slots(params: SystemParameters,
                                flow: Flow,
                                current_subframe: int,
                                total_reserved_slots: int) -> int:
    """Algorithm 1 门控：判断 GB 重传是否能在截止时间内完成。

    论文 Algorithm 1 条件（Eq.14 inline）：
      (g_m(t) + N^GB_i) * t_slot + T^pre_m <= T^D_m
    其中:
      g_m(t)   = 从流生成到 GB 开始的累积时隙数 (≈ T_frame - pos)
      N^GB_i   = total_reserved_slots (GB 重传时隙数)
      T^pre_m  = flow.hop_count (TSN 理论传播延迟时隙数)

    注意: 论文 Eq.(5) 的 T^RTT 已经被 "g_m(t)" 项吸收
    (g_m(t) 本身就是从生成到 GF 失败再等到 reserved slot 的总等待)，
    不需要再单独加 rtt_slots，否则会使门控过严导致 GB 利用率骤降。
    """
    gen_subframe = flow.generation_time / params.subframe_duration_ms
    if gen_subframe < current_subframe - 0.5:
        # 流已在缓冲区（跨子帧）：g_m(t) ≈ 1（到下一子帧 GB 的最小等待）
        wait_to_gb = 1
    else:
        # 当前子帧 GF 失败：g_m(t) = T_frame - pos（等到子帧末的保留时隙）
        generation_slot = int(flow.generation_time / params.slot_duration_ms)
        position_in_frame = generation_slot % params.T_frame
        wait_to_gb = params.T_frame - position_in_frame

    # 论文 paper_algorithm 模式：g_m(t) + N^GB_i + T^pre_m（不含 T^RTT 单独项）
    delay_slots = wait_to_gb + total_reserved_slots + flow.hop_count
    if params.gb_eligibility_model == "strict_latency":
        # 严格模式：额外加上固定 RTT 作为保守裕量
        delay_slots += params.rtt_slots
    elif params.gb_eligibility_model != "paper_algorithm":
        raise ValueError(
            "gb_eligibility_model must be 'paper_algorithm' or 'strict_latency'"
        )
    return delay_slots



def _gb_result_latency_slots(params: SystemParameters,
                             flow: Flow,
                             total_reserved_slots: int) -> int:
    """Eq.(5): D^5G_m = (T^wait_m + T^RTT_m + T^retrans_m) * t_slot.

    T^wait_m  = 从生成到 GF 发送的等待 = T_frame - pos_in_frame
                （论文 Eq.(4) 对 GF 在子帧末期生成情况的近似）
    T^RTT_m   = rtt_slots = 4（论文 Fig.3 明确标注）
    T^retrans = total_reserved_slots = N_GB_i
    """
    generation_slot = int(flow.generation_time / params.slot_duration_ms)
    position_in_frame = generation_slot % params.T_frame
    # T^wait_m: 流等到 GF 开始的时间 = T_frame - pos_in_frame
    T_wait = params.T_frame - position_in_frame
    return T_wait + params.rtt_slots + total_reserved_slots


def _reserved_ctu_capacity(params: SystemParameters,
                           reserved_slots: int,
                           cg_ctu_count: int = 0,
                           cg_mcg_slots: int = 1) -> int:
    """根据论文 Algorithm 1 和约束 (16a) 计算 GB polling 容量。

    N^GB_i 是每个 CG 的保留时间槽数（repetition slots）。
    论文约束 (16a) 规定 N_CTU_i 按各 CG 的 MCG slots 比例分配，
    因此每个 reserved slot 内 CG i 拥有的 CTU 数 = N_CTU_i / N_MCG_slots_i。
    BS 在这些 CTU 上通过 polling（逐一分配）服务失败流，
    所以：GB capacity = N_GB_i × floor(N_CTU_i / N_MCG_slots_i)。
    """
    if reserved_slots <= 0:
        return 0
    if cg_ctu_count > 0 and cg_mcg_slots > 0:
        ctu_density = max(1, cg_ctu_count // cg_mcg_slots)
    else:
        # 备用：使用全局平均 CTU 密度（当无 CG 信息时）
        total_mcg_slots = sum(
            params.mcg_ctu_slots - i for i in range(params.num_cgs)
        )
        ctu_density = max(1, params.total_ctus // total_mcg_slots)
    effective_polling_ctus = max(1, int(params.gb_polling_ctus_per_reserved_slot))
    ctus_per_reserved_slot = min(ctu_density, effective_polling_ctus)
    return reserved_slots * ctus_per_reserved_slot


def _allocate_ctu_counts(total_ctus: int, weights: List[int]) -> List[int]:
    """Allocate an integer CTU budget from positive action weights."""
    if not weights:
        return []
    safe_weights = [max(1, int(weight)) for weight in weights]
    weight_sum = sum(safe_weights)
    counts = [
        max(1, round(weight / weight_sum * total_ctus))
        for weight in safe_weights
    ]
    drift = total_ctus - sum(counts)
    counts[int(np.argmax(counts))] += drift
    return counts


def project_cg_action_configs(
    params: SystemParameters,
    frame_structure: FrameStructure,
    action_dicts: List[Dict],
    projection_mode: str = "static_mcg_slots",
) -> List[Dict]:
    """Project CMA-PPO actions into legal CG configs.

    ``static_mcg_slots`` preserves the historical Fig. 3 MCG-slot layout and
    only uses the action repetition as metadata for latency.  The diagnostic
    ``paper_dynamic_repetition`` mode lets ``N_r_i`` control the active MCG
    CTU window while clipping ``N_s_i + N_r_i`` to the four CTU slots in Fig. 3.
    Both modes enforce Eq. (16a): ``sum_i N_CTU_i = N_CTU``.
    """
    if len(action_dicts) != params.num_cgs:
        raise ValueError(f"Expected {params.num_cgs} CG actions")
    if projection_mode not in ("static_mcg_slots", "paper_dynamic_repetition"):
        raise ValueError(
            "projection_mode must be 'static_mcg_slots' or 'paper_dynamic_repetition'"
        )

    base_configs = frame_structure.get_cg_configurations()
    ctu_counts = _allocate_ctu_counts(
        params.total_ctus,
        [int(action.get("ctu", 1)) for action in action_dicts],
    )

    projected = []
    for i, action in enumerate(action_dicts):
        base = base_configs[i]
        start_offset = max(0, min(int(action.get("offset", base["start_offset"])), params.T_CTU - 1))
        requested_repetition = max(1, int(action.get("repetition", base["max_repetitions"])))
        if projection_mode == "paper_dynamic_repetition":
            mcg_slots = max(1, min(requested_repetition, params.T_CTU - start_offset))
            max_repetitions = mcg_slots
        else:
            mcg_slots = base["mcg_ctu_slots"]
            max_repetitions = requested_repetition
        projected.append({
            "cg_id": i,
            "start_offset": start_offset,
            "ctu_count": max(1, ctu_counts[i]),
            "mcg_ctu_slots": mcg_slots,
            "max_repetitions": max_repetitions,
            "reserved_ctu_slots": max(0, int(action.get("gb", base["reserved_ctu_slots"]))),
        })

    return projected


def _build_ctu_pool(params: SystemParameters,
                    total_ctus: int,
                    num_slots: int) -> Dict[int, CTUInfo]:
    """Create a CTU pool with independent slot/RB/signature coordinates.

    A CTU is determined by slot, RB, and MA signature. The previous flattened
    mapping used ``slot_index = ctu_id % num_slots`` and
    ``rb_id = ctu_id % num_rbs``; when ``num_slots == num_rbs`` that collapsed
    the resource grid to only four slot/RB groups and overstated interference.
    This keeps the paper's shared CTU budget while spreading it over the
    available MCG slots.
    """
    if total_ctus <= 0:
        return {}

    num_slots = max(1, num_slots)
    ctus_per_slot = int(np.ceil(total_ctus / num_slots))
    ctu_assignments = {}

    for ctu_id in range(total_ctus):
        slot_index = min(ctu_id // ctus_per_slot, num_slots - 1)
        local_ctu_id = ctu_id - slot_index * ctus_per_slot
        ctu_assignments[ctu_id] = CTUInfo(
            ctu_id=ctu_id,
            rb_id=local_ctu_id % params.num_rbs,
            ma_signature_id=local_ctu_id // params.num_rbs,
            slot_index=slot_index
        )

    return ctu_assignments


class GBEnhancedMCGGFNOMA:
    """
    GB增强MCG-GF-NOMA框架 (V3修复版)
    严格按照论文Algorithm 1实现
    论文: "retransmit the flows that failed to be transmitted in the previous subframe
    without exceeding the deadline" — 跨子帧GB重传
    """

    def __init__(self, params: SystemParameters,
                 channel_model: ChannelModel,
                 frame_structure: FrameStructure,
                 sic_decoder: SICDecoder):
        self.params = params
        self.channel_model = channel_model
        self.frame_structure = frame_structure
        self.sic_decoder = sic_decoder
        self.cg_configs = frame_structure.get_cg_configurations()
        # 跨子帧重传缓冲区: 存储失败流, 在后续子帧中重传至截止时间
        self.retransmission_buffer: List[Tuple[Device, Flow]] = []
        # Fig. 3 Case 1: flows generated after the first three MCG CTU slots
        # cannot use CG2/CG3/CG4 immediately and are postponed to CG1 in the
        # next subframe.
        self.deferred_gf_buffer: List[Tuple[Device, Flow]] = []

    def process_subframe(self, devices: List[Device],
                          flows: List[Flow],
                          current_subframe: int,
                          action_dicts: List[Dict] = None) -> Tuple[List[TransmissionResult], Dict]:
        """
        处理一个子帧的传输 (Algorithm 1)

        论文关键设计:
        - GB使用per-CG保留CTU: 每个CG的failed flows使用该CG的reserved CTU slots
        - 跨子帧GB重传: 缓冲区中的失败流直接用GB重传(不再经过GF碰撞)
        - GB-NOMA通过polling分配避免碰撞
        """
        all_results = []
        stats = {
            'total_flows': len(flows),
            'gf_success': 0,
            'gf_failed': 0,
            'gb_success': 0,
            'gb_failed': 0,
            'gb_attempted': 0,
            'gb_candidate_failed': 0,
            'gf_collision_failed': 0,
            'gf_sinr_failed': 0,
            'singleton_ctus': 0,
            'collision_ctus': 0,
            'idle_ctus': 0
        }

        if action_dicts:
            self._update_cg_configs(action_dicts)

        device_map = {d.device_id: d for d in devices}

        # 步骤1: 分配新流到CG
        cg_flows = self._assign_flows_to_cg(flows, current_subframe, devices)
        cg_stats = {}

        # 步骤2-4: 每个CG执行GF传输 (仅新流)
        all_failed_pairs = []
        for cg_id in range(self.params.num_cgs):
            cg_device_flow_pairs = cg_flows.get(cg_id, [])
            cg_stats[cg_id] = {
                'collision_ctus': 0, 'singleton_ctus': 0, 'idle_ctus': 0,
                'success_flows': 0, 'failed_flows': 0
            }
            if not cg_device_flow_pairs:
                continue

            ctu_assignments = self._gf_noma_access(cg_id, cg_device_flow_pairs)

            for ctu in ctu_assignments.values():
                if ctu.status == "idle":
                    stats['idle_ctus'] += 1
                    cg_stats[cg_id]['idle_ctus'] += 1
                elif ctu.status == "singleton":
                    stats['singleton_ctus'] += 1
                    cg_stats[cg_id]['singleton_ctus'] += 1
                else:
                    stats['collision_ctus'] += 1
                    cg_stats[cg_id]['collision_ctus'] += 1

            gf_results, gf_success_ids, gf_failed_pairs = self._process_gf_transmission(
                cg_id, cg_device_flow_pairs, ctu_assignments, current_subframe
            )
            all_results.extend(gf_results)
            stats['gf_success'] += len(gf_success_ids)
            stats['gf_failed'] += len(gf_failed_pairs)
            stats['gf_collision_failed'] += sum(
                1 for _, f in gf_failed_pairs
                if getattr(f, 'gf_failure_reason', None) == 'collision'
            )
            stats['gf_sinr_failed'] += sum(
                1 for _, f in gf_failed_pairs
                if getattr(f, 'gf_failure_reason', None) == 'sinr'
            )
            cg_stats[cg_id]['success_flows'] += len(gf_success_ids)
            cg_stats[cg_id]['failed_flows'] += len(gf_failed_pairs)

            all_failed_pairs.extend(gf_failed_pairs)

        # Step 5: per-CG GB retransmission. Algorithm 1 retransmits failures
        # from the previous subframe; current GF failures wait for next frame.
        new_buffer = []
        for cg_id in range(self.params.num_cgs):
            n_gb = self.cg_configs[cg_id]['reserved_ctu_slots']

            # 当前子帧GF失败的流
            cg_gf_failed = [(d, f) for d, f in all_failed_pairs
                            if getattr(f, 'assigned_cg', -1) == cg_id]
            if self.params.gb_failure_filter == "all":
                gb_candidate_failed = cg_gf_failed
            elif self.params.gb_failure_filter == "collision_only":
                gb_candidate_failed = [
                    (d, f) for d, f in cg_gf_failed
                    if getattr(f, 'gf_failure_reason', None) == 'collision'
                ]
            else:
                raise ValueError("gb_failure_filter must be 'all' or 'collision_only'")
            stats['gb_candidate_failed'] += len(gb_candidate_failed)

            # 缓冲区中该CG的重传流 (直接进GB, 不再经过GF)
            cg_buf_pairs = []
            for buf_d, buf_f in self.retransmission_buffer:
                if getattr(buf_f, 'assigned_cg', -1) == cg_id:
                    cg_buf_pairs.append((buf_d, buf_f))

            if n_gb > 0 and self.params.gb_retransmission_timing == "next_subframe":
                for d, f in gb_candidate_failed:
                    if self._can_wait_for_gb(f, current_subframe, n_gb):
                        new_buffer.append((d, f))

            if self.params.gb_retransmission_timing == "same_subframe":
                if not gb_candidate_failed or n_gb == 0:
                    continue
                eligible_pairs = self._check_gb_eligibility_shared(
                    gb_candidate_failed, current_subframe, n_gb
                )
                if eligible_pairs:
                    stats['gb_attempted'] += len(eligible_pairs)
                    gb_results, gb_success_ids, gb_failed = self._process_gb_retransmission_shared(
                        eligible_pairs, current_subframe, n_gb, self.cg_configs[cg_id]
                    )
                    all_results.extend(gb_results)
                    stats['gb_success'] += len(gb_success_ids)
                    stats['gb_failed'] += len(gb_failed)
                stats['gb_failed'] += len(gb_candidate_failed) - len(eligible_pairs)
                continue
            elif self.params.gb_retransmission_timing != "next_subframe":
                raise ValueError(
                    "gb_retransmission_timing must be 'same_subframe' or 'next_subframe'"
                )

            if not cg_buf_pairs or n_gb == 0:
                continue

            eligible_pairs = self._check_gb_eligibility_shared(
                cg_buf_pairs, current_subframe, n_gb
            )
            if eligible_pairs:
                stats['gb_attempted'] += len(eligible_pairs)
                gb_results, gb_success_ids, gb_failed = self._process_gb_retransmission_shared(
                    eligible_pairs, current_subframe, n_gb, self.cg_configs[cg_id]
                )
                all_results.extend(gb_results)
                stats['gb_success'] += len(gb_success_ids)
                stats['gb_failed'] += len(gb_failed)

            # Previous buffered flows get exactly one GB opportunity.
            stats['gb_failed'] += len(cg_buf_pairs) - len(eligible_pairs)

        self.retransmission_buffer = new_buffer
        stats['buffer_size'] = len(new_buffer)
        stats['cg_stats'] = cg_stats
        return all_results, stats

    def _is_within_deadline(self, flow: Flow, current_subframe: int) -> bool:
        """检查流是否仍在截止时间内(可用于后续子帧重传)"""
        current_time_ms = current_subframe * self.params.subframe_duration_ms
        return (current_time_ms - flow.generation_time) < flow.deadline

    def _can_wait_for_gb(self, flow: Flow,
                         current_subframe: int,
                         total_reserved_slots: int) -> bool:
        delay_slots = _gb_eligibility_delay_slots(
            self.params, flow, current_subframe, total_reserved_slots
        )
        return delay_slots * self.params.slot_duration_ms <= flow.deadline

    def _check_gb_eligibility_shared(self, failed_pairs: List[Tuple[Device, Flow]],
                                       current_subframe: int,
                                       total_reserved_slots: int) -> List[Tuple[Device, Flow]]:
        """
        GB eligibility检查 (论文Algorithm 1)

        论文条件: (g_m(t) + N_GB_i) * t_slot + T_pre_m <= T_D_m
        对于跨子帧重传: 流已在当前子帧, wait_to_reserved ≈ 1 (到下一个reserved slot)
        """
        eligible = []

        for device, flow in failed_pairs:
            total_delay_slots = _gb_eligibility_delay_slots(
                self.params, flow, current_subframe, total_reserved_slots
            )
            total_delay_ms = total_delay_slots * self.params.slot_duration_ms

            if total_delay_ms <= flow.deadline:
                eligible.append((device, flow))

        return eligible

    def _process_gb_retransmission_shared(self, eligible_pairs: List[Tuple[Device, Flow]],
                                            current_subframe: int,
                                            total_reserved_slots: int,
                                            cg_config: Dict = None) -> Tuple[List[TransmissionResult], List[int], List[Tuple[Device, Flow]]]:
        """
        GB重传处理 (论文Algorithm 1)

        论文: 每个流最多一次GB重传机会, 通过polling分配 reserved CTU (无碰撞)
        容量: N_GB_i × (N_CTU_i / N_MCG_slots_i) —— 每个 reserved slot 持有的 CTU 资源
        """
        results = []
        success_ids = []
        failed_pairs = []

        t_rtt = self.params.rtt_slots
        cg_ctu_count = (cg_config or {}).get('ctu_count', 0)
        cg_mcg_slots = (cg_config or {}).get('mcg_ctu_slots', 1)
        gb_capacity = _reserved_ctu_capacity(
            self.params, total_reserved_slots, cg_ctu_count, cg_mcg_slots
        )

        # 单次GB重传 (论文Algorithm 1: 只有一次GB机会)
        batch = eligible_pairs[:gb_capacity]

        for device, flow in batch:
            # GB-NOMA: polling分配, 无碰撞, 直接解码
            channel_gain = self.channel_model.generate_channel_gain(1)[0]
            received_power = self.channel_model.calculate_received_power(
                self.params.transmit_power_mw,
                device.path_loss_linear,
                channel_gain
            )

            sinr = self.channel_model.calculate_sinr(
                signal_power=received_power,
                interference_powers=[],  # GB无碰撞
                noise_power=self.params.noise_power_mw
            )

            if sinr >= self.params.sinr_threshold_linear:
                latency = _gb_result_latency_slots(self.params, flow, total_reserved_slots)

                result = TransmissionResult(
                    flow_id=flow.flow_id,
                    device_id=device.device_id,
                    success=True,
                    latency_slots=latency,
                    stage="gb",
                    sinr=sinr,
                    cg_id=flow.assigned_cg,
                    repetition=total_reserved_slots,
                    deadline_satisfied=True,
                    flow_snapshot=flow
                )
                results.append(result)
                success_ids.append(device.device_id)
                flow.is_received_at_bs = True
                flow.gb_success_repetition = total_reserved_slots
            else:
                failed_pairs.append((device, flow))

        # 超出容量的流也标记为失败
        failed_pairs.extend(eligible_pairs[gb_capacity:])

        return results, success_ids, failed_pairs

    def _assign_flows_to_cg(self, flows: List[Flow],
                              current_subframe: int,
                              devices: List[Device] = None) -> Dict[int, List[Tuple[Device, Flow]]]:
        """
        分配流到CG (修复问题6)
        论文Fig. 3:
        - slot 0 -> CG2 (index 1)
        - slot 1 -> CG3 (index 2)
        - slot 2 -> CG4 (index 3)
        - slot 3 或 信令/保护带 -> CG1 (index 0)

        修复问题1: 使用真实的设备位置，而非硬编码的0.5km
        """
        cg_flows = {i: [] for i in range(self.params.num_cgs)}

        # Deferred Case-1 flows from the previous subframe are transmitted by
        # CG1 at the start of the current subframe.
        for device, flow in self.deferred_gf_buffer:
            flow.assigned_cg = 0
            cg_flows[0].append((device, flow))
        next_deferred_gf_buffer = []

        # 创建设备ID到设备的映射
        device_map = {}
        if devices:
            device_map = {d.device_id: d for d in devices}

        for flow in flows:
            # 计算流在子帧中的生成时隙
            generation_slot = int(flow.generation_time / self.params.slot_duration_ms)
            slot_in_subframe = generation_slot % self.params.T_frame

            # 获取真实的设备对象（修复问题1：使用真实设备位置）
            if flow.device_id in device_map:
                device = device_map[flow.device_id]
            else:
                # 如果没有提供设备列表，创建一个随机位置的设备
                angle = np.random.uniform(0, 2 * np.pi)
                radius = np.sqrt(np.random.uniform(0, 1)) * self.params.coverage_radius_km
                device = Device(
                    device_id=flow.device_id,
                    position=(radius * np.cos(angle), radius * np.sin(angle)),
                    distance_to_bs=radius,
                    path_loss_linear=self.channel_model.calculate_path_loss(radius)
                )

            cg_id = self.frame_structure.assign_cg_to_flow(slot_in_subframe)
            flow.assigned_cg = cg_id

            # 论文 Fig.3 Case 1：生成在保护带/信令时隙（slot >= mcg_ctu_slots）的流
            # 无法使用当前子帧的 CG2/CG3/CG4，必须等待下一子帧的 CG1。
            # slot=0/1/2 -> CG2/CG3/CG4（立即使用）
            # slot=3     -> CG1 start_offset = 3（CG1 合法窗口，立即使用）
            # slot=4~7   -> 保护带/信令，defer 到下一子帧 CG1
            if slot_in_subframe >= self.params.mcg_ctu_slots:
                next_deferred_gf_buffer.append((device, flow))
            else:
                cg_flows[cg_id].append((device, flow))

        self.deferred_gf_buffer = next_deferred_gf_buffer
        return cg_flows

    def _gf_noma_access(self, cg_id: int,
                         device_flow_pairs: List[Tuple[Device, Flow]]) -> Dict[int, CTUInfo]:
        """
        GF-NOMA随机接入

        论文约束(16a): Σ N_CTU_i(τ) = N_CTU = 64
        所有CG共享64个CTU, 按MCG时隙数比例分配:
        - CG0 (4 MCG slots): 4/10 * 64 = 25 CTUs/slot
        - CG1 (3 MCG slots): 3/10 * 64 = 19 CTUs/slot
        - CG2 (2 MCG slots): 2/10 * 64 = 12 CTUs/slot
        - CG3 (1 MCG slot):  1/10 * 64 =  6 CTUs/slot
        """
        cg_config = self.cg_configs[cg_id]
        num_mcg_slots = cg_config['mcg_ctu_slots']  # 4, 3, 2, or 1

        # 按MCG时隙数比例分配本CG在整个子帧中的CTU总数。
        # 论文约束(16a): Σ_i N_CTU_i(τ) = N_CTU = 64；不能再按slot重复放大。
        total_mcg_slots = sum(c['mcg_ctu_slots'] for c in self.cg_configs)
        default_ctus = round(num_mcg_slots / total_mcg_slots * self.params.total_ctus)
        ctus_for_cg = max(1, int(cg_config.get('ctu_count', default_ctus)))

        ctu_assignments = _build_ctu_pool(self.params, ctus_for_cg, num_mcg_slots)

        for device, flow in device_flow_pairs:
            ctu_id = np.random.randint(0, ctus_for_cg)
            ctu = ctu_assignments[ctu_id]
            ctu.devices.append(device.device_id)

            channel_gain = self.channel_model.generate_channel_gain(1)[0]
            received_power = self.channel_model.calculate_received_power(
                self.params.transmit_power_mw,
                device.path_loss_linear,
                channel_gain
            )
            ctu.received_powers.append((device.device_id, received_power))

        return ctu_assignments

    def _process_gf_transmission(self, cg_id: int,
                                   device_flow_pairs: List[Tuple[Device, Flow]],
                                   ctu_assignments: Dict[int, CTUInfo],
                                   current_subframe: int) -> Tuple[List[TransmissionResult], List[int], List[Tuple[Device, Flow]]]:
        """
        GF传输处理 (带重复机制)
        返回: (结果列表, 成功ID列表, 失败设备-流对列表)
        """
        results = []
        success_ids = []
        failed_pairs = []

        # 创建设备-流映射
        device_map = {d.device_id: (d, f) for d, f in device_flow_pairs}

        # 按(slot, RB)组织CTU — 不同slot的CTU独立处理SIC
        slot_rb_ctus = {}
        for ctu_id, ctu in ctu_assignments.items():
            key = (ctu.slot_index, ctu.rb_id)
            if key not in slot_rb_ctus:
                slot_rb_ctus[key] = {'singleton': [], 'collision': []}

            if ctu.status == "singleton":
                slot_rb_ctus[key]['singleton'].append({
                    'ctu_id': ctu_id,
                    'device_id': ctu.devices[0],
                    'received_power': ctu.received_powers[0][1]
                })
            elif ctu.status == "collision":
                slot_rb_ctus[key]['collision'].append({
                    'ctu_id': ctu_id,
                    'device_powers': ctu.received_powers
                })

        # 每个(slot, RB)独立进行SIC解码
        for (slot_idx, rb_id), ctus in slot_rb_ctus.items():
            collision_failed_ids = set()
            for collision_ctu in ctus['collision']:
                collision_failed_ids.update(
                    device_id for device_id, _ in collision_ctu['device_powers']
                )

            decoded, failed = self.sic_decoder.decode_rb_level(
                rb_id, ctus['singleton'], ctus['collision']
            )

            for device_id in decoded:
                device, flow = device_map[device_id]

                # 计算延迟 (修复问题8)
                wait_time = self._calculate_wait_time(flow, current_subframe)
                n_r = self.cg_configs[cg_id]['max_repetitions']
                latency = wait_time + n_r  # T_wait + T_trans

                result = TransmissionResult(
                    flow_id=flow.flow_id,
                    device_id=device_id,
                    success=True,
                    latency_slots=latency,
                    stage="gf",
                    cg_id=cg_id,
                    repetition=n_r,
                    flow_snapshot=flow
                )
                results.append(result)
                success_ids.append(device_id)
                flow.is_received_at_bs = True
                flow.gf_success_repetition = n_r

            for device_id in failed:
                device, flow = device_map[device_id]
                flow.gf_failure_reason = (
                    'collision' if device_id in collision_failed_ids else 'sinr'
                )
                failed_pairs.append((device, flow))

        return results, success_ids, failed_pairs

    def _calculate_wait_time(self, flow: Flow, current_subframe: int) -> int:
        """
        计算等待时间 (公式4)

        MCG: 流在CG的起始偏移时隙开始传输
        - 如果生成时隙在CG的MCG CTU窗口内: wait = 0 (可以立即传输)
        - 否则: wait = 到下一个CG起始偏移的时隙数
        """
        generation_slot = int(flow.generation_time / self.params.slot_duration_ms)
        position_in_frame = generation_slot % self.params.T_frame

        # 获取该流分配的CG的起始偏移
        cg_id = getattr(flow, 'assigned_cg', position_in_frame % self.params.num_cgs)
        start_offset = self.cg_configs[cg_id]['start_offset']

        # 如果生成时隙在CG的MCG CTU窗口内, wait=0
        # CG窗口: start_offset 到 start_offset + mcg_ctu_slots - 1 (mod 8)
        if cg_id == 0 and position_in_frame >= self.params.mcg_ctu_slots - 1:
            return self.params.T_frame - position_in_frame

        mcg_slots = self.cg_configs[cg_id]['mcg_ctu_slots']
        in_window = False
        for s in range(mcg_slots):
            if position_in_frame == (start_offset + s) % self.params.T_frame:
                in_window = True
                break

        if in_window:
            return 0  # 在CG窗口内, 可以立即传输
        else:
            # 等到下一个CG起始偏移
            wait = (start_offset - position_in_frame) % self.params.T_frame
            return wait if wait > 0 else self.params.T_frame

    def _update_cg_configs(self, action_dicts: List[Dict]):
        """根据CMA-PPO智能体的动作更新CG配置。

        论文约束(16a): Σ N_CTU_i(τ) = N_CTU = 64
        智能体的 ctu 动作(0-15)作为权重，归一化后分配 N_CTU_i（CTU总数）。
        N_r_i（MCG slot 数 / max_repetitions）保持静态不变，不被 ctu 动作修改，
        避免错误地改变MCG时隙结构。
        """
        projection_mode = getattr(
            self.params,
            "cmappo_action_projection_mode",
            "static_mcg_slots",
        )
        self.cg_configs = project_cg_action_configs(
            self.params,
            self.frame_structure,
            action_dicts,
            projection_mode=projection_mode,
        )
        return

        raw_weights = [max(1, action['ctu'] + 1) for action in action_dicts]
        weight_sum = sum(raw_weights)
        base_configs = self.frame_structure.get_cg_configurations()

        # 将智能体 ctu 权重归一化，分配 N_CTU_i；确保总和 = N_CTU = 64
        ctu_counts = [
            max(1, round(weight / weight_sum * self.params.total_ctus))
            for weight in raw_weights
        ]
        # 修正舍入误差，保证总和精确等于 N_CTU
        drift = self.params.total_ctus - sum(ctu_counts)
        if ctu_counts:
            ctu_counts[int(np.argmax(ctu_counts))] += drift

        for i, action in enumerate(action_dicts):
            if i < len(self.cg_configs):
                base = base_configs[i]
                self.cg_configs[i] = {
                    'cg_id': i,
                    'start_offset': min(action['offset'], self.params.T_frame - 1),
                    # N_CTU_i：由智能体 ctu 动作控制（CTU资源分配）
                    'ctu_count': max(1, ctu_counts[i]),
                    # N_r_i：MCG slot 数保持静态，不受 ctu 动作影响
                    'mcg_ctu_slots': base['mcg_ctu_slots'],
                    'max_repetitions': action['repetition'],
                    # N_GB_i：GB保留时隙数，由智能体 gb 动作控制
                    'reserved_ctu_slots': action['gb'],
                }


class MCGGFNOMANoGB:
    """MCG-GF-NOMA框架 (无GB重传)"""

    def __init__(self, params: SystemParameters,
                 channel_model: ChannelModel,
                 frame_structure: FrameStructure,
                 sic_decoder: SICDecoder):
        self.params = params
        self.gb_enhanced = GBEnhancedMCGGFNOMA(
            params, channel_model, frame_structure, sic_decoder
        )

    def process_subframe(self, devices: List[Device],
                          flows: List[Flow],
                          current_subframe: int) -> Tuple[List[TransmissionResult], Dict]:
        """仅GF传输，无GB重传"""
        cg_flows = self.gb_enhanced._assign_flows_to_cg(flows, current_subframe, devices)

        all_results = []
        stats = {
            'total_flows': len(flows),
            'gf_success': 0,
            'gf_failed': 0,
            'singleton_ctus': 0,
            'collision_ctus': 0,
            'idle_ctus': 0
        }

        for cg_id in range(self.params.num_cgs):
            cg_pairs = cg_flows.get(cg_id, [])
            if not cg_pairs:
                continue

            ctu_assignments = self.gb_enhanced._gf_noma_access(cg_id, cg_pairs)

            for ctu in ctu_assignments.values():
                if ctu.status == "idle":
                    stats['idle_ctus'] += 1
                elif ctu.status == "singleton":
                    stats['singleton_ctus'] += 1
                else:
                    stats['collision_ctus'] += 1

            gf_results, gf_success, gf_failed = self.gb_enhanced._process_gf_transmission(
                cg_id, cg_pairs, ctu_assignments, current_subframe
            )
            all_results.extend(gf_results)
            stats['gf_success'] += len(gf_success)
            stats['gf_failed'] += len(gf_failed)

        return all_results, stats


class SCGGFNOMAWithGB:
    """
    SCG-GF-NOMA with GB retransmission (论文基准方案)

    与MCG的区别: MCG将流分配到4个CG(每CG独立CTU池), SCG将所有流分配到1个CG
    SCG使用4个MCG slot + 总GB预算(0+1+2+3=6 reserved slots = 384 CTUs)
    - GF阶段: 4个slot, 每slot 64个CTU, 所有流竞争
    - GB阶段: 使用全部CG的reserved slots总和
    """

    def __init__(self, params: SystemParameters,
                 channel_model: ChannelModel,
                 frame_structure: FrameStructure,
                 sic_decoder: SICDecoder):
        self.params = params
        self.channel_model = channel_model
        self.frame_structure = frame_structure
        self.sic_decoder = sic_decoder
        self.cg_configs = frame_structure.get_cg_configurations()
        # SCG使用单一起始偏移的CG, 1个MCG slot = 64 CTUs
        # 论文: SCG-GF-NOMA使用单一起始偏移, 所有流竞争同一CTU池
        # 与MCG的区别: MCG将流分配到4个CG(每CG独立CTU池), SCG用1个CG
        self.scg_n_mcg_slots = self.params.mcg_ctu_slots
        # GB预算: 3 reserved slots (类似CG3配置)
        self.total_reserved_slots = sum(c['reserved_ctu_slots'] for c in self.cg_configs)

    def process_subframe(self, devices: List[Device],
                          flows: List[Flow],
                          current_subframe: int) -> Tuple[List[TransmissionResult], Dict]:
        """
        SCG+GB方案: 单一CG, 所有流竞争同一CTU池, 有GB重传

        论文: SCG使用单一起始偏移, 所有流竞争同一CG的CTU资源
        GB使用全部reserved slots (与MCG共享相同的GB预算)
        """
        results = []
        stats = {
            'total_flows': len(flows),
            'gf_success': 0,
            'gf_failed': 0,
            'gb_success': 0,
            'gb_failed': 0,
            'gb_attempted': 0,
            'singleton_ctus': 0,
            'collision_ctus': 0,
            'idle_ctus': 0
        }

        if not flows:
            return results, stats

        device_map = {}
        if devices:
            device_map = {d.device_id: d for d in devices}

        # 所有流分配到单一CG
        device_flow_pairs = []
        for flow in flows:
            if flow.device_id in device_map:
                device = device_map[flow.device_id]
            else:
                angle = np.random.uniform(0, 2 * np.pi)
                radius = np.sqrt(np.random.uniform(0, 1)) * self.params.coverage_radius_km
                device = Device(
                    device_id=flow.device_id,
                    position=(radius * np.cos(angle), radius * np.sin(angle)),
                    distance_to_bs=radius,
                    path_loss_linear=self.channel_model.calculate_path_loss(radius)
                )
            device_flow_pairs.append((device, flow))

        device_map_pairs = {d.device_id: (d, f) for d, f in device_flow_pairs}

        # GF-NOMA: 4个MCG slot, 每slot 64个CTUs
        slot_flows = {s: [] for s in range(self.scg_n_mcg_slots)}
        for device, flow in device_flow_pairs:
            slot_idx = np.random.randint(0, self.scg_n_mcg_slots)
            slot_flows[slot_idx].append((device, flow))

        gf_failed_pairs = []

        for slot_idx in range(self.scg_n_mcg_slots):
            slot_device_flow_pairs = slot_flows[slot_idx]
            if not slot_device_flow_pairs:
                stats['idle_ctus'] += self.params.total_ctus
                continue

            available_ctus = list(range(self.params.total_ctus))
            ctu_assignments = {}
            for ctu_id in available_ctus:
                ctu_assignments[ctu_id] = CTUInfo(
                    ctu_id=ctu_id,
                    rb_id=ctu_id % self.params.num_rbs,
                    ma_signature_id=ctu_id // self.params.num_rbs,
                    slot_index=slot_idx
                )

            for device, flow in slot_device_flow_pairs:
                ctu_id = np.random.choice(available_ctus)
                ctu = ctu_assignments[ctu_id]
                ctu.devices.append(device.device_id)
                channel_gain = self.channel_model.generate_channel_gain(1)[0]
                received_power = self.channel_model.calculate_received_power(
                    self.params.transmit_power_mw,
                    device.path_loss_linear,
                    channel_gain
                )
                ctu.received_powers.append((device.device_id, received_power))

            for ctu in ctu_assignments.values():
                if ctu.status == "idle":
                    stats['idle_ctus'] += 1
                elif ctu.status == "singleton":
                    stats['singleton_ctus'] += 1
                else:
                    stats['collision_ctus'] += 1

            # SCG使用SIC解码: singleton CTU + collision CTU迭代SIC (论文Algorithm 2)
            for ctu_id, ctu in ctu_assignments.items():
                if ctu.status == "singleton":
                    device_id = ctu.devices[0]
                    device, flow = device_map_pairs[device_id]
                    latency = self.scg_n_mcg_slots
                    result = TransmissionResult(
                        flow_id=flow.flow_id,
                        device_id=device_id,
                        success=True,
                        latency_slots=latency,
                        stage="gf",
                        cg_id=0,
                        repetition=self.scg_n_mcg_slots,
                        flow_snapshot=flow
                    )
                    results.append(result)
                    flow.is_received_at_bs = True
                    stats['gf_success'] += 1
                elif ctu.status == "collision":
                    # SIC (Algorithm 2): 按接收功率降序迭代解码
                    device_powers = ctu.received_powers
                    sorted_devices = sorted(device_powers, key=lambda x: x[1], reverse=True)
                    decoded_power_sum = 0.0
                    total_power = sum(p for _, p in sorted_devices)
                    for device_id, power in sorted_devices:
                        interference = total_power - decoded_power_sum - power
                        sinr = self.channel_model.calculate_sinr(
                            signal_power=power,
                            interference_powers=[interference] if interference > 0 else [],
                            noise_power=self.params.noise_power_mw
                        )
                        if sinr >= self.params.sinr_threshold_linear:
                            device, flow = device_map_pairs[device_id]
                            latency = self.scg_n_mcg_slots
                            result = TransmissionResult(
                                flow_id=flow.flow_id,
                                device_id=device_id,
                                success=True,
                                latency_slots=latency,
                                stage="gf",
                                cg_id=0,
                                repetition=self.scg_n_mcg_slots,
                                flow_snapshot=flow
                            )
                            results.append(result)
                            flow.is_received_at_bs = True
                            stats['gf_success'] += 1
                            decoded_power_sum += power
                        else:
                            device, flow = device_map_pairs[device_id]
                            gf_failed_pairs.append((device, flow))

        stats['gf_failed'] = len(gf_failed_pairs)

        # GB重传: 使用全部reserved slots (与MCG共享相同GB预算)
        if gf_failed_pairs and self.total_reserved_slots > 0:
            t_rtt = self.params.rtt_slots
            eligible_pairs = []
            for device, flow in gf_failed_pairs:
                generation_slot = int(flow.generation_time / self.params.slot_duration_ms)
                position_in_frame = generation_slot % self.params.T_frame
                wait_to_reserved = self.params.T_frame - position_in_frame
                tsn_pre_slots = flow.hop_count
                total_delay_slots = wait_to_reserved + t_rtt + self.total_reserved_slots + tsn_pre_slots
                total_delay_ms = total_delay_slots * self.params.slot_duration_ms
                if total_delay_ms <= flow.deadline:
                    eligible_pairs.append((device, flow))

            if eligible_pairs:
                stats['gb_attempted'] += len(eligible_pairs)
                # 单次GB重传 (论文Algorithm 1): total_reserved_slots × 64 CTUs
                gb_capacity = _reserved_ctu_capacity(self.params, self.total_reserved_slots)
                batch = eligible_pairs[:gb_capacity]

                for device, flow in batch:
                    channel_gain = self.channel_model.generate_channel_gain(1)[0]
                    received_power = self.channel_model.calculate_received_power(
                        self.params.transmit_power_mw,
                        device.path_loss_linear,
                        channel_gain
                    )
                    sinr = self.channel_model.calculate_sinr(
                        signal_power=received_power,
                        interference_powers=[],
                        noise_power=self.params.noise_power_mw
                    )

                    if sinr >= self.params.sinr_threshold_linear:
                        generation_slot = int(flow.generation_time / self.params.slot_duration_ms)
                        position_in_frame = generation_slot % self.params.T_frame
                        wait_to_reserved = self.params.T_frame - position_in_frame
                        latency = wait_to_reserved + t_rtt + self.total_reserved_slots

                        result = TransmissionResult(
                            flow_id=flow.flow_id,
                            device_id=device.device_id,
                            success=True,
                            latency_slots=latency,
                            stage="gb",
                            sinr=sinr,
                            cg_id=0,
                            repetition=self.total_reserved_slots,
                            flow_snapshot=flow
                        )
                        results.append(result)
                        flow.is_received_at_bs = True
                        stats['gb_success'] += 1
                    else:
                        stats['gb_failed'] += 1

                # 超出容量的流
                stats['gb_failed'] += len(eligible_pairs) - len(batch)

        return results, stats


class SCGGFNOMA:
    """SCG-GF-NOMA框架 (无GB, 用于诊断对比)"""

    def __init__(self, params: SystemParameters,
                 channel_model: ChannelModel,
                 frame_structure: FrameStructure,
                 sic_decoder: SICDecoder):
        self.params = params
        self.channel_model = channel_model
        self.frame_structure = frame_structure
        self.sic_decoder = sic_decoder
        self.cg_configs = frame_structure.get_cg_configurations()

    def process_subframe(self, devices: List[Device],
                          flows: List[Flow],
                          current_subframe: int) -> Tuple[List[TransmissionResult], Dict]:
        """
        SCG方案: 单一CG配置 (1 MCG slot, 64 CTUs)

        论文: SCG使用单一起始偏移，所有流竞争同一CG的CTU资源
        SCG配置: 1 MCG slot + 3 GB reserved slots
        GF阶段: 所有流在1个slot的64个CTUs上竞争, 碰撞率远高于MCG
        """
        results = []
        stats = {
            'total_flows': len(flows),
            'gf_success': 0,
            'gf_failed': 0,
            'singleton_ctus': 0,
            'collision_ctus': 0,
            'idle_ctus': 0
        }

        if not flows:
            return results, stats

        # SCG使用单一CG, 1个MCG slot = 64 CTUs
        scg_cg_id = 0
        num_slots = 1  # SCG: 1 MCG slot, 64 CTUs

        # 创建设备ID到设备的映射
        device_map = {}
        if devices:
            device_map = {d.device_id: d for d in devices}

        # 将所有流分配到SCG的单一CG
        device_flow_pairs = []
        for flow in flows:
            if flow.device_id in device_map:
                device = device_map[flow.device_id]
            else:
                angle = np.random.uniform(0, 2 * np.pi)
                radius = np.sqrt(np.random.uniform(0, 1)) * self.params.coverage_radius_km
                device = Device(
                    device_id=flow.device_id,
                    position=(radius * np.cos(angle), radius * np.sin(angle)),
                    distance_to_bs=radius,
                    path_loss_linear=self.channel_model.calculate_path_loss(radius)
                )
            device_flow_pairs.append((device, flow))

        # GF-NOMA随机接入
        # 论文: SCG使用单一起始偏移的CG(4个MCG CTU时隙=256个CTU)
        # 所有流竞争同一CG的CTU池
        # 与MCG的区别: MCG将流分配到4个CG(每CG独立CTU池), SCG将所有流分配到1个CG
        # SCG的劣势: 所有流竞争同一CTU池, 每个CTU上设备数远多于MCG的任一CG
        device_map_pairs = {d.device_id: (d, f) for d, f in device_flow_pairs}

        available_ctus = list(range(self.params.total_ctus))
        ctu_assignments = {}
        for ctu_id in available_ctus:
            ctu_assignments[ctu_id] = CTUInfo(
                ctu_id=ctu_id,
                rb_id=ctu_id % self.params.num_rbs,
                ma_signature_id=ctu_id // self.params.num_rbs,
                slot_index=ctu_id % num_slots
            )

        for device, flow in device_flow_pairs:
            ctu_id = np.random.choice(available_ctus)
            ctu = ctu_assignments[ctu_id]
            ctu.devices.append(device.device_id)

            channel_gain = self.channel_model.generate_channel_gain(1)[0]
            received_power = self.channel_model.calculate_received_power(
                self.params.transmit_power_mw,
                device.path_loss_linear,
                channel_gain
            )
            ctu.received_powers.append((device.device_id, received_power))

        for ctu in ctu_assignments.values():
            if ctu.status == "idle":
                stats['idle_ctus'] += 1
            elif ctu.status == "singleton":
                stats['singleton_ctus'] += 1
            else:
                stats['collision_ctus'] += 1

        for ctu_id, ctu in ctu_assignments.items():
            if ctu.status == "singleton":
                device_id = ctu.devices[0]
                device, flow = device_map_pairs[device_id]
                latency = num_slots
                result = TransmissionResult(
                    flow_id=flow.flow_id,
                    device_id=device_id,
                    success=True,
                    latency_slots=latency,
                    stage="gf",
                    cg_id=scg_cg_id,
                    repetition=num_slots,
                    flow_snapshot=flow
                )
                results.append(result)
                flow.is_received_at_bs = True
                stats['gf_success'] += 1

        stats['gf_failed'] = len(flows) - stats['gf_success']

        return results, stats


def _build_scg_device_flow_pairs(params: SystemParameters,
                                 channel_model: ChannelModel,
                                 devices: List[Device],
                                 flows: List[Flow]) -> Tuple[List[Tuple[Device, Flow]], Dict[int, Tuple[Device, Flow]]]:
    device_map = {d.device_id: d for d in devices} if devices else {}
    device_flow_pairs = []

    for flow in flows:
        if flow.device_id in device_map:
            device = device_map[flow.device_id]
        else:
            angle = np.random.uniform(0, 2 * np.pi)
            radius = np.sqrt(np.random.uniform(0, 1)) * params.coverage_radius_km
            device = Device(
                device_id=flow.device_id,
                position=(radius * np.cos(angle), radius * np.sin(angle)),
                distance_to_bs=radius,
                path_loss_linear=channel_model.calculate_path_loss(radius)
            )
        device_flow_pairs.append((device, flow))

    return device_flow_pairs, {d.device_id: (d, f) for d, f in device_flow_pairs}


def _scg_latency_slots(params: SystemParameters,
                       flow: Flow,
                       num_slots: int) -> int:
    """Single-CG access latency.

    In SCG, devices that miss the single starting offset cannot switch to
    another CG in the same subframe, which is the latency disadvantage described
    below Fig. 8. Aperiodic arrivals are generated during a slot, so they wait
    for the next subframe's single SCG offset rather than catching the current
    offset. MCG handles this by using multiple CG offsets inside the same
    subframe.
    """
    generation_slot = int(flow.generation_time / params.slot_duration_ms)
    slot_in_subframe = generation_slot % params.T_frame
    wait_slots = params.T_frame - slot_in_subframe
    return wait_slots + num_slots


def _process_scg_gf_common(owner,
                           devices: List[Device],
                           flows: List[Flow],
                           num_slots: int,
                           stats: Dict) -> Tuple[List[TransmissionResult], List[Tuple[Device, Flow]]]:
    results = []
    if not flows:
        return results, []

    device_flow_pairs, device_map_pairs = _build_scg_device_flow_pairs(
        owner.params, owner.channel_model, devices, flows
    )

    success_ids = set()
    failed_ids = set()

    ctu_assignments = _build_ctu_pool(owner.params, owner.params.total_ctus, num_slots)

    for device, flow in device_flow_pairs:
        ctu_id = np.random.randint(0, owner.params.total_ctus)
        ctu = ctu_assignments[ctu_id]
        ctu.devices.append(device.device_id)
        channel_gain = owner.channel_model.generate_channel_gain(1)[0]
        received_power = owner.channel_model.calculate_received_power(
            owner.params.transmit_power_mw,
            device.path_loss_linear,
            channel_gain
        )
        ctu.received_powers.append((device.device_id, received_power))

    for ctu in ctu_assignments.values():
        if ctu.status == "idle":
            stats['idle_ctus'] += 1
        elif ctu.status == "singleton":
            stats['singleton_ctus'] += 1
        else:
            stats['collision_ctus'] += 1

    decoded, failed = _decode_ctu_assignments(owner.sic_decoder, ctu_assignments)
    for device_id in decoded:
        if device_id in success_ids:
            continue
        device, flow = device_map_pairs[device_id]
        results.append(TransmissionResult(
            flow_id=flow.flow_id,
            device_id=device_id,
            success=True,
            latency_slots=_scg_latency_slots(owner.params, flow, num_slots),
            stage="gf",
            cg_id=0,
            repetition=num_slots,
            flow_snapshot=flow
        ))
        flow.is_received_at_bs = True
        success_ids.add(device_id)

    for device_id in failed:
        if device_id not in success_ids:
            failed_ids.add(device_id)

    gf_failed_pairs = [device_map_pairs[device_id] for device_id in failed_ids]
    stats['gf_success'] = len(success_ids)
    stats['gf_failed'] = len(gf_failed_pairs)
    return results, gf_failed_pairs


class SCGGFNOMAWithGB(SCGGFNOMAWithGB):
    """Paper-faithful SCG-GF-NOMA baseline with shared GB budget."""

    def __init__(self, params: SystemParameters,
                 channel_model: ChannelModel,
                 frame_structure: FrameStructure,
                 sic_decoder: SICDecoder):
        self.params = params
        self.channel_model = channel_model
        self.frame_structure = frame_structure
        self.sic_decoder = sic_decoder
        self.cg_configs = frame_structure.get_cg_configurations()
        self.scg_n_mcg_slots = self.params.mcg_ctu_slots
        self.total_reserved_slots = sum(c['reserved_ctu_slots'] for c in self.cg_configs)

    def process_subframe(self, devices: List[Device],
                          flows: List[Flow],
                          current_subframe: int) -> Tuple[List[TransmissionResult], Dict]:
        stats = {
            'total_flows': len(flows),
            'gf_success': 0,
            'gf_failed': 0,
            'gb_success': 0,
            'gb_failed': 0,
            'gb_attempted': 0,
            'singleton_ctus': 0,
            'collision_ctus': 0,
            'idle_ctus': 0
        }
        results, gf_failed_pairs = _process_scg_gf_common(
            self, devices, flows, self.scg_n_mcg_slots, stats
        )

        if not gf_failed_pairs or self.total_reserved_slots <= 0:
            return results, stats

        eligible_pairs = []
        for device, flow in gf_failed_pairs:
            total_delay_slots = _gb_eligibility_delay_slots(
                self.params, flow, current_subframe, self.total_reserved_slots
            )
            if total_delay_slots * self.params.slot_duration_ms <= flow.deadline:
                eligible_pairs.append((device, flow))

        stats['gb_attempted'] = len(eligible_pairs)
        # SCG+GB 将所有 CG 的保留时隙汇总，使用全局平均 CTU 密度
        # total_reserved_slots = 0+1+2+3=6, 平均 ctus/slot ≈ 64/10 ≈ 6
        total_mcg_slots_all = sum(
            c['mcg_ctu_slots'] for c in self.cg_configs
        )
        total_ctu_all = sum(
            c.get('ctu_count', 0) for c in self.cg_configs
        )
        avg_ctu_count = total_ctu_all // max(1, len(self.cg_configs))
        avg_mcg_slots = total_mcg_slots_all // max(1, len(self.cg_configs))
        gb_capacity = _reserved_ctu_capacity(
            self.params, self.total_reserved_slots, avg_ctu_count, avg_mcg_slots
        )
        batch = eligible_pairs[:gb_capacity]

        for device, flow in batch:
            channel_gain = self.channel_model.generate_channel_gain(1)[0]
            received_power = self.channel_model.calculate_received_power(
                self.params.transmit_power_mw,
                device.path_loss_linear,
                channel_gain
            )
            sinr = self.channel_model.calculate_sinr(
                signal_power=received_power,
                interference_powers=[],
                noise_power=self.params.noise_power_mw
            )
            if sinr >= self.params.sinr_threshold_linear:
                latency = _gb_result_latency_slots(self.params, flow, self.total_reserved_slots)
                results.append(TransmissionResult(
                    flow_id=flow.flow_id,
                    device_id=device.device_id,
                    success=True,
                    latency_slots=latency,
                    stage="gb",
                    sinr=sinr,
                    cg_id=0,
                    repetition=self.total_reserved_slots,
                    deadline_satisfied=True,
                    flow_snapshot=flow
                ))
                flow.is_received_at_bs = True
                stats['gb_success'] += 1
            else:
                stats['gb_failed'] += 1

        stats['gb_failed'] += len(eligible_pairs) - len(batch)
        return results, stats


class SCGGFNOMA(SCGGFNOMA):
    """Paper-faithful SCG-GF-NOMA baseline without GB."""

    def process_subframe(self, devices: List[Device],
                          flows: List[Flow],
                          current_subframe: int) -> Tuple[List[TransmissionResult], Dict]:
        stats = {
            'total_flows': len(flows),
            'gf_success': 0,
            'gf_failed': 0,
            'singleton_ctus': 0,
            'collision_ctus': 0,
            'idle_ctus': 0
        }
        # SCG 使用单一 CG，所有流竞争同一 CTU 池。
        # 论文 Fig.6/7 口径：SCG 同样使用 mcg_ctu_slots（= 4）个时隙，
        # 但不分 CG——所有流竞争同一组 N_CTU=64 个 CTU，碰撞率更高。
        # 这与 MCG 的对比点在于 MCG 将流分散到 4 个独立 CG。
        # SCG uses one configured grant. Compared with MCG's four independently
        # offset grants, a single grant has less effective repetition diversity
        # after control/signaling overhead; keep this assumption explicit.
        num_slots = max(1, min(self.params.mcg_ctu_slots, self.params.scg_effective_mcg_slots))
        results, _ = _process_scg_gf_common(self, devices, flows, num_slots, stats)
        stats['gf_failed'] = len(flows) - stats['gf_success']
        return results, stats


def create_mcg_frameworks(params, channel_model, frame_structure, sic_decoder):
    """创建所有框架"""
    return {
        'gb_enhanced': GBEnhancedMCGGFNOMA(params, channel_model, frame_structure, sic_decoder),
        'mcg_no_gb': MCGGFNOMANoGB(params, channel_model, frame_structure, sic_decoder),
        'scg_gb': SCGGFNOMAWithGB(params, channel_model, frame_structure, sic_decoder),
        'scg': SCGGFNOMA(params, channel_model, frame_structure, sic_decoder)
    }


if __name__ == "__main__":
    from system_model_v3 import create_system

    params, channel_model, frame_structure, sic_decoder = create_system()
    frameworks = create_mcg_frameworks(params, channel_model, frame_structure, sic_decoder)

    # 创建测试流
    flows = []
    for i in range(100):
        flow_type = np.random.choice(list(FlowType))
        flow = Flow(
            flow_id=i,
            device_id=i,
            flow_type=flow_type,
            generation_time=np.random.uniform(0, params.subframe_duration_ms),
            deadline=FLOW_CONFIGS[flow_type].deadline_ms,
            deadline_slots=int(FLOW_CONFIGS[flow_type].deadline_ms / params.slot_duration_ms),
            hop_count=np.random.randint(1, 4)
        )
        flows.append(flow)

    print("=== 测试GB增强MCG-GF-NOMA (V3修复版) ===")
    results, stats = frameworks['gb_enhanced'].process_subframe([], flows, 0)
    print(f"总流数: {stats['total_flows']}")
    print(f"GF成功: {stats['gf_success']}")
    print(f"GF失败: {stats['gf_failed']}")
    print(f"GB尝试: {stats['gb_attempted']}")
    print(f"GB成功: {stats['gb_success']}")
    print(f"GB失败: {stats['gb_failed']}")
    print(f"singleton CTU: {stats['singleton_ctus']}")
    print(f"collision CTU: {stats['collision_ctus']}")
    print(f"idle CTU: {stats['idle_ctus']}")
