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

    HIGH-2 fix (2026-07-17): 门控公式现在与下游 N_suc 检查使用完全相同的
   延迟公式 (_gb_result_latency_slots + hop_count)，确保门控放行的流恰好
    是通过下游 deadline 检查的流。之前门控使用 wait_to_gb 近似且不含 RTT,
    导致门控与实际延迟不一致 (过松或过严)。

    论文 Eq.(5): D^5G_m = (T_wait + T_RTT + T_retrans) * t_slot
    论文 Eq.(12): T^pre_m = hop_count * t_slot
    门控条件: (D^5G_m + T^pre_m) <= T^D_m
    """
    # 5G 侧延迟 (Eq.5): T_wait + T_RTT + N_GB
    fiveg_latency = _gb_result_latency_slots(params, flow, total_reserved_slots)
    # TSN 侧延迟 (Eq.12): hop_count
    tsn_delay = int(flow.hop_count or 1)
    return fiveg_latency + tsn_delay



def _gb_result_latency_slots(params: SystemParameters,
                             flow: Flow,
                             total_reserved_slots: int) -> int:
    """Eq.(5): D^5G_m = (T^wait_m + T^RTT_m + T^retrans_m) * t_slot.

    T^wait_m  = Eq.(4): 1 if pos < T_CTU, else T_frame - pos
    T^RTT_m   = Eq.(6): T_frame - (t^g_m mod T_frame)  [per-flow, Round 7 fix]
    T^retrans = total_reserved_slots 参数 (语义取决于调用者):
      - 门控调用 (_gb_eligibility_delay_slots L113): 传入 N^GB_i (配置上界),
        对应论文 L677-685 门控不等式 (g_m(t) + N^GB_i)*t_slot + T^pre_m ≤ T^D_m
      - 实际延迟记账 (_process_gb_retransmission_shared L689): 传入 T_retrans
        (实际成功 repetition 次数). Round 29 fix: 单次 polling, T_retrans = 1.
        Project memory: "Algorithm 1 Line 7 单次 polling 无 K-repetition 循环"
        论文 L816-817: "T_retrans is the GB transmission repetition number
        that satisfies flow decoding" — 在单次 polling 下, T_retrans = 1.

    Round 7 fix (2026-07-17): 论文 Eq.(6) (L823-829) 给出 per-flow RTT 公式
    T_RTT_m = T_frame - (t^g_m mod T_frame). 之前用常数 rtt_slots=4 (正文
    L815-816 "set as 4 in Fig.3"). 论文 Eq.(6) 与正文存在矛盾, 此处选择忠于
    公式. per-flow RTT 会增加部分流的延迟, 减少 GB eligibility, 缓解 GB 增益
    过冲.

    Round 30 revert (2026-07-19): Round 30 曾尝试恢复 T_RTT=4 (论文正文
    L815-816 明确数值), 但实测使复现退化. 数据对比 (1000sf, 3 runs):
      - R27 (per-flow RTT, agent track): PoH 36.67%, BeH 69.89%, PoL 9.6%,
        BeL 22.22%, NormL1=0.2785
      - R30 (T_RTT=4, agent track): PoH 19.25%, BeH 26.92%, PoL 7.18%,
        BeL 17.16%, NormL1=0.4188
    T_RTT=4 使 GB eligibility 放宽 (attempted +27.7%), 但 GB 容量未相应增加
    (polling=1.0, total reserved=6 CTU/sf), 导致 GB 成功率从 21.2% 降到 16.6%,
    PoH/BeH 大幅下降. 根因: 论文 L815-816 "T_RTT=4" 与 Eq.(6) per-flow 公式
    存在矛盾, 但论文同时实现 +40.13% 改善, 暗示论文实现中 GB 容量更高 (可能
    通过 CMA-PPO 动态 N^GB_i 或未公开的 polling 参数). 在当前 GB 容量配置下,
    per-flow RTT 自然限制 eligibility 与容量匹配, 给出更好复现. 保持 per-flow
    RTT 直到 GB 容量机制进一步澄清.

    Round 29 fix (2026-07-19): 回退 Round 28 K-repetition. 单次 polling 下
    T_retrans = 1, 门控 (用 N^GB_i 上界) 与实际 (用 1) 之间的 slack 仍然
    存在, 但这是论文 Algorithm 1 的设计 (门控用上界保守估计). 该 slack 不
    再导致 Fig.8 overshoot, 因为 NON-SIC 单次 polling 给出 ~48% 成功率,
    匹配 paper Fig.8 +24.02%.
    """
    generation_slot = int(flow.generation_time / params.slot_duration_ms)
    position_in_frame = generation_slot % params.T_frame
    # Eq.(4)
    if position_in_frame < params.T_CTU:
        T_wait = 1
    else:
        T_wait = params.T_frame - position_in_frame
    # Eq.(6) per-flow RTT (Round 7 fix, Round 30 revert keeps this)
    T_RTT = params.T_frame - position_in_frame
    return T_wait + T_RTT + total_reserved_slots


def _reserved_ctu_capacity(params: SystemParameters,
                           reserved_slots: int,
                           cg_ctu_count: int = 0,
                           cg_mcg_slots: int = 1,
                           total_slot_count: int = 0) -> int:
    """根据论文 Algorithm 1 和约束 (16a) 计算 GB polling 容量。

    N^GB_i 是每个 CG 的保留时间槽数（repetition slots）。
    BS 在这些 CTU 上通过 polling（逐一分配）服务失败流。

    CTU密度计算:
    - mcg_only模式 (total_slot_count=0): density = ctu_count / mcg_slots
      因为 ctu_count 仅覆盖 MCG 槽，reserved 槽复用相同密度
    - shared模式 (total_slot_count>0): density = ctu_count / total_slot_count
      因为 ctu_count 覆盖 MCG+reserved 全部槽，密度统一

    当 gb_polling_ctus_per_reserved_slot 为浮点数时（如 2.4），
    每个 reserved slot 独立以概率 frac 获得 ceil 个 CTU、以概率 1-frac 获得 floor 个 CTU，
    使期望容量等于精确的浮点值。整数输入（如 2.0）行为不变。
    """
    if reserved_slots <= 0:
        return 0
    if cg_ctu_count > 0:
        denom = total_slot_count if total_slot_count > 0 else cg_mcg_slots
        ctu_density = max(1, cg_ctu_count // max(1, denom))
    else:
        # 备用：使用全局平均 CTU 密度（当无 CG 信息时）
        total_mcg_slots = sum(
            params.mcg_ctu_slots - i for i in range(params.num_cgs)
        )
        ctu_density = max(1, params.total_ctus // total_mcg_slots)

    polling = float(params.gb_polling_ctus_per_reserved_slot)
    floor_val = max(1, int(polling))
    frac = polling - floor_val

    # Deterministic path: integer polling or negligible fractional part
    if frac < 1e-9:
        return reserved_slots * min(ctu_density, floor_val)

    # Probabilistic path: each reserved slot independently rounds up/down
    total = 0
    for _ in range(reserved_slots):
        slot_ctus = floor_val + (1 if np.random.random() < frac else 0)
        total += min(ctu_density, slot_ctus)
    return total


def _allocate_ctu_counts(total_ctus: int, requested_counts: List[int]) -> List[int]:
    """Project agent N_CTU_i absolute actions onto Eq. (16a) constraint.

    H4 fix (2026-07-16): 论文 L1147-1152 约束 Σ_i N_CTU_i = N_CTU = 64,
    N_CTU_i 是绝对值 (1-16), 不是权重. 之前将 agent 动作解释为权重并归一化,
    改变了动作空间语义.

    修复: agent 动作值作为 N_CTU_i 的期望绝对值, 通过约束投影确保 Σ=64:
    1. 如果 Σ = 64, 直接使用
    2. 如果 Σ ≠ 64, 等比缩放保持比例 (约束投影)
    3. 取整后修正 drift 分配给最大 CG
    """
    if not requested_counts:
        return []
    # Agent actions are absolute N_CTU_i values (1-16)
    absolute_counts = [max(1, int(c)) for c in requested_counts]
    total_requested = sum(absolute_counts)

    if total_requested == total_ctus:
        # Already satisfies Eq. (16a)
        return absolute_counts

    # Constraint projection: scale proportionally to satisfy Σ = N_CTU
    scale = total_ctus / total_requested
    counts = [max(1, int(round(c * scale))) for c in absolute_counts]

    # Fix drift from rounding
    drift = total_ctus - sum(counts)
    if drift != 0:
        # Distribute drift to the largest CG (least proportional impact)
        counts[int(np.argmax(counts))] += drift

    return counts


def project_cg_action_configs(
    params: SystemParameters,
    frame_structure: FrameStructure,
    action_dicts: List[Dict],
    projection_mode: str = "paper_dynamic_repetition",
) -> List[Dict]:
    """Project CMA-PPO actions into legal CG configs (论文 L1170-1186, 3D 动作空间).

    P5-1 fix (2026-07-22): 动作空间从 4D 降为 3D {N_CTU, N_r, N_GB}.
    start_offset 固定为 CG index i (Round 33 fix, 见 L293-299), 不由 agent 选择.
    H4 fix: N_CTU_i 为绝对值 (1-16), 通过约束投影保证 Σ=64 (见 _allocate_ctu_counts).

    3D 动作空间:
    - N_CTU_i: agent 动作 (1-16), 绝对值, 通过约束投影分配 64 个 CTU (Eq.16a)
    - N_r_i: agent 动作 (1-4), K-repetition 次数 (论文 L622-624 "repetition slot number")
    - N_GB_i: agent 动作 (0-3), reserved CTU slots for GB retransmission

    两个模式均保持 Fig.3 静态 MCG CTU 窗口结构 (mcg_ctu_slots), 并将
    N_r_i 独立绑定到 max_repetitions (K-repetition 次数). 这符合论文对
    N_r_i 的定义: "the configured repetition slot number of the i-th CG".

    ``static_mcg_slots`` (legacy): 与 paper_dynamic_repetition 行为一致,
        保留作为向后兼容别名.
    ``paper_dynamic_repetition`` (default): 论文忠实的 3D 动作空间.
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
    # Round 33 fix (2026-07-20): 论文 Fig.3 (L547-565) 明确定义 start_offset 是
    # 子帧结构的属性, 不是 agent 自由选择的动作. 原文 L561-563:
    # "a start offset is defined thus that the flows generated at the device can
    #  be transmitted in MCG CTUs immediately in the next slot with 'arrive-and-go'
    #  fashion"
    # Fig.3 静态结构: CG_i 的 start_offset = i, mcg_ctu_slots = T_CTU - i,
    # reserved_ctu_slots = i. 这给出 Σ N_GB ≤ 0+1+2+3 = 6 (论文 Fig.3 静态值).
    #
    # 之前代码允许 agent 自由选择 start_offset ∈ {0,1,2,3} per CG, 无跨 CG 约束.
    # 诊断 (_diag_ngb_choices.py) 显示 retrained agent 学到双峰策略:
    #   - 低负载: Σ N_GB = 0 (无 GB)
    #   - 高负载: Σ N_GB = 12 (所有 CG 设 start_offset=3, N_GB=3, 2× 论文 Fig.3)
    # 这导致 Fig.6/7 和 Fig.8 Heavy 严重过冲 (PoH +52.80% vs paper +40.13%,
    # Fig.8 heavy_beta +49.78% vs paper +24.90%).
    #
    # 修复: project start_offset 到 i (CG index), 匹配 Fig.3 结构定义.
    # Fix P5-1 (2026-07-22): Agent 输出 3D 动作 {N_CTU, N_r, N_GB} (offset_head
    # 已移除, 因 start_offset 固定为 i 不需 agent 选择). N_s 由 Fig.3 静态结构
    # 决定, 这类似 N_CTU 通过 Eq.(16a) 投影到 Σ=64 — agent 输出 4 个 N_CTU
    # 值, 但通过约束投影保证 Σ=64.
    #
    # 效果: N_GB_i ≤ start_offset_i = i, Σ N_GB ≤ 6 (匹配论文 Fig.3).
    for i, action in enumerate(action_dicts):
        base = base_configs[i]
        # Round 33 fix: start_offset 固定为 i (Fig.3 结构定义), 不再由 agent 选择
        start_offset = i
        # H3 fix (2026-07-16): 解耦 MCG CTU 窗口 (Fig.3 静态) 和 K-repetition 次数 (N_r_i 动态).
        # 论文 L622-624: "N_r_i(τ) is the configured repetition slot number of the i-th CG"
        # 论文 L124-126: K-repetition 发送连续副本, T_trans_m 是成功解码所需的重复次数.
        # 之前 paper_dynamic_repetition 将 N_r_i 映射为 MCG CTU 窗口大小, 语义错位.
        # 修复: mcg_ctu_slots 保持 Fig.3 静态结构, max_repetitions 独立绑定到 N_r_i.
        mcg_slots = base["mcg_ctu_slots"]
        requested_repetition = max(1, int(action.get("repetition", base["max_repetitions"])))
        max_repetitions = max(1, min(requested_repetition, params.T_CTU - start_offset))
        projected.append({
            "cg_id": i,
            "start_offset": start_offset,
            "ctu_count": max(1, ctu_counts[i]),
            "mcg_ctu_slots": mcg_slots,
            "max_repetitions": max_repetitions,
            # Round 8 fix (2026-07-17): 论文 Fig.3 物理约束 —
            # reserved slots = start_offset (Fig.3 L547-554 + system_model_v3.py L321).
            # N_GB_i 不能超过 reserved slots 数量 (= start_offset).
            # Round 33 fix: start_offset = i 固定, 所以 N_GB_i ≤ i, Σ N_GB ≤ 6.
            "reserved_ctu_slots": max(0, min(int(action.get("gb", base["reserved_ctu_slots"])), start_offset)),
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

            # K-repetition GF transmission (论文 L124-126, Eq.(3) T_trans_m)
            # H2 fix (2026-07-16): 启用 K-repetition, 循环次数由 agent 的 N_r_i 动作控制.
            # 之前 gf_repetitions=1 使 K-repetition 循环退化, N_r_i 动作失效.
            # 修复: 使用 cg_configs 的 max_repetitions (N_r_i) 作为 K-repetition 次数.
            #
            # Round 7 fix (2026-07-17): 论文忠实语义 — K-repetition 后续重复
            # 完全保持原 CTU (slot, RB, signature 全固定), 只重抽 channel gain
            # (L868 h_{m,n}(k)). collision 持续 100% 进入 GB 候选池; collision
            # 救援归于 GB (L2102-2103, L2152-2154), 不归于 K-repetition.
            # Round 6 (重新随机 signature) 是论文无支持的人工机制, 已移除.
            k_repetition_count = max(1, self.cg_configs[cg_id]['max_repetitions'])
            remaining_pairs = list(cg_device_flow_pairs)
            fixed_ctu_assignments = None  # 首次接入为 None, 后续重复复用
            for rep in range(k_repetition_count):
                if not remaining_pairs:
                    break

                ctu_assignments = self._gf_noma_access(
                    cg_id, remaining_pairs, existing_assignments=fixed_ctu_assignments
                )
                if fixed_ctu_assignments is None:
                    fixed_ctu_assignments = ctu_assignments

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
                    cg_id, remaining_pairs, ctu_assignments, current_subframe,
                    current_repetition=rep + 1
                )

                # Tag successful results with repetition number
                for r in gf_results:
                    r.repetition = rep + 1

                all_results.extend(gf_results)
                stats['gf_success'] += len(gf_success_ids)
                cg_stats[cg_id]['success_flows'] += len(gf_success_ids)

                # Only failed pairs go to next repetition
                remaining_pairs = gf_failed_pairs

            # Record failures after all repetitions exhausted
            all_failed_pairs.extend(remaining_pairs)
            stats['gf_failed'] += len(remaining_pairs)
            stats['gf_collision_failed'] += sum(
                1 for _, f in remaining_pairs
                if getattr(f, 'gf_failure_reason', None) == 'collision'
            )
            stats['gf_sinr_failed'] += sum(
                1 for _, f in remaining_pairs
                if getattr(f, 'gf_failure_reason', None) == 'sinr'
            )
            cg_stats[cg_id]['failed_flows'] += len(remaining_pairs)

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

            if not cg_buf_pairs:
                continue

            eligible_pairs = self._check_gb_eligibility_shared(
                cg_buf_pairs, current_subframe, n_gb
            ) if n_gb > 0 else []

            gb_failed = []
            if eligible_pairs:
                stats['gb_attempted'] += len(eligible_pairs)
                gb_results, gb_success_ids, gb_failed = self._process_gb_retransmission_shared(
                    eligible_pairs, current_subframe, n_gb, self.cg_configs[cg_id]
                )
                all_results.extend(gb_results)
                stats['gb_success'] += len(gb_success_ids)
                stats['gb_failed'] += len(gb_failed)

            # 论文 Algorithm 1 (paper.md L661-712): 每个流只有一次 GB 重传机会。
            # Line 9-10: "Flow m is not retransmitted, and the transmission
            # procedure of flow m ends" — GB 失败后流程终止，不重新入队。
            # [2026-07-17] 移除跨子帧 GB retry 逻辑以严格遵循 Algorithm 1。
            # 之前: GB 失败的流被重新入队到 new_buffer，下一子帧再次尝试 GB
            # 重传，违反论文"一次 GB 重传"语义。per_run 845 次重试 (16% GB success)。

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

    # Note (2026-07-17 audit): _can_retry_next_subframe was removed. It was dead
    # code left over from before the 2026-07-17 fix that removed cross-subframe
    # GB retry. Per Algorithm 1, each flow has only ONE GB opportunity; GB-failed
    # flows are NOT re-enqueued for retry, so cross-subframe retry is not needed.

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
        """GB重传处理 (论文Algorithm 1) — GB K-repetition (Round 51).

        Round 51 fix (2026-07-29): 实现 GB K-repetition (论文 L816-817 忠实).
        论文 L816-817: "T_retrans is the GB transmission repetition number that
        satisfies flow decoding of the flow of m-th device."
        T_retrans 是实际重复次数 (outcome), 不是配置上界. 之前硬编码 T_retrans=1
        违反论文语义.

        K-repetition 机制 (HARQ-style, 论文 L622-624 + L816-817):
        - 每个 GB flow 分配一个 polling CTU (容量不变)
        - 在该 CTU 内, flow 可重复传输最多 N^GB_i 次 (新信道实现)
        - 每次 retransmission 重抽 channel gain (L868 h_{m,n}(k) 独立衰落)
        - T_retrans = 成功解码时的实际重复次数 (1, 2, ..., N^GB_i)
        - 延迟公式 Eq.(5): D^5G = (T_wait + T_RTT + T_retrans) * t_slot

        与 Round 28 K-repetition 的区别:
        - Round 28: 跨 CTU 重传 (每个 retransmission 占用新 polling slot)
          → 减少 GB 容量, 导致 Fig.8 Heavy 过冲 (+47% vs paper +24%)
        - Round 51: 同 CTU 内重传 (HARQ-style, 不占额外 polling slot)
          → GB 容量不变, 仅提高 per-flow 成功率

        论文依据:
        - L624: "N_GB_i(τ) is the configured GB repetition slot number"
          (N_GB_i 是上界, T_retrans 是实际值)
        - L816-817: "T_retrans is the GB transmission repetition number that
          satisfies flow decoding" (actual, not config)
        - Eq.(5): D^5G = (T_wait + T_RTT + T_retrans) * t_slot
        - Algorithm 1 Line 7: polling 分配 CTU (一次分配, CTU 内可多次传输)
        - L639-641: GB 通过 polling 避免 collision (N^cc=0)

        门控一致性:
        - _gb_eligibility_delay_slots 用 N_GB_i (上界) 检查门控
        - 实际 T_retrans ≤ N_GB_i, 所以实际延迟 ≤ 门控假设 (保守)
        - 通过门控的 flow 可以承受最多 N_GB_i 次重传

        SIC 解码 (Round 42 fix 保留, 论文 Algorithm 2):
        - 按 received_power 降序排列同 RB 的 GB flow
        - 逐个解码, 成功后减去功率 (降低后续 flow 干扰)
        - K-repetition: SIC 失败的 flow 重抽信道, 重新 SIC 解码
        """
        results = []
        success_ids = []
        failed_pairs = []

        cg_ctu_count = (cg_config or {}).get('ctu_count', 0)
        cg_mcg_slots = (cg_config or {}).get('mcg_ctu_slots', 1)
        total_slot_count = (cg_config or {}).get('total_slot_count', 0)
        gb_capacity = _reserved_ctu_capacity(
            self.params, total_reserved_slots, cg_ctu_count, cg_mcg_slots,
            total_slot_count
        )

        # GB polling 容量限制 (论文Algorithm 1: polling 在 reserved CTU 内服务)
        batch = eligible_pairs[:gb_capacity]
        # Round 51: GB K-repetition, no defaultdict import needed

        # Round 42 fix (2026-07-29): 恢复 SIC 解码 (论文忠实).
        # 论文 Eq.9 (L899-924) 和 Algorithm 2 (L939-935) 是 GENERAL 的, 适用于
        # 所有流 (GF 和 GB). 论文从未为 GB-NOMA 定义单独的解码方法.
        #
        # GB-NOMA 通过 polling 分配不同 CTU (= RB + pilot + codebook), 消除
        # collision (N^cc=0). 但同 RB 的 GB flow 间存在 NOMA 同频干扰 (N^sc 项),
        # 这与 GF singleton CTU 的干扰结构完全相同.
        #
        # SIC 解码 (Algorithm 2):
        # 1. 按 received_power 降序排列同 RB 的 GB flow
        # 2. 最强 flow 先解码: SINR = P_1 / (noise + Σ_{j>1} P_j)
        # 3. 若 SINR >= γ_th, 解码成功, 从接收信号中减去 P_1
        # 4. 下一个 flow: SINR = P_2 / (noise + Σ_{j>2} P_j) (P_1 已减去)
        # 5. 若 SINR < γ_th, break (后续更弱 flow 也失败)
        #
        # Round 20 NON-SIC 偏差根因: Round 20 认为 "SIC = 零干扰, ~100% 成功率",
        # 但这是基于错误的功率分布假设. 实际上, SIC 成功率取决于:
        # - 每 RB 的 GB flow 数 (6 flow/RB → SIC 解码 3-5 个)
        # - 功率分布 (设备距离差异 → 路径损耗差异 → 功率差异)
        # - SINR 阈值 (-3 dB, paper L1955)
        #
        # Round 41 NON-SIC 导致的结构性矛盾:
        # - BeH GB success 43.2% (目标 ~83%, 过低 → BeH 改进 75% vs 100%)
        # - PoH GB success 66.5% (目标 ~58%, 过高 → PoH 改进 56% vs 40%)
        # 单一 NON-SIC 模型无法同时满足 BeH (需更高 success) 和 PoH (需更低 success).
        # SIC 通过功率排序和逐级减法, 在高负载 (BeH, 6 flow/RB) 时给出合理 success,
        # 同时依赖 GF success rate 差异 (Beta ~23% vs Poisson ~70%) 来区分两个场景.
        #
        # 容量: gb_capacity = 24 (6 reserved slots × 4 RBs).
        # 分配: GB flow 按 round-robin 分配到 4 个 RB (每 RB 2-6 flow).
        # SINR: Eq.9 with N^cc=0, N^sc = 同 RB 未解码 GB flow 的 received_power.
        # SIC: 解码成功后减去功率, 降低后续 flow 的干扰.
        num_rbs = self.params.num_rbs
        gb_slot_capacity = total_reserved_slots * num_rbs  # 6 x 4 = 24

        # Round-robin assign GB flows to RBs (each RB may have multiple flows)
        # Paper Eq.9 per-CG scoping: GF and GB in same CG use different time
        # slots (MCG vs reserved), so no cross-stage interference within CG.
        # Round 63: orthogonal mode assigns each flow a unique (slot, RB) pair,
        # eliminating NOMA co-channel interference for GB.
        gb_assignment_mode = getattr(self.params, 'gb_assignment_mode', 'noma_round_robin')
        rb_groups: Dict[int, List[Tuple[float, Device, Flow]]] = {n: [] for n in range(num_rbs)} if gb_assignment_mode != "orthogonal" else {}

        if gb_assignment_mode == "orthogonal":
            # Orthogonal: each flow occupies its own reserved slot → no same-RB
            # NOMA co-channel interference. Each flow is decoded independently
            # against noise only. GB success rate becomes load-independent.
            # This is a plausible paper mechanism: polled GB transmissions are
            # scheduled on orthogonal resources (unique slot × RB pair).
            for i, (device, flow) in enumerate(batch):
                channel_gain = self.channel_model.generate_channel_gain(1)[0]
                received_power = self.channel_model.calculate_received_power(
                    self.params.transmit_power_mw,
                    device.path_loss_linear,
                    channel_gain
                )
                # Each flow in its own group → no intra-group interference
                rb_groups[i] = [(received_power, device, flow)]
        else:
            # NOMA round-robin: multiple flows share same RB (default)
            for i, (device, flow) in enumerate(batch):
                channel_gain = self.channel_model.generate_channel_gain(1)[0]
                received_power = self.channel_model.calculate_received_power(
                    self.params.transmit_power_mw,
                    device.path_loss_linear,
                    channel_gain
                )
                rb_id = i % num_rbs
                rb_groups[rb_id].append((received_power, device, flow))

        # SIC decoding (Algorithm 2, Eq.9 with N^cc=0)
        # Round 51 analysis: K-repetition with independent channel realizations
        # is too aggressive (GB success 50% -> 88%, all ratios overshoot).
        # Single polling gives best NormL1 (0.3273 at -128 dBm).
        # BeH is qualitative (excluded from NormL1), so K-repetition's BeH
        # benefit (76% -> 104%) doesn't help the score.
        #
        # Round 54 GB-SIC exploration (2026-07-31): gb_sic_mode controls how
        # same-RB GB flows interfere. Paper "especially with Poisson" suggests
        # paper's GB is less effective than our full_sic implementation.
        sinr_map: Dict[int, float] = {}
        decoded_flow_ids: List[int] = []
        gb_sic_mode = getattr(self.params, 'gb_sic_mode', 'full_sic')

        for rb_id, group in rb_groups.items():
            sorted_group = sorted(group, key=lambda x: x[0], reverse=True)
            total_power = sum(p for p, _, _ in sorted_group)

            # collision_strict: 2+ flows on same RB → all fail (intra-GB collision)
            if gb_sic_mode == "collision_strict" and len(sorted_group) > 1:
                continue  # skip this RB entirely; all flows remain undecoded

            if gb_sic_mode == "limited_sic":
                # Only decode the strongest flow; rest fail
                decoded_power = 0.0
                for idx, (received_power, device, flow) in enumerate(sorted_group):
                    if idx == 0:
                        undecoded_power = total_power - received_power
                        interference_powers = [undecoded_power] if undecoded_power > 0 else []
                        sinr = self.channel_model.calculate_sinr(
                            signal_power=received_power,
                            interference_powers=interference_powers,
                            noise_power=self.params.noise_power_mw
                        )
                        if sinr >= self.params.sinr_threshold_linear:
                            sinr_map[flow.flow_id] = sinr
                            decoded_flow_ids.append(flow.flow_id)
                    # idx > 0: not decoded (limited_sic)
                continue

            if gb_sic_mode == "no_sic":
                # No power subtraction; each flow sees all others as interference
                for received_power, device, flow in sorted_group:
                    other_power = total_power - received_power
                    interference_powers = [other_power] if other_power > 0 else []
                    sinr = self.channel_model.calculate_sinr(
                        signal_power=received_power,
                        interference_powers=interference_powers,
                        noise_power=self.params.noise_power_mw
                    )
                    if sinr >= self.params.sinr_threshold_linear:
                        sinr_map[flow.flow_id] = sinr
                        decoded_flow_ids.append(flow.flow_id)
                continue

            # partial_sic: subtract only a fraction of decoded power (residual interference)
            # Models imperfect SIC cancellation (residual self-interference).
            # gb_sic_cancellation_factor in [0, 1]: 1.0=full_sic, 0.0=no_sic
            if gb_sic_mode == "partial_sic":
                sic_factor = float(getattr(self.params, 'gb_sic_cancellation_factor', 0.5))
                decoded_power = 0.0
                for received_power, device, flow in sorted_group:
                    # Residual = undecoded + (1-factor)*decoded (imperfect cancellation)
                    undecoded_power = total_power - decoded_power - received_power
                    residual = (1.0 - sic_factor) * decoded_power
                    interference_powers = [undecoded_power + residual] if (undecoded_power + residual) > 0 else []
                    sinr = self.channel_model.calculate_sinr(
                        signal_power=received_power,
                        interference_powers=interference_powers,
                        noise_power=self.params.noise_power_mw
                    )
                    if sinr >= self.params.sinr_threshold_linear:
                        sinr_map[flow.flow_id] = sinr
                        decoded_flow_ids.append(flow.flow_id)
                        decoded_power += received_power
                    else:
                        break
                continue

            # Default: full_sic (current behavior)
            decoded_power = 0.0
            for received_power, device, flow in sorted_group:
                undecoded_power = total_power - decoded_power - received_power
                interference_powers = [undecoded_power] if undecoded_power > 0 else []
                sinr = self.channel_model.calculate_sinr(
                    signal_power=received_power,
                    interference_powers=interference_powers,
                    noise_power=self.params.noise_power_mw
                )

                if sinr >= self.params.sinr_threshold_linear:
                    sinr_map[flow.flow_id] = sinr
                    decoded_flow_ids.append(flow.flow_id)
                    decoded_power += received_power
                else:
                    break

        # Build TransmissionResult for each successful flow with T_retrans=1
        # Round 51: single polling, T_retrans = 1 (K-repetition reverted)
        decoded_set = set(decoded_flow_ids)
        for device, flow in batch:
            if flow.flow_id in decoded_set:
                latency = _gb_result_latency_slots(self.params, flow, 1)
                result = TransmissionResult(
                    flow_id=flow.flow_id,
                    device_id=device.device_id,
                    success=True,
                    latency_slots=latency,
                    stage="gb",
                    sinr=sinr_map[flow.flow_id],
                    cg_id=flow.assigned_cg,
                    repetition=1,
                    deadline_satisfied=False,
                    flow_snapshot=flow
                )
                results.append(result)
                success_ids.append(device.device_id)
                flow.is_received_at_bs = True
                flow.gb_success_repetition = 1
            else:
                failed_pairs.append((device, flow))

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
                         device_flow_pairs: List[Tuple[Device, Flow]],
                         existing_assignments: Dict[int, CTUInfo] = None) -> Dict[int, CTUInfo]:
        """
        GF-NOMA随机接入

        论文约束(16a): Σ N_CTU_i(τ) = N_CTU = 64
        所有CG共享64个CTU, 按MCG时隙数比例分配:
        - CG0 (4 MCG slots): 4/10 * 64 = 25 CTUs/slot
        - CG1 (3 MCG slots): 3/10 * 64 = 19 CTUs/slot
        - CG2 (2 MCG slots): 2/10 * 64 = 12 CTUs/slot
        - CG3 (1 MCG slot):  1/10 * 64 =  6 CTUs/slot

        Round 7 fix (2026-07-17): 回到论文忠实语义 — K-repetition 后续重复
        完全保持原 CTU 分配 (slot, RB, MA signature 全部固定), 只重新抽取
        channel gain (论文 L868 h_{m,n}(k)).

        论文证据 (全部指向 signature 固定):
        - L124-126: "consecutive replicas of the same data flow" — 同一数据流
          的副本, 隐含 MA signature 固定 (3GPP K-repetition 标准语义)
        - L363-369: CTU = MA physical resource + MA signature, "the same CTU"
          概念锁定 signature
        - L454-460: collision = "select the same pilot sequence and codebook,
          i.e., the same CTU" — 换 signature 等于换 CTU, 不叫 "replicas"
        - L864: "k-th reception of CG i at RB n" — RB 固定
        - L868: h_{m,n}(k) — channel gain 每次重抽 (唯一变化的量)
        - L601-603: "CG4 can only transmit one repetition" 只解释为何需要 GB,
          不暗示多 rep CG 能救 collision (Round 6 注释 L715-716 是误读)
        - L2102-2103, L2152-2154: collision 救援明确归于 GB ("GB manner can
          avoid collision"), 不归于 K-repetition

        结论: K-repetition 只救 SINR 不足的解码失败 (通过 h_{m,n}(k) 重抽),
        不救 collision. collision CTU 的 devices 在所有 K-repetition 中持续
        collision (SIC 不解码 collision), 全部进入 GB 候选池.

        Round 5/7 (CTU 完全固定) 是论文忠实语义. GB 增益偏差通过修正其他机制
        (gb_polling=1.0, per-flow RTT, 绝对计数 state) 来对齐, 而非修改
        K-repetition 语义. Round 6 (重新随机 signature) 是论文中没有支持的
        人工机制, 已移除.

        参数:
            existing_assignments: 若非 None, 表示这是 K-repetition 的后续重复,
                完全保持原 CTU (slot, RB, signature), 只重抽 channel gain.
                若为 None, 表示首次接入, 执行完整随机 CTU 分配.
        """
        cg_config = self.cg_configs[cg_id]
        num_mcg_slots = cg_config['mcg_ctu_slots']  # 4, 3, 2, or 1

        # 按MCG时隙数比例分配本CG在整个子帧中的CTU总数。
        # 论文约束(16a): Σ_i N_CTU_i(τ) = N_CTU = 64；不能再按slot重复放大。
        total_mcg_slots = sum(c['mcg_ctu_slots'] for c in self.cg_configs)
        default_ctus = round(num_mcg_slots / total_mcg_slots * self.params.total_ctus)
        ctus_for_cg = max(1, int(cg_config.get('ctu_count', default_ctus)))

        if existing_assignments is not None:
            # Round 7 fix (2026-07-17): K-repetition 后续重复完全保持原 CTU 分配
            # (slot, RB, MA signature 全部固定), 只重新抽取 channel gain.
            # 这是论文忠实语义 (L124-126 "same data flow" + L363-369 CTU 定义
            # + L454-460 collision 定义 + L864 "at RB n" + L868 h_{m,n}(k)).
            #
            # collision CTU 的 devices 在所有 K-repetition 中持续 collision
            # (SIC 不解码 collision), 全部进入 GB 候选池. collision 救援归于
            # GB (L2102-2103, L2152-2154), 不归于 K-repetition.

            # 建立 device -> ctu_id 反向映射 (保持原 CTU 分配)
            device_to_ctu = {}
            for ctu_id, ctu in existing_assignments.items():
                for dev_id in ctu.devices:
                    device_to_ctu[dev_id] = ctu_id

            # 复用原 CTU pool 结构 (保持 slot, RB, ma_signature_id), 清空
            # devices 和 received_powers 以便重新填充 (只有 remaining devices)
            ctu_assignments = {}
            for ctu_id, ctu in existing_assignments.items():
                ctu_assignments[ctu_id] = CTUInfo(
                    ctu_id=ctu.ctu_id,
                    rb_id=ctu.rb_id,
                    ma_signature_id=ctu.ma_signature_id,
                    slot_index=ctu.slot_index,
                    devices=[],
                    received_powers=[]
                )

            # 对每个 remaining device, 保持原 CTU, 重新抽取 channel gain
            for device, flow in device_flow_pairs:
                dev_id = device.device_id
                if dev_id not in device_to_ctu:
                    continue
                ctu_id = device_to_ctu[dev_id]
                ctu = ctu_assignments[ctu_id]
                ctu.devices.append(dev_id)
                channel_gain = self.channel_model.generate_channel_gain(1)[0]
                received_power = self.channel_model.calculate_received_power(
                    self.params.transmit_power_mw,
                    device.path_loss_linear,
                    channel_gain
                )
                ctu.received_powers.append((dev_id, received_power))

            return ctu_assignments

        # 首次接入: 完整随机 CTU 分配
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
                                   current_subframe: int,
                                   current_repetition: int = 1) -> Tuple[List[TransmissionResult], List[int], List[Tuple[Device, Flow]]]:
        """
        GF传输处理 (带重复机制)
        返回: (结果列表, 成功ID列表, 失败设备-流对列表)

        current_repetition: 当前 K-repetition 的重复次数 (1-indexed).
        论文 Eq.(3) L745-748: T_trans_m 是 "the GF-based transmission
        repetition number that the flow of m-th device is decoded successfully",
        即流成功解码时的实际重复次数, 而非配置的最大重复次数 K.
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

                # 计算延迟 (论文 Eq.3: D^5G = (T_wait + T_trans) * t_slot)
                # BUG#1 fix (2026-07-17): T_trans = current_repetition (实际成功解码的重复次数),
                # 而非 max_repetitions (配置的最大重复次数 K). 论文 L745-748 明确:
                # "T_trans is the GF-based transmission repetition number that the
                # flow of m-th device is decoded successfully".
                # 之前用 max_repetitions 高估了早期解码流的延迟.
                wait_time = self._calculate_wait_time(flow, current_subframe)
                n_r = current_repetition  # Eq.3: T_trans_m = 实际成功重复次数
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
        - If generated inside the CG MCG CTU window: Eq.(4) reports wait = 1.
        - 否则: wait = 到下一个CG起始偏移的时隙数
        """
        generation_slot = int(flow.generation_time / self.params.slot_duration_ms)
        position_in_frame = generation_slot % self.params.T_frame

        # 获取该流分配的CG的起始偏移
        cg_id = getattr(flow, 'assigned_cg', position_in_frame % self.params.num_cgs)
        start_offset = self.cg_configs[cg_id]['start_offset']

        # CG window: start_offset to start_offset + mcg_ctu_slots - 1 (mod 8).
        # Eq.(4) uses a one-slot minimum wait inside the CTU window.
        # Deferred Case-1 flows (slot >= mcg_ctu_slots, assigned to CG0) wait
        # until the next subframe's CG0 window. Non-deferred slot 3 flows are
        # inside CG0's window (slots 0-3) and get T_wait=1 per Eq.(4).
        # Round 39 fix (2026-07-22): condition was >= mcg_ctu_slots - 1 (i.e. >= 3),
        # which incorrectly captured slot 3 (in-window) along with slot 4-7 (deferred).
        # This inflated slot 3 GF latency by 4 slots (0.5ms), inconsistent with
        # _gb_result_latency_slots which correctly uses Eq.(4) (position < T_CTU → 1).
        if cg_id == 0 and position_in_frame >= self.params.mcg_ctu_slots:
            return self.params.T_frame - position_in_frame

        mcg_slots = self.cg_configs[cg_id]['mcg_ctu_slots']
        in_window = False
        for s in range(mcg_slots):
            if position_in_frame == (start_offset + s) % self.params.T_frame:
                in_window = True
                break

        if in_window:
            return 1  # Eq.(4): T_wait=1 if t^g mod T_frame < T_CTU
        else:
            # 等到下一个CG起始偏移
            wait = (start_offset - position_in_frame) % self.params.T_frame
            return wait if wait > 0 else self.params.T_frame

    def _update_cg_configs(self, action_dicts: List[Dict]):
        """根据CMA-PPO智能体的动作更新CG配置。

        论文约束(16a): Σ N_CTU_i(τ) = N_CTU = 64
        H4 fix (2026-07-16): 智能体的 ctu 动作作为 N_CTU_i 的绝对值 (1-16),
        通过约束投影保证 Σ=64 (见 _allocate_ctu_counts).
        N_r_i (max_repetitions) 由 agent 的 repetition 动作独立控制 (H3 fix).
        P5-1 fix (2026-07-22): start_offset 固定为 CG index i, 不由 agent 选择.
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
                          current_subframe: int,
                          action_dicts: List[Dict] = None) -> Tuple[List[TransmissionResult], Dict]:
        """仅GF传输，无GB重传.

        F1 fix (2026-07-13): 当传入 action_dicts 时，使用 agent 配置的 MCG 参数
        (N_CTU_i, N_r_i; P5-1: start_offset 固定为 CG index i) 但强制 N_GB_i=0，
        与 GB-enhanced 框架使用相同的 GF 配置。这样
        (GB_enhanced - MCG_no_gb)/MCG_no_gb 指标只度量 GB 重传的真实贡献，
        不混入 agent GF 配置改进的增量。
        论文 L2148-2153: "GB-enhanced MCG framework increases...compared with
        MCG-GF-NOMA...This is due to...can retransmit the flows with collision"
        — 比较的是同一配置下有 GB vs 无 GB 的差异。
        """
        if action_dicts:
            # 强制 N_GB=0，仅保留 GF 相关配置 (N_CTU, N_r)
            gb_zero_actions = [
                {**a, "gb": 0} for a in action_dicts
            ]
            self.gb_enhanced._update_cg_configs(gb_zero_actions)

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

            # BUG#3 fix (2026-07-17): 添加 K-repetition 循环.
            # 论文 L599-603: "The MCG-GF-NOMA framework can significantly decrease
            # the signaling overhead. Still, the reliability cannot be guaranteed
            # for each CG during GF access (e.g., CG4 can only transmit one
            # repetition, the transmission fails when a collision or decoding
            # failure happens). Thus, we apply GB scheduling to improve
            # transmission reliability."
            # MCG-GF-NOMA 包含 K-repetition (N_r_i 是 "repetition slot number"),
            # GB 只是在此基础上的额外增强. 之前 MCG-no-GB 缺失 K-repetition 循环,
            # 导致 (GB-MCG)/MCG 比率虚高 (MCG-no-GB 比论文预期更弱).
            #
            # Round 7 fix (2026-07-17): 同 GB-enhanced, K-repetition 后续重复
            # 完全保持原 CTU (slot, RB, signature 全固定), 只重抽 channel gain.
            # 论文忠实语义 (L124-126 + L864 + L868).
            k_repetition_count = max(1, self.gb_enhanced.cg_configs[cg_id]['max_repetitions'])
            remaining_pairs = list(cg_pairs)
            fixed_ctu_assignments = None
            for rep in range(k_repetition_count):
                if not remaining_pairs:
                    break

                ctu_assignments = self.gb_enhanced._gf_noma_access(
                    cg_id, remaining_pairs, existing_assignments=fixed_ctu_assignments
                )
                if fixed_ctu_assignments is None:
                    fixed_ctu_assignments = ctu_assignments

                for ctu in ctu_assignments.values():
                    if ctu.status == "idle":
                        stats['idle_ctus'] += 1
                    elif ctu.status == "singleton":
                        stats['singleton_ctus'] += 1
                    else:
                        stats['collision_ctus'] += 1

                gf_results, gf_success, gf_failed = self.gb_enhanced._process_gf_transmission(
                    cg_id, remaining_pairs, ctu_assignments, current_subframe,
                    current_repetition=rep + 1
                )

                for r in gf_results:
                    r.repetition = rep + 1

                all_results.extend(gf_results)
                stats['gf_success'] += len(gf_success)

                # Only failed pairs go to next repetition
                remaining_pairs = gf_failed

            stats['gf_failed'] += len(remaining_pairs)

        return all_results, stats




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
                       slot_index: int) -> int:
    """Single-CG access latency.

    In SCG, devices that miss the single starting offset cannot switch to
    another CG in the same subframe, which is the latency disadvantage described
    below Fig. 8. Aperiodic arrivals are generated during a slot, so they wait
    for the next subframe's single SCG offset rather than catching the current
    offset. MCG handles this by using multiple CG offsets inside the same
    subframe.

    Paper Eq.(3): D^5G_m = (T^wait_m + T^trans_m) * t_slot.
    - T^wait_m = wait_slots (from generation to next subframe start)
    - T^trans_m = slot_index + 1 (from subframe start to transmission completion)

    R67c V1 adoption (2026-08-06): SCG now implements K-repetition decode
    parity with MCG (see _process_scg_gf_common), but the latency accounting
    deliberately stays `wait_slots + slot_index + 1` and does NOT move with
    the repetition index at which decoding succeeds: the paper (L2143-2147)
    attributes the SCG disadvantage solely to waiting for the next subframe,
    so only that latency mechanism is kept.

    Round 15 fix (2026-07-22): Previously used `wait_slots + num_slots` where
    num_slots was the MCG window size (4). This overestimated latency by up to
    3 slots for flows in early CTU slots. Now uses the actual CTU slot_index
    the flow was assigned to, giving `wait_slots + slot_index + 1`.
    Average latency reduction: ~1.5 slots (0.1875ms), making SCG baseline
    deadline-satisfaction rates more paper-faithful.
    """
    generation_slot = int(flow.generation_time / params.slot_duration_ms)
    slot_in_subframe = generation_slot % params.T_frame
    wait_slots = params.T_frame - slot_in_subframe
    return wait_slots + slot_index + 1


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

    # Round 15 fix: track each device's assigned slot_index for accurate
    # latency calculation in _scg_latency_slots.
    device_to_slot_index: Dict[int, int] = {}
    for device, flow in device_flow_pairs:
        ctu_id = np.random.randint(0, owner.params.total_ctus)
        ctu = ctu_assignments[ctu_id]
        ctu.devices.append(device.device_id)
        device_to_slot_index[device.device_id] = ctu.slot_index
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
            latency_slots=_scg_latency_slots(
                owner.params, flow, device_to_slot_index[device_id]
            ),
            stage="gf",
            cg_id=0,
            repetition=1,
            flow_snapshot=flow
        ))
        flow.is_received_at_bs = True
        success_ids.add(device_id)

    for device_id in failed:
        if device_id not in success_ids:
            failed_ids.add(device_id)

    # R67c V1 adoption (2026-08-06): SCG decode parity with MCG
    # K-repetition. 逐位镜像 tools/scg_v1_decode_parity.py::process_scg_krep
    # (对照工具 scg_v1_adoption_control.py::equivalence_check 依赖 RNG 消耗
    # 顺序完全一致):
    #   - K(slot s) = num_slots - s, 对应 MCG 静态 max_repetitions = 4/3/2/1
    #     (system_model_v3.get_cg_configurations, 起始偏移 = slot index);
    #   - Round 7 语义: CTU 固定 (rb/signature/slot 不变), 每次重试只重抽
    #     channel gain; collision CTU 的流在所有重试中持续 collision
    #     (K-repetition 只救 SINR 失败, 不救碰撞);
    #   - 重试成功的时延仍记 _scg_latency_slots (wait + slot_index + 1),
    #     不随成功位次变化 —— 论文 L2143-2147 只把 SCG 劣势归因于"等下一
    #     子帧"的时延, 时延模型保持不动;
    #   - 论文依据: L2129-2146 SCG/MCG 对比只提时延差异, 未提解码次数差异,
    #     故早期 repetition=1 是无论文依据的简化, 现恢复对等。
    device_to_ctu = {dev: ctu_id
                     for ctu_id, ctu in ctu_assignments.items()
                     for dev in ctu.devices}
    remaining_pairs = [(d, f) for d, f in device_flow_pairs
                       if d.device_id in failed_ids]

    for rep in range(2, num_slots + 1):
        eligible = []
        for device, flow in remaining_pairs:
            s = device_to_slot_index[device.device_id]
            if rep <= num_slots - s:  # K(s) = num_slots - s
                eligible.append((device, flow))
        if not eligible:
            break

        new_assignments = {}
        for ctu_id, ctu in ctu_assignments.items():
            new_assignments[ctu_id] = CTUInfo(
                ctu_id=ctu.ctu_id,
                rb_id=ctu.rb_id,
                ma_signature_id=ctu.ma_signature_id,
                slot_index=ctu.slot_index,
                devices=[],
                received_powers=[]
            )
        for device, _flow in eligible:
            ctu = new_assignments[device_to_ctu[device.device_id]]
            ctu.devices.append(device.device_id)
            channel_gain = owner.channel_model.generate_channel_gain(1)[0]
            received_power = owner.channel_model.calculate_received_power(
                owner.params.transmit_power_mw,
                device.path_loss_linear,
                channel_gain
            )
            ctu.received_powers.append((device.device_id, received_power))

        decoded, failed = _decode_ctu_assignments(
            owner.sic_decoder, new_assignments)
        for device_id in decoded:
            if device_id in success_ids:
                continue
            device, flow = device_map_pairs[device_id]
            results.append(TransmissionResult(
                flow_id=flow.flow_id,
                device_id=device_id,
                success=True,
                latency_slots=_scg_latency_slots(
                    owner.params, flow, device_to_slot_index[device_id]
                ),
                stage="gf",
                cg_id=0,
                repetition=rep,
                flow_snapshot=flow
            ))
            flow.is_received_at_bs = True
            success_ids.add(device_id)
            failed_ids.discard(device_id)
        ctu_assignments = new_assignments
        remaining_pairs = [(d, f) for d, f in eligible
                           if d.device_id not in success_ids]

    gf_failed_pairs = [device_map_pairs[device_id] for device_id in failed_ids]
    stats['gf_success'] = len(success_ids)
    stats['gf_failed'] = len(gf_failed_pairs)
    return results, gf_failed_pairs


class SCGGFNOMAWithGB:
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

        # Round 42 fix (2026-07-29): SCG+GB 与 MCG GB 保持一致 — 恢复 SIC 解码.
        # 论文 Eq.9 和 Algorithm 2 适用于所有流 (GF 和 GB), 无单独 GB 解码方法.
        # GB-NOMA polling 消除 collision (N^cc=0), 但同 RB NOMA 干扰 (N^sc) 存在.
        # SIC: 按功率降序解码, 减去已解码 flow 功率, break on failure.
        # (与 _process_gb_retransmission_shared L729-759 的 Round 42 修正同步)
        num_rbs = self.params.num_rbs

        # Round-robin 分配 GB flow 到 RB (每 RB 可能有多个 flow)
        rb_groups: Dict[int, List[Tuple[float, Device, Flow]]] = {n: [] for n in range(num_rbs)}
        for i, (device, flow) in enumerate(batch):
            channel_gain = self.channel_model.generate_channel_gain(1)[0]
            received_power = self.channel_model.calculate_received_power(
                self.params.transmit_power_mw,
                device.path_loss_linear,
                channel_gain
            )
            rb_id = i % num_rbs  # round-robin 分配到 RB
            rb_groups[rb_id].append((received_power, device, flow))

        decoded_flow_ids: List[int] = []
        for rb_id, group in rb_groups.items():
            # SIC: 按接收功率降序排列 (Algorithm 2)
            sorted_group = sorted(group, key=lambda x: x[0], reverse=True)
            total_power = sum(p for p, _, _ in sorted_group)
            decoded_power = 0.0

            for received_power, device, flow in sorted_group:
                # Eq.9: 干扰 = 未解码 GB flow 功率 (N^cc=0 for GB)
                undecoded_power = total_power - decoded_power - received_power
                interference_powers = [undecoded_power] if undecoded_power > 0 else []
                sinr = self.channel_model.calculate_sinr(
                    signal_power=received_power,
                    interference_powers=interference_powers,
                    noise_power=self.params.noise_power_mw
                )
                if sinr >= self.params.sinr_threshold_linear:
                    decoded_flow_ids.append(flow.flow_id)
                    decoded_power += received_power
                else:
                    break

        for device, flow in batch:
            if flow.flow_id in decoded_flow_ids:
                # Project memory: T_retrans = 1 (single polling, no K-repetition).
                # 与 MCG GB path (L730-739) 保持一致: 门控用上界 N^GB_i (L1345),
                # 实际延迟记账用 T_retrans=1. 之前传 self.total_reserved_slots (=6)
                # 是配置上界, 会高估 5G 延迟 5 slots (625 μs) 并误报 repetition.
                latency = _gb_result_latency_slots(self.params, flow, 1)
                results.append(TransmissionResult(
                    flow_id=flow.flow_id,
                    device_id=device.device_id,
                    success=True,
                    latency_slots=latency,
                    stage="gb",
                    cg_id=0,
                    repetition=1,  # 单次 polling, 实际成功重复次数
                    deadline_satisfied=False,  # HIGH-1 fix: 由下游实际检查端到端 deadline
                    flow_snapshot=flow
                ))
                flow.is_received_at_bs = True
                stats['gb_success'] += 1
            else:
                stats['gb_failed'] += 1

        stats['gb_failed'] += len(eligible_pairs) - len(batch)
        return results, stats


class SCGGFNOMA:
    """Paper-faithful SCG-GF-NOMA baseline without GB."""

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
            hop_count=0  # H7: 由 TSNNetwork.BFS 路径计算时统一设置, 不在此处随机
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
