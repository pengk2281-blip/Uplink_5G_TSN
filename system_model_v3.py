"""
5G-TSN系统模型 (V3修复版)
修复问题:
1. 路径损耗公式: P_received = P * |h|^2 * L_m (不带负指数)
2. RB带宽: 720 kHz (12子载波 × 60kHz)
3. SIC解码: 仅对singleton CTU进行
4. RB级干扰计算
"""

import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Dict
from enum import Enum


class FlowType(Enum):
    """流类型定义"""
    EMERGENCY_STOP = "emergency_stop"  # 紧急停止: 1ms
    CLOSED_LOOP = "closed_loop"        # 闭环控制: 2ms
    LEVEL_ALARM = "level_alarm"        # 液位报警: 5ms


@dataclass
class FlowConfig:
    """流配置"""
    flow_type: FlowType
    deadline_ms: float
    priority: int


# 流类型配置 (Table III)
FLOW_CONFIGS = {
    FlowType.EMERGENCY_STOP: FlowConfig(FlowType.EMERGENCY_STOP, 1.0, 3),
    FlowType.CLOSED_LOOP: FlowConfig(FlowType.CLOSED_LOOP, 2.0, 2),
    FlowType.LEVEL_ALARM: FlowConfig(FlowType.LEVEL_ALARM, 5.0, 1),
}


@dataclass
class SystemParameters:
    """系统参数 (Table III)"""
    # 5G NR参数
    numerology: int = 2                    # μ = 2
    subcarrier_spacing_khz: float = 60.0   # 60 kHz
    symbols_per_slot: int = 14
    mini_slot_symbols: int = 7             # N_sys = 7

    # 帧结构
    frame_duration_ms: float = 10.0
    subframe_duration_ms: float = 1.0
    slots_per_subframe: int = 8            # T_frame = 8

    # CTU参数
    num_rbs: int = 4                       # F = 4
    num_subcarriers_per_rb: int = 12       # 每RB 12个子载波
    num_ctus_per_rb: int = 16              # L = 16
    total_ctus: int = 64                   # N_CTU = F × L = 64

    # 子帧结构 (Fig. 3)
    mcg_ctu_slots: int = 4                 # 时隙0-3
    signaling_slots: int = 3               # 时隙4-6
    guard_band_slots: int = 1              # 时隙7

    # CG配置
    num_cgs: int = 4                       # N_CG = 4

    # 信道参数
    carrier_frequency_ghz: float = 3.5
    path_loss_exponent: float = 5.5        # η值论文未公开；scan_eta_flowmix 全局最优=5.65，取5.5
    path_loss_model: str = "paper_eta"     # paper_eta: FSPL参考增益 + 可配置距离指数
    sinr_threshold_db: float = -3.0        # γ_th = -3 dB
    shadowing_std_db: float = 0.0          # 论文未声明阴影衰落，默认关闭
    excess_loss_db: float = 0.0            # 论文未声明额外损耗，默认关闭

    # 设备参数
    transmit_power_dbm: float = 23.0       # 23 dBm
    coverage_radius_km: float = 1.0

    # TSN参数
    tsn_num_switches: int = 7
    tsn_queue_size: int = 3                # Q_size = 3
    tsn_slot_duration_us: float = 125.0
    tsn_processing_delay_per_hop: float = 0.12  # Per-hop processing delay in slot units (store-and-forward, 15us/hop)

    # 噪声参数
    noise_power_dbm: float = -132.0        # N0 = -132 dBm (Table III)
    noise_psd_dbm_hz: float = -174.0       # legacy PSD value, not used by default

    # ACK/NACK
    rtt_slots: int = 4                     # RTT = 4 (Fig. 3)
    gb_eligibility_model: str = "paper_algorithm"  # Algorithm 1 excludes RTT in deadline gate
    gb_retransmission_timing: str = "next_subframe"  # Paper text: retransmit failures from previous subframe
    gb_failure_filter: str = "collision_only"          # Algorithm 1: only collision-failed GF flows enter GB buffer (SINR failures excluded)
    gb_polling_ctus_per_reserved_slot: float = 1.0     # Effective polled CTUs per reserved slot (fractional = probabilistic rounding)
    ctu_allocation_mode: str = "mcg_only"              # "mcg_only": 64 CTUs across MCG slots only; "shared": 64 CTUs across MCG + reserved slots
    scg_effective_mcg_slots: int = 3                  # SCG single-grant effective repetitions after control overhead

    # Flow mix assumption for [emergency stop, closed-loop control, level alarm].
    # The paper states closed-loop control is the main aperiodic flow but does
    # not publish exact proportions, so keep the assumption explicit.
    flow_type_probabilities: Tuple[float, float, float] = (0.3, 0.6, 0.1)

    # 重复次数配置 (论文中CG的N_r_i)
    gf_repetitions: int = 1                # GF重复次数
    gb_repetitions: int = 1                # GB重复次数

    def __post_init__(self):
        """计算派生参数"""
        if len(self.flow_type_probabilities) != 3:
            raise ValueError("flow_type_probabilities must contain three entries")
        if any(p < 0 for p in self.flow_type_probabilities):
            raise ValueError("flow_type_probabilities cannot contain negative values")
        prob_sum = sum(self.flow_type_probabilities)
        if not np.isclose(prob_sum, 1.0):
            raise ValueError("flow_type_probabilities must sum to 1.0")

        # 时隙时长
        self.slot_duration_ms = self.subframe_duration_ms / self.slots_per_subframe
        self.slot_duration_us = self.slot_duration_ms * 1000

        # TTI时长 (mini-slot)
        self.tti_duration_ms = self.slot_duration_ms * self.mini_slot_symbols / self.symbols_per_slot

        # 载波波长
        c = 3e8  # 光速 m/s
        self.carrier_wavelength_m = c / (self.carrier_frequency_ghz * 1e9)

        # RB带宽 = 12子载波 × 60kHz = 720 kHz (修复问题2)
        self.rb_bandwidth_khz = self.num_subcarriers_per_rb * self.subcarrier_spacing_khz  # 720 kHz
        self.rb_bandwidth_hz = self.rb_bandwidth_khz * 1000  # 720000 Hz

        # 噪声功率: Table III gives N0 directly as -132 dBm.
        self.noise_power_mw = 10 ** (self.noise_power_dbm / 10)

        # 发送功率 (mW)
        self.transmit_power_mw = 10 ** (self.transmit_power_dbm / 10)

        # SINR阈值 (线性)
        self.sinr_threshold_linear = 10 ** (self.sinr_threshold_db / 10)

        # T_frame
        self.T_frame = self.slots_per_subframe
        self.T_CTU = self.mcg_ctu_slots


@dataclass
class Flow:
    """数据流"""
    flow_id: int
    device_id: int
    flow_type: FlowType
    generation_time: float          # 生成时间 (ms)
    deadline: float                 # 截止时间 (ms)
    deadline_slots: int             # 截止时间 (时隙数)
    path: List[int] = None          # TSN路径
    hop_count: int = 0
    is_received_at_bs: bool = False # 是否在BS成功接收
    is_received_at_dest: bool = False # 是否到达最终接收端
    aos: int = 0                    # 同步年龄
    assigned_cg: int = -1
    gf_success_repetition: int = 0  # GF在第几次重复成功
    gb_success_repetition: int = 0  # GB在第几次重复成功
    transmission_latency: float = 0.0


@dataclass
class Device:
    """设备"""
    device_id: int
    position: Tuple[float, float]
    distance_to_bs: float = 0.0
    path_loss_linear: float = 0.0   # 路径损耗 (线性值)


class ChannelModel:
    """信道模型"""

    def __init__(self, params: SystemParameters):
        self.params = params

    def calculate_path_loss(self, distance_km: float) -> float:
        """
        计算路径损耗 (公式7)
        论文Eq.(7)给出FSPL，Eq.(8)引入η，但仿真参数表未公开η数值。
        paper_eta保留历史复现约定：η=4时回到Eq.(7)的d^-2量级。
        阴影衰落和额外损耗是论文未说明的假设，默认关闭。
        返回线性值
        """
        d_m = max(distance_km * 1000, 1.0)  # km -> m, avoid singularity at BS
        wavelength = self.params.carrier_wavelength_m
        reference_gain = (wavelength / (4 * np.pi)) ** 2

        if self.params.path_loss_model == "paper_fspl":
            path_gain = reference_gain / (d_m ** 2)
        elif self.params.path_loss_model == "paper_eta":
            effective_exponent = self.params.path_loss_exponent / 2.0
            path_gain = reference_gain / (d_m ** effective_exponent)
        elif self.params.path_loss_model == "legacy_uma":
            path_gain = reference_gain / (d_m ** self.params.path_loss_exponent)
            if self.params.shadowing_std_db > 0:
                shadowing_db = np.random.normal(0, self.params.shadowing_std_db)
                path_gain *= 10 ** (shadowing_db / 10)
            if self.params.excess_loss_db > 0:
                path_gain *= 10 ** (-self.params.excess_loss_db / 10)
        else:
            raise ValueError(
                "path_loss_model must be 'paper_eta', 'paper_fspl', or 'legacy_uma'"
            )

        return path_gain

    def generate_channel_gain(self, size: int = 1) -> np.ndarray:
        """
        生成小尺度衰落 h_m,n ~ CN(0, 1)
        """
        return (np.random.randn(size) + 1j * np.random.randn(size)) / np.sqrt(2)

    def calculate_received_power(self, transmit_power_mw: float,
                                  path_loss_linear: float,
                                  channel_gain: complex) -> float:
        """
        计算接收功率 (公式8)
        P_m,n,i(k) = P × |h_m,n(k)|² × path_gain
        path_gain由calculate_path_loss给出；η是显式复现假设而非Table III公开值。
        """
        channel_gain_sq = np.abs(channel_gain) ** 2
        # 正确公式: P * |h|^2 * L_m
        received_power = transmit_power_mw * channel_gain_sq * path_loss_linear
        return received_power

    def calculate_sinr(self, signal_power: float,
                        interference_powers: List[float],
                        noise_power: float) -> float:
        """
        计算SINR (公式9)
        γ = P_signal / (B_RB × N_0 + Σ P_interference)
        """
        total_interference = sum(interference_powers)
        sinr = signal_power / (noise_power + total_interference)
        return sinr


class FrameStructure:
    """5G NR帧结构"""

    def __init__(self, params: SystemParameters):
        self.params = params

    def get_cg_configurations(self) -> List[Dict]:
        """
        获取4种CG配置 (Fig. 3)
        CG1: 起始偏移=0, 4个MCG CTU, 0个保留CTU
        CG2: 起始偏移=1, 3个MCG CTU, 1个保留CTU
        CG3: 起始偏移=2, 2个MCG CTU, 2个保留CTU
        CG4: 起始偏移=3, 1个MCG CTU, 3个保留CTU

        CTU分配模式:
        - "mcg_only": 64 CTU仅按MCG时隙比例分配 (Σ N_CTI_i = 64, Eq.16a)
          CG0=26, CG1=19, CG2=13, CG3=6; GB独立使用相同密度
        - "shared": 64 CTU按总时隙(MCG+reserved)比例分配
          每CG恰好4总槽 → ctu_count=16; 密度=4/slot, GF和GB均减少
        """
        configs = []
        mcg_slots = [self.params.mcg_ctu_slots - i for i in range(self.params.num_cgs)]
        total_mcg_slots = sum(mcg_slots)

        if self.params.ctu_allocation_mode == "shared":
            # 64 CTUs distributed across all time-domain slots (MCG + reserved)
            total_all_slots = sum(m + r for m, r in zip(mcg_slots, range(self.params.num_cgs)))
            ctu_counts = [
                max(1, round((mcg_slots[i] + i) / total_all_slots * self.params.total_ctus))
                for i in range(self.params.num_cgs)
            ]
            # Fix rounding drift
            drift = self.params.total_ctus - sum(ctu_counts)
            ctu_counts[0] += drift
        else:
            # Default: 64 CTUs across MCG slots only (Eq.16a)
            ctu_counts = [
                max(1, round(mcg_slots[i] / total_mcg_slots * self.params.total_ctus))
                for i in range(self.params.num_cgs)
            ]
            drift = self.params.total_ctus - sum(ctu_counts)
            ctu_counts[0] += drift

        for i in range(self.params.num_cgs):
            config = {
                'cg_id': i,
                'start_offset': i,
                'mcg_ctu_slots': mcg_slots[i],
                'ctu_count': ctu_counts[i],
                'reserved_ctu_slots': i,  # N_GB_i
                'max_repetitions': mcg_slots[i],
                'total_slot_count': mcg_slots[i] + (i if self.params.ctu_allocation_mode == "shared" else 0),
            }
            configs.append(config)
        return configs

    def assign_cg_to_flow(self, generation_slot_in_subframe: int) -> int:
        """Map flow generation slot to CG according to paper Fig. 3.

        Slots 0-2 use CG2/CG3/CG4 in the current subframe. Slot 3 maps to
        the CG1 window. Slots 4-7 are Case-1 arrivals and are postponed to CG1
        in the next subframe by the access framework.
        """
        if generation_slot_in_subframe == 0:
            return 1
        if generation_slot_in_subframe == 1:
            return 2
        if generation_slot_in_subframe == 2:
            return 3
        return 0


class SICDecoder:
    """
    SIC解码器 (修复问题3,4)
    仅对singleton CTU进行SIC解码
    考虑同一RB上其他CTU的干扰
    """

    def __init__(self, params: SystemParameters, channel_model: ChannelModel):
        self.params = params
        self.channel_model = channel_model

    def decode_rb_level(self, rb_id: int,
                         singleton_ctus: List[Dict],
                         collision_ctus: List[Dict]) -> Tuple[List[int], List[int]]:
        """
        RB级SIC解码 (公式9, Algorithm 2)

        论文Algorithm 2: singleton CTU按功率降序检查SINR，
        干扰包含未解码singleton CTU和所有collision CTU (公式9)。
        失败则break (后续更弱singleton也失败)。

        Collision CTU: 各自独立SIC解码 (原有逻辑)。

        参数:
            rb_id: RB索引
            singleton_ctus: [{ctu_id, device_id, received_power}, ...]
            collision_ctus: [{ctu_id, device_powers: [(device_id, power), ...]}, ...]

        返回:
            (成功解码的设备ID列表, 失败的设备ID列表)
        """
        decoded = []
        failed = []

        # 计算所有collision CTU的总功率 (作为singleton的干扰)
        collision_total_power = 0.0
        for ctu in collision_ctus:
            for _, power in ctu['device_powers']:
                collision_total_power += power

        # --- Algorithm 2: Singleton CTU SIC ---
        # 按接收功率降序排列
        sorted_singletons = sorted(singleton_ctus, key=lambda x: x['received_power'], reverse=True)
        singleton_total_power = sum(c['received_power'] for c in sorted_singletons)
        decoded_singleton_power = 0.0

        for ctu in sorted_singletons:
            power = ctu['received_power']
            # 公式(9): 干扰 = 未解码singleton功率 + 所有collision CTU功率
            undecoded_singleton_power = singleton_total_power - decoded_singleton_power - power
            interference = undecoded_singleton_power + collision_total_power
            sinr = self.channel_model.calculate_sinr(
                signal_power=power,
                interference_powers=[interference] if interference > 0 else [],
                noise_power=self.params.noise_power_mw
            )
            if sinr >= self.params.sinr_threshold_linear:
                decoded.append(ctu['device_id'])
                decoded_singleton_power += power
            else:
                # Algorithm 2: 失败后break，后续更弱singleton也失败
                failed.append(ctu['device_id'])
                break

        # break后剩余未处理singleton标记为failed
        decoded_set = set(decoded)
        for ctu in sorted_singletons:
            if ctu['device_id'] not in decoded_set and ctu['device_id'] not in set(failed):
                failed.append(ctu['device_id'])

        # Collision CTU SIC: attempt to decode strongest signal
        for ctu in collision_ctus:
            powers = ctu.get('device_powers', [])
            if not powers:
                continue
            # Sort by power descending
            sorted_powers = sorted(powers, key=lambda x: x[1], reverse=True)
            strongest_id, strongest_power = sorted_powers[0]
            # Interference = sum of all other signals in this collision CTU
            interference = sum(p for _, p in sorted_powers[1:])
            sinr = self.channel_model.calculate_sinr(
                signal_power=strongest_power,
                interference_powers=[interference] if interference > 0 else [],
                noise_power=self.params.noise_power_mw
            )
            if sinr >= self.params.sinr_threshold_linear:
                decoded.append(strongest_id)
                # Other devices in collision still fail
                for device_id, _ in sorted_powers[1:]:
                    failed.append(device_id)
            else:
                # All devices in collision fail
                for device_id, _ in sorted_powers:
                    failed.append(device_id)

        return decoded, failed


def create_system() -> Tuple[SystemParameters, ChannelModel, FrameStructure, SICDecoder]:
    """创建系统实例"""
    params = SystemParameters()
    channel_model = ChannelModel(params)
    frame_structure = FrameStructure(params)
    sic_decoder = SICDecoder(params, channel_model)
    return params, channel_model, frame_structure, sic_decoder


if __name__ == "__main__":
    params, channel_model, frame_structure, sic_decoder = create_system()

    print("=== 5G-TSN系统参数 (V3修复版) ===")
    print(f"子帧时隙数: {params.T_frame}")
    print(f"CTU时隙数: {params.T_CTU}")
    print(f"时隙时长: {params.slot_duration_us} μs")
    print(f"RB带宽: {params.rb_bandwidth_khz} kHz")
    print(f"噪声功率: {10*np.log10(params.noise_power_mw):.2f} dBm")
    print(f"SINR阈值: {params.sinr_threshold_db} dB")
    print(f"发送功率: {params.transmit_power_dbm} dBm")

    print("\n=== 路径损耗测试 ===")
    for d in [0.1, 0.5, 1.0]:
        pl = channel_model.calculate_path_loss(d)
        print(f"距离 {d} km: L_m = {pl:.2e} ({10*np.log10(pl):.2f} dB)")

    print("\n=== 接收功率测试 ===")
    for d in [0.1, 0.5, 1.0]:
        pl = channel_model.calculate_path_loss(d)
        h = channel_model.generate_channel_gain(1)[0]
        pr = channel_model.calculate_received_power(params.transmit_power_mw, pl, h)
        print(f"距离 {d} km: P_received = {pr:.4f} mW ({10*np.log10(pr):.2f} dBm)")

    print("\n=== CG配置 ===")
    cg_configs = frame_structure.get_cg_configurations()
    for config in cg_configs:
        print(f"CG{config['cg_id']}: 偏移={config['start_offset']}, "
              f"MCG CTU={config['mcg_ctu_slots']}, 保留CTU={config['reserved_ctu_slots']}")
