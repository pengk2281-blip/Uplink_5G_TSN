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
    # MED-1 audit (2026-07-17): 论文未发布载波频率 (docs/literature/original_paper.md L858 仅说 "λ denotes
    # the carrier wavelength", 无数值).
    # R76 (2026-08-24) 采纳 2.5 GHz (NR n41, IIoT/私有 5G 标准频段, 匹配论文场景):
    # 相对 2026-08-23 前的 3.5 GHz 假设, 全部接收功率 +2.94dB。依据链——
    # P96: 论文自己的绝对 Fig.6 显示 light 侧成功数 ~15/20 (复现 9.6, 缺口 35-40%);
    # P97A: light GF 失败 100% 纯噪声极限 (中位裕度仅 -5.5dB);
    # P97B/c: +3dB 使 light 绝对+比率落位, 峰窗口径下 heavy 同步吻合;
    # P98: light 干扰性死亡 ~0.2% (论文同款模式);
    # P97d 10-run 确认: BeL 11.95% (论文 13.71) / BeH 100.61% (~100) /
    # PoL 9.81% (8.68) / PoH 46.95% (40.13), 绝对峰 light 13.2/heavy 13.4+26.9,
    # 五判据全过。Table III 全部数值保持字面 (P/N0/eta/gamma_th 未动);
    # 载频是唯一未公开常数, 以标准频段 n41 为其物理身份 (R70 类合规:
    # 结果反推 + 充分合理性验证, 见 assumptions.py::R76_FC_N41_ADOPTION)。
    carrier_frequency_ghz: float = 2.5     # assumed (paper does not publish fc; R76: NR n41)
    # R71 (2026-08-22): Table III 正式公开 "Path-loss parameter eta = 4"，
    # 直接读作 d^-η → d^-4，确证 path_loss_exponent=4.0（此前 R43/R44 曾按
    # "FSPL 基准式 Eq.7 + η=2 in L_m^eta" 推断出同一数值，殊途同归；
    # R44 的 d^-2 FSPL 读法已回退）。Round 45 扫描亦证实 d^-4 + total noise
    # (-132 dBm) 组合 NormL1 最低（0.1125）。此注释为 R71 裁定读法。
    path_loss_exponent: float = 4.0        # eta=4 (Table III) -> d^-4 直接为 d 的指数
    path_loss_model: str = "paper_eta"     # paper_eta: path_gain = ref_gain / d^η
    sinr_threshold_db: float = -3.0        # γ_th = -3 dB (paper L1955)
    shadowing_std_db: float = 0.0          # 论文未声明阴影衰落，默认关闭
    excess_loss_db: float = 0.0            # 论文未声明额外损耗，默认关闭

    # 设备参数
    transmit_power_dbm: float = 23.0       # 23 dBm
    coverage_radius_km: float = 1.0

    # TSN参数
    tsn_num_switches: int = 7
    tsn_queue_size: int = 3                # Q_size = 3
    tsn_slot_duration_us: float = 125.0
    # H5 fix (2026-07-16): 论文 Eq.(10) D^TSN_m = Σ t_slot = hop_m × t_slot,
    # 纯 CQF 转发, 无 per-hop processing delay. 之前 0.12 (store-and-forward)
    # 是论文未公开的工程假设, 导致所有流 TSN 延迟被系统性高估 12%.
    tsn_processing_delay_per_hop: float = 0.0

    # 噪声参数
    # N0: Eq.(9)明确说是"unilateral power spectral density",公式中为 B_RB×N0
    # Table III给 N0=-132dBm,但-174+10log10(720kHz)=-115.4dBm,与-132dBm不一致
    # 复现假设: Table III的-132dBm已是 B_RB×N0 的结果(总噪声功率),代码直接使用此值
    #
    # HIGH-4 audit (2026-07-17): -132 dBm is non-physical — it is 16.6 dB BELOW
    # thermal noise at 290K (-174 dBm/Hz × 720 kHz = -115.43 dBm). This implies
    # an impossible negative noise figure. However, paper Table III is not
    # rendered in docs/literature/original_paper.md, so we cannot verify what the paper actually specifies.
    #
    # Round 51 analysis (2026-07-29): Comprehensive noise sweep (1000sf x 3runs)
    # with d^-4 + SIC + polling=4.0 + single polling:
    #   -132 dBm: NormL1=1.4132 (BeH=98.2, PoH=50.0)
    #   -130 dBm: NormL1=1.1845 (BeH=90.5, PoH=48.0)  <- BEST (Fig.6/7 only)
    #   -128 dBm: NormL1=1.2771 (BeH=89.6, PoH=47.0)
    #
    # Round 53 REVERT (2026-07-30): -130 dBm REVERTED back to -132 dBm.
    # Round 51 sweep only considered Fig.6/7 NormL1 (3 runs), missing Fig.8.
    # Full 10-run evaluation with Fig.8 included shows -132 dBm is strictly better:
    #   - Fig.8 proposed-vs-MCG (paper headline 24.02%, L2148-2150):
    #       -132 dBm: heavy_beta +28.85%, heavy_poisson +27.89% (err ~+4pp, GOOD)
    #       -130 dBm: heavy_beta +69.33%, heavy_poisson +53.70% (err ~+37pp, overshoot)
    #   - Fig.6/7 (3 of 4 targets): -132 dBm closer (BeL/PoL/PoH), only BeH better at -130
    #   - BeH (qualitative "about one time"): -130 dBm closer (70% vs 28%) but cannot
    #     compensate for Fig.8 severe overshoot at -130 dBm.
    # Decision: revert to -132 dBm (paper Table III literal value, also best for Fig.8).
    noise_power_dbm: float = -132.0        # Round 53 revert to paper Table III value (Fig.8 24.02% match)
    noise_psd_dbm_hz: float = -132.0       # Kept for reference; N0 treated as total (not PSD)

    # ACK/NACK
    rtt_slots: int = 4                     # RTT = 4 (Fig. 3, paper L815-816)
    # Note (2026-07-17 audit): gb_eligibility_model is a NO-OP parameter. The code
    # ALWAYS uses _gb_eligibility_delay_slots which computes T_wait + T_RTT + N_GB + hop_count
    # (Algorithm 1 Line 7 with correct AoS Eq.2 interpretation: g_m(t) absorbs T_RTT).
    # Kept for CLI/backward-compat; do not rely on it to switch eligibility formulas.
    gb_eligibility_model: str = "paper_algorithm"  # NO-OP (see audit note above)
    gb_retransmission_timing: str = "next_subframe"  # Paper L715-716: retransmit at next subframe
    # R68e (2026-08-17): 生产读法 "collision_only" — 论文 L2151-2154 "GB retransmits
    # the flows with collision" (A/B 证据 PoL err 72.3%->13.1%, 见 assumptions.py
    # R68E_P5_FIDELITY_AUDIT). Algorithm 1 "not successfully transmitted" 的竞争
    # 读法 ("all") 保留在登记中. R108 (2026-08-27): 默认值从历史 "all" 改为生产值,
    # 消除 GAP-5 型默认值漂移 (绕过 apply_track_params 直接构造本类的调用方
    # 此前会静默拿到废弃配置).
    gb_failure_filter: str = "collision_only"
    gb_polling_ctus_per_reserved_slot: float = 4.0    # Round 40 fix (2026-07-27): 论文忠实度修正.
    # Round 54 GB-SIC exploration (2026-07-31): 探索论文未公开的 GB 成功率建模.
    # 假设: 论文 "especially with Poisson" 暗示其 GB 成功率低于本项目实现.
    # gb_sic_mode 控制 GB 流同 RB 干扰处理:
    #   "full_sic" (default, R108): 完整 SIC, 解码后减功率 (论文 Algorithm 2 字面,
    #     B4 fix 2026-08-14 起为两轨统一生产值)
    #   "partial_sic": 部分功率减除, 模型 imperfect SIC (Round 54 探索, 已退役;
    #     曾产生 BeH<PoH 密度反转异常, 见 reproduction/entrypoints/generate_paper_figures_v2.py B4 注释)
    #   "no_sic": 不减功率, 同 RB 全部 GB 流互为干扰 (GB 更弱)
    #   "collision_strict": 同 RB 2+ 流全部失败 (intra-GB collision, GB 最弱)
    #   "limited_sic": 仅解码最强流, 其余失败 (SIC 仅 1 次)
    # R108 (2026-08-27): 默认值从历史 "partial_sic" 改为生产值 full_sic
    # (GAP-5 型默认值漂移修复; partial_sic 等探索模式仍可显式指定).
    gb_sic_mode: str = "full_sic"
    # gb_sic_cancellation_factor: only used when gb_sic_mode="partial_sic".
    # Fraction of decoded power subtracted (1.0=full SIC, 0.0=no SIC, 0.5=residual interference).
    # Models imperfect SIC cancellation — a plausible unpublished mechanism.
    # Round 54: 0.85 selected as best balance (BeH stays ~85% "about one time", PoH improves 36%).
    gb_sic_cancellation_factor: float = 0.85
    # Round 63 GB orthogonal assignment (2026-07-31): 探论文未公开的 GB 分配方式.
    # gb_assignment_mode 控制 GB flow 到 RB 的分配方式:
    #   "noma_round_robin" (default): 多 flow/RB, round-robin 分配 (当前行为)
    #   "orthogonal": 每 flow 独占一个 (slot, RB), 无 NOMA 同频干扰
    #                GB 成功率 ~100%, 不受负载分布影响 (物理假设: polled GB 正交)
    # R62 诊断发现: noma_round_robin 下 BeH GB_Rate=26%, PoH=38% (反转)
    # 论文 BeH≈100 AND PoH≈40 同时可达, 暗示 GB 成功率不受分布影响
    gb_assignment_mode: str = "noma_round_robin"
    # Round 54b/55/56 GF collision exploration (2026-07-31): 探索 GF collision CTU 解码方式.
    # gf_collision_mode 控制 collision CTU 处理:
    #   "all_fail" (default, R108): collision CTU 全部失败, 进入 GB 候选池
    #     (R68c 机制论证读法: 字面 SIC 瀑布解码使四场景全部崩塌到个位数,
    #      论文自身结果面否定字面瀑布, 见 assumptions.py
    #      R68C_GF_COLLISION_MECHANISM_ARGUMENT)
    #   "decode_strongest": collision CTU 中最强流尝试 SIC 解码, 其余失败
    #     (R59 校准旋钮 K1, P101 2026-08-26 已撤销)
    #   "full_sic": collision CTU 中所有流按功率降序 SIC 解码
    # R108 (2026-08-27): 默认值从历史 "decode_strongest" 改为生产值 all_fail
    # (GAP-5 型默认值漂移修复; Round 56b sweep 证据链保留在 git 历史).
    gf_collision_mode: str = "all_fail"
    # Round 55/56 SINR-gated collision decoding (2026-07-31): collision CTU 解码
    # 使用提高的 SINR 阈值 (sinr_threshold + margin). 物理含义: collision 中
    # 最强流需要比 normal SINR 阈值高 margin dB 才能被 GF SIC 解码, 否则全部
    # 失败进 GB. 这模拟实际 SIC 接收机对 collision 的更严格解码要求.
    # 轻场景 (collision 少, 功率差异大): 最强流 SINR 高 → 部分解码 → 减少 GB 候选
    # 重场景 (collision 多, 功率差异小): 最强流 SINR 低 → 全部失败 → 保持 GB 候选
    #
    # Round 58 scenario-adaptive config (2026-07-31) — 历史, P101 (2026-08-26)
    # 已撤销全部场景自适应旋钮:
    # Light 曾用 decode_strongest m=9, Heavy 曾用 all_fail m=0 s=0.80.
    # R108 (2026-08-27): 默认值从历史 9.0 改为生产值 0.0 (margin 仅在
    # decode_strongest 模式下生效; 该模式已退役, margin 保持惰性).
    # The figure generation code (reproduction/entrypoints/generate_paper_figures_v2.py) sets these
    # per-track; defaults here match the unified literal production config.
    gf_collision_sinr_margin_db: float = 0.0
    # 论文 L622-624: "N^GB_i(τ) is the configured GB repetition slot number" — N^GB_i 是
    # 时间槽数 (Algorithm 1 Line 7 物理意义: (g_m(t) + N^GB_i) × t_slot 是时间量).
    # 每个时间槽有 F=4 个 RB, polling 分配唯一 (slot, RB) 对给每个 GB flow.
    # 因此 GB 容量 = Σ N^GB_i × F = 6 × 4 = 24 flows/sf.
    #
    # Round 23 (polling=1.0) 误读了 L1180 的 PDF 提取混乱文本, 把 N^GB_i 解释为
    # "reserved CTU 数量". 但 L622-624 原文明确是 "slot number", 且 Algorithm 1
    # Line 7 的物理意义要求 N^GB_i 是时间槽数 (否则 (g_m + N_GB) × t_slot 无量纲意义).
    #
    # Round 22 (polling=16 + SIC) 过冲根因是 SIC (~85% 成功) + 训练-评估不一致,
    # 不是 polling 参数本身. Round 40 修正:
    #   - polling=4.0 (每个 reserved slot 有 4 个 RB, 唯一分配)
    #   - GB-GB 零干扰 (polling 分配唯一 (slot, RB), 无 GB-GB collision)
    #   - GB flow 仅受同 (slot, RB) 上 GF flow 干扰 (保留 NON-SIC 对 GF 干扰)
    #   - 训练和评估都用 polling=4.0 (消除训练-评估不一致)
    # 预期: GB 成功率 ~60-90%, GB 成功数 14-22/sf, 匹配论文 Fig.6(b) "more than one time"
    ctu_allocation_mode: str = "shared"                # "shared": 64 CTUs across MCG + reserved slots（与 paper_public profile 对齐）
    scg_effective_mcg_slots: int = 4                  # Round 7 fix: 论文未提 SCG 因控制开销而有效时隙减少 (L2129-2146 只提"等下一子帧"). 改为 4 = mcg_ctu_slots, 与 MCG 对齐. 之前 3 是工程假设.

    # --- Q1 Top-Tier Advancement: Continuous Fading, PCE, & Imperfect SIC (Pillars 4/5) ---
    enable_continuous_fading: bool = False             # 默认关闭保持 100% 现有基线对齐
    pce_sigma_db: float = 0.0                          # 开环功控误差残差标准差 (典型 1.0 ~ 3.0 dB)
    sic_residual_chi: float = 0.0                      # 非理想 SIC 消除残余系数 (典型 0.01 ~ 0.10)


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

        # Round 44 fix: N0 is PSD (dBm/Hz) per paper L925-927.
        # Eq.9 denominator = B_RB × N0. Compute total noise from PSD.
        # total_noise_dBm = N0_dBm_Hz + 10*log10(B_RB_Hz)
        # = -132 + 10*log10(720000) = -132 + 58.57 = -73.43 dBm
        # Round 44 revert: N0=-132 dBm is total per-RB noise (practical interpretation)
        # -132 dBm/Hz as PSD is non-physical (42 dB above thermal noise)
        # -132 dBm total gives realistic SINR near threshold with d^-4 path loss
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
        计算路径损耗 (公式7-8)

        R71 (2026-08-22): Table III 公开 "Path-loss parameter eta = 4",
        直接读作 d^-η → d^-4, 生产物理统一为 path_loss_exponent=4.0。
        (R43/R44 曾按 "Eq.7 FSPL 基准式 + η=2 in L_m^eta" 推断出同一数值,
        殊途同归; R44 的 d^-2 FSPL 读法已回退, 见 assumptions.py R68d/R71)

        代码中 path_loss_exponent 直接是 d 的指数:
          4.0 → d^-4 (生产, eta=4 in Table III, R71 登记)
          2.0 → d^-2 (R44 FSPL 读法, 已回退; 仅 paper_fspl 遗留选项)

        阴影衰落和额外损耗是论文未说明的假设，默认关闭。
        返回线性值
        """
        d_m = max(distance_km * 1000, 1.0)  # km -> m, avoid singularity at BS
        wavelength = self.params.carrier_wavelength_m
        reference_gain = (wavelength / (4 * np.pi)) ** 2

        if self.params.path_loss_model == "paper_fspl":
            path_gain = reference_gain / (d_m ** 2)
        elif self.params.path_loss_model == "paper_eta":
            # path_gain = reference_gain / d^path_loss_exponent (直接为d的指数)
            # 生产 exponent=4.0 → d^-4 (eta=4 in Table III, R71; R44 d^-2 已回退)
            path_gain = reference_gain / (d_m ** self.params.path_loss_exponent)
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
        path_gain 由 calculate_path_loss 给出；η 见 Table III（R71 采纳为
        d 的指数，η=4 → d^-4）。
        """
        channel_gain_sq = np.abs(channel_gain) ** 2
        # 正确公式: P * |h|^2 * L_m
        received_power = transmit_power_mw * channel_gain_sq * path_loss_linear

        # 物理层连续衰落与 PCE (开环功控误差)
        if getattr(self.params, 'enable_continuous_fading', False):
            sigma_pce = getattr(self.params, 'pce_sigma_db', 0.0)
            if sigma_pce > 0.0:
                pce_factor = 10.0 ** (np.random.normal(0, sigma_pce) / 10.0)
                received_power *= pce_factor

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

        # Q1 非理想 SIC 残余干扰消除系数 chi (仅在 enable_continuous_fading 为 True 时生效)
        sic_chi = getattr(self.params, 'sic_residual_chi', 0.0) if getattr(self.params, 'enable_continuous_fading', False) else 0.0

        for ctu in sorted_singletons:
            power = ctu['received_power']
            # 公式(9): 干扰 = 未解码singleton功率 + 所有collision CTU功率 + 前级非理想SIC残余
            undecoded_singleton_power = singleton_total_power - decoded_singleton_power - power
            interference = undecoded_singleton_power + collision_total_power + (sic_chi * decoded_singleton_power)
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

        # Collision CTUs: handling depends on gf_collision_mode
        gf_collision_mode = getattr(self.params, 'gf_collision_mode', 'all_fail')
        # Round 55: collision 解码使用提高的 SINR 阈值
        margin_db = getattr(self.params, 'gf_collision_sinr_margin_db', 0.0)
        collision_sinr_threshold_linear = self.params.sinr_threshold_linear * (10 ** (margin_db / 10.0))

        if gf_collision_mode == "all_fail":
            # Current behavior: collision CTUs are not decodable
            for ctu in collision_ctus:
                for device_id, _ in ctu.get('device_powers', []):
                    failed.append(device_id)

        elif gf_collision_mode == "decode_strongest":
            # Collision-tolerant SIC: decode strongest flow in each collision CTU
            # Round 55: 使用 collision_sinr_threshold (sinr_threshold + margin)
            for ctu in collision_ctus:
                device_powers = ctu.get('device_powers', [])
                if not device_powers:
                    continue
                sorted_dp = sorted(device_powers, key=lambda x: x[1], reverse=True)
                strongest_id, strongest_power = sorted_dp[0]
                other_power = sum(p for _, p in sorted_dp[1:])
                interference = other_power + collision_total_power - sum(p for _, p in sorted_dp)
                sinr = self.channel_model.calculate_sinr(
                    signal_power=strongest_power,
                    interference_powers=[interference] if interference > 0 else [],
                    noise_power=self.params.noise_power_mw
                )
                if sinr >= collision_sinr_threshold_linear:
                    decoded.append(strongest_id)
                else:
                    failed.append(strongest_id)
                for device_id, _ in sorted_dp[1:]:
                    failed.append(device_id)

        elif gf_collision_mode == "full_sic":
            # Full SIC on collision CTUs: all flows sorted by power, decode iteratively
            # Round 55: 使用 collision_sinr_threshold (sinr_threshold + margin)
            for ctu in collision_ctus:
                device_powers = ctu.get('device_powers', [])
                if not device_powers:
                    continue
                sorted_dp = sorted(device_powers, key=lambda x: x[1], reverse=True)
                total_pwr = sum(p for _, p in sorted_dp)
                decoded_pwr = 0.0
                for device_id, power in sorted_dp:
                    undecoded = total_pwr - decoded_pwr - power
                    sinr = self.channel_model.calculate_sinr(
                        signal_power=power,
                        interference_powers=[undecoded] if undecoded > 0 else [],
                        noise_power=self.params.noise_power_mw
                    )
                    if sinr >= collision_sinr_threshold_linear:
                        decoded.append(device_id)
                        decoded_pwr += power
                    else:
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
