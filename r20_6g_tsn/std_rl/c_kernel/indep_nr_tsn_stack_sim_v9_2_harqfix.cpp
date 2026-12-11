/*
 * Standalone Compiled C++17 3GPP NR MAC / 8-HARQ / 5-Bit Short-BSR + IEEE 802.1Qbv Protocol-Stack Simulator (`v8`)
 * (`indep_nr_tsn_stack_sim_v8.cpp`).
 *
 * Key `v8` Capabilities & Cross-Stack Alignment Fixes:
 *   1. Native support for `PredVQ-RL` (`predvq_v8_mlp`, 246p, 0.00% rule override, parametric multi-attempt
 *      HARQ survival + risk-conditioned `s`), `LinearIdxV8` (`linear_idx_v8`, 44p multi-scale CEM),
 *      `HardPLC+PredVQ-RL` (`hard_plc_predvq_v8`), `CausalExact1Batch_BnB_v2` (`causal_exact_1batch_bnb`),
 *      plus all `v7.4` baselines (`lgqp_qmix_2tier`, `fixed_plc_pure_vqdpp`, `cg_type1_pf`, `becker2025_hybrid_cg`,
 *      `lyapppo_single_adapt`, `gate_edf_dyn_heur`, `oarc_v5_mlp`, `deep_mlp`, `linear_idx_oarc_v5`).
 *   2. Exact `ue_nack_ewma = 0.10` initialization matching `CrossLayerCausalFrontendV45.reset()` (fixing the
 *      `v7.4` `0.0` optimistic prior that delayed early-NACK link adaptation in C++17).
 *   3. Unambiguous 1-to-1 matched regime definitions:
 *      - `cpp_16ue_nom` (`16 UE, 51 PRB, G_s=2, G_b=4`)
 *      - `cpp_16ue_olla_shk` (`16 UE, -1.0 dB, slow OLLA +2.5 dB init bias`)
 *      - `cpp_16ue_bler20_imp` (`16 UE, exogenous 20% broadband impulse erasures`)
 *      - `cpp_16ue_eesm_bler20` (`16 UE, -3.0 dB 6-subband EESM + 1.2 dB OLLA bias`)
 *      - `cpp_16ue_plc_heavy` (`16 UE: 6 CPT + 4 PVI + 6 AET, 51 PRB, G_s=2, G_b=4`)
 *      - `cpp_32ue_tight6` (`32 UE, 106 PRB, G_s=4, G_b=6` — exact match to Python `congested_32ue`)
 *      - `cpp_32ue_abundant8` (`32 UE, 106 PRB, G_s=4, G_b=8` — exact match to Python `scale_32ue`)
 *   4. Built-in `--verify-parity <in.json> <out.json>` snapshot verifier (`0` mismatches across all policy families)
 *      AND `--sync-seed-offset` / synchronized-realization variance decomposition mode.
 */

#include <algorithm>
#include <chrono>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace nr_tsn_v91 {

static constexpr int64_t US = 1000LL;
static constexpr int64_t MS = 1000000LL;
static constexpr int64_t PERIOD_NS = 5 * MS;
static constexpr int64_t SLOT_NS = 500 * US;
static constexpr int64_t DECISION_OFFSET_NS = 500 * US;
static constexpr int64_t SLOT_OFF_U0_NS = 4000 * US;
static constexpr int64_t SLOT_OFF_U1_NS = 4500 * US;
static constexpr int64_t DECODE_FWD_NS = 500 * US;
static constexpr int32_t UDP_IPV4_BYTES = 28;
static constexpr int32_t TB_HEAD_BYTES = 16;
static constexpr int32_t MTU_PAYLOAD_BYTES = 1472;
static constexpr int32_t MAX_HARQ_PROCS = 8;
static constexpr int32_t MAX_HARQ_TX = 4;

/* 1. Independent SplitMix64 Deterministic PRNG */
static inline uint64_t splitmix64_mix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline double prng_u01(uint64_t domain, int32_t ep, uint64_t tag, int32_t a, int32_t b = 0, int32_t c = 0) {
    uint64_t h = splitmix64_mix(domain ^ ((uint64_t)(uint32_t)ep * 0xd6e8feb86659fd93ULL));
    h = splitmix64_mix(h ^ tag);
    h = splitmix64_mix(h ^ (uint64_t)(uint32_t)a);
    h = splitmix64_mix(h ^ (((uint64_t)(uint32_t)b << 32) | (uint64_t)(uint32_t)c));
    return ((double)(h >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

static inline double prng_normal(uint64_t domain, int32_t ep, uint64_t tag, int32_t a, int32_t b = 0, int32_t c = 0) {
    double u1 = prng_u01(domain, ep, tag ^ 0x1111ULL, a, b, c);
    double u2 = prng_u01(domain, ep, tag ^ 0x2222ULL, a, b, c);
    if (u1 < 1e-15) u1 = 1e-15;
    return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2);
}

static inline double py_round2_from_ns(int64_t rem_ns) {
    int64_t q = rem_ns / 10000LL;
    int64_t r = rem_ns % 10000LL;
    if (r > 5000LL || (r == 5000LL && (q & 1LL) != 0LL)) q += 1LL;
    else if (r < -5000LL || (r == -5000LL && (q & 1LL) != 0LL)) q -= 1LL;
    return (double)q / 100.0;
}

/* 2. 3GPP TS 38.321 Table 6.1.3.1-1 5-bit Short BSR Buffer Size Levels */
static constexpr std::array<int32_t, 32> BSR_SHORT_HI = {
    0, 10, 14, 20, 28, 38, 53, 74, 102, 142, 198, 276, 384, 535, 745, 1038,
    1446, 2014, 2806, 3909, 5446, 7587, 10570, 14726, 20516, 28581, 39818,
    55474, 77284, 107669, 150000, 200000
};

static inline int32_t encode_3gpp_short_bsr(int32_t bytes) {
    if (bytes <= 0) return 0;
    for (int32_t idx = 1; idx < 31; ++idx) {
        if (bytes <= BSR_SHORT_HI[idx]) return idx;
    }
    return 31;
}

static inline void decode_3gpp_short_bsr(int32_t idx, int32_t &lo_b, int32_t &hi_b) {
    if (idx <= 0) { lo_b = 0; hi_b = 0; return; }
    if (idx >= 31) { lo_b = BSR_SHORT_HI[30] + 1; hi_b = BSR_SHORT_HI[31]; return; }
    lo_b = BSR_SHORT_HI[idx - 1] + 1;
    hi_b = BSR_SHORT_HI[idx];
}

/* 3. 3GPP TS 38.214 Table 5.1.3.1-1 & §5.1.3.2 TBS Calculation */
struct McsEntry {
    int32_t qm;
    double r_1024;
    double thresh_db;
};

static constexpr std::array<McsEntry, 21> NR_MCS_TAB1 = {{
    {2, 120.0, -6.2}, {2, 157.0, -4.7}, {2, 193.0, -3.4}, {2, 251.0, -2.0}, {2, 308.0, -0.8},
    {2, 379.0,  0.5}, {2, 449.0,  1.7}, {2, 526.0,  2.9}, {2, 602.0,  4.1}, {2, 679.0,  5.3},
    {4, 340.0,  6.2}, {4, 378.0,  7.1}, {4, 434.0,  8.2}, {4, 490.0,  9.3}, {4, 553.0, 10.5},
    {4, 616.0, 11.7}, {4, 658.0, 12.6}, {6, 438.0, 13.8}, {6, 466.0, 14.7}, {6, 517.0, 15.9},
    {6, 567.0, 17.1}
}};

static constexpr std::array<int32_t, 93> TS38214_TBS_SMALL = {
    24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128, 136, 144, 152, 160, 168, 176,
    184, 192, 208, 224, 240, 256, 272, 288, 304, 320, 336, 352, 368, 384, 408, 432, 456, 480,
    504, 528, 552, 576, 608, 640, 672, 704, 736, 768, 808, 848, 888, 928, 984, 1032, 1064,
    1128, 1160, 1192, 1224, 1256, 1288, 1320, 1352, 1416, 1480, 1544, 1608, 1672, 1736, 1800,
    1864, 1928, 2024, 2088, 2152, 2216, 2280, 2408, 2472, 2536, 2600, 2664, 2728, 2792, 2856,
    2976, 3104, 3240, 3368, 3496, 3624, 3752, 3824
};

static int32_t compute_ts38214_net_ip_bytes(int32_t mcs, int32_t n_prb) {
    if (n_prb <= 0) return 0;
    const McsEntry &me = NR_MCS_TAB1[std::clamp(mcs, 0, 20)];
    int32_t n_re_per_prb = 126;
    double n_info = (double)(n_re_per_prb * n_prb * me.qm) * (me.r_1024 / 1024.0);
    int32_t tbs_bits = 24;
    if (n_info <= 3824.0) {
        int32_t n_exp = std::max(3, (int32_t)std::floor(std::log2(std::max(24.0, n_info))) - 6);
        int32_t step = 1 << n_exp;
        int32_t n_q = std::max(24, step * ((int32_t)std::floor(n_info) / step));
        for (int32_t cand : TS38214_TBS_SMALL) {
            if (cand >= n_q) { tbs_bits = cand; break; }
        }
    } else {
        int32_t n_exp = (int32_t)std::floor(std::log2(n_info - 24.0)) - 5;
        int32_t step = 1 << std::max(0, n_exp);
        int32_t n_q = std::max(3840, step * (int32_t)std::llround((n_info - 24.0) / (double)step));
        double r = me.r_1024 / 1024.0;
        if (r <= 0.25) {
            int32_t c_blk = (n_q + 24 + 3815) / 3816;
            tbs_bits = 8 * c_blk * ((n_q + 24 + 8 * c_blk - 1) / (8 * c_blk)) - 24;
        } else if (n_q > 8424) {
            int32_t c_blk = (n_q + 24 + 8423) / 8424;
            tbs_bits = 8 * c_blk * ((n_q + 24 + 8 * c_blk - 1) / (8 * c_blk)) - 24;
        } else {
            tbs_bits = 8 * ((n_q + 24 + 7) / 8) - 24;
        }
    }
    int32_t net_b = (tbs_bits / 8) - TB_HEAD_BYTES;
    return (net_b > 0) ? net_b : 0;
}

static inline int32_t wtab_min_width(const int32_t *wt, int32_t target_b, int32_t max_w) {
    if (max_w <= 0) return 0;
    if (target_b <= 0) return 1;
    int32_t lo = 1, hi = max_w;
    while (lo < hi) {
        int32_t mid = (lo + hi) >> 1;
        if (wt[mid] >= target_b) hi = mid;
        else lo = mid + 1;
    }
    int32_t cap = wt[lo];
    while (lo > 1 && wt[lo - 1] == cap) --lo;
    return lo;
}

/* 4. Scenario & Cell Specification */
struct SimRegimeSpec {
    std::string name;
    int32_t num_ues = 16;
    int32_t prbs_per_slot = 51;
    int32_t max_grants_slot = 2;
    int32_t max_grants_batch = 4;
    int32_t min_mcs = 0;
    int32_t max_mcs = 16;
    double sinr_offset_db = 0.0;
    double target_bler = 0.10;
    double olla_step_down_db = 0.45;
    double olla_init_bias_db = 0.0;
    double impulse_bler_floor = 0.0;
    double base_mean_sinr_db = 8.80; /* 8.80 matches Python IndepEESM 1-to-1 */
    bool force_raw_unshielded = false;
    bool is_exogenous_impulse = false;
    int32_t plc_count_override = -1; /* > 0 overrides n_plc (e.g., 6 for PLC-Heavy) */
};

struct UeClassInfo {
    int32_t cls_code; /* 0 = motion_plc, 1 = vision_sensor, 2 = async_event */
    bool is_periodic;
    bool is_protected;
    int64_t period_ns;
    int64_t nom_dl_ns;
    int32_t nom_app_b;
    int32_t nom_ip_b;
    double sla_target;
};

static UeClassInfo get_ue_class_info(int32_t ue, int32_t num_ues, int32_t plc_override = -1) {
    int32_t n_plc = (plc_override > 0) ? plc_override : (num_ues / 4);
    int32_t n_vis = num_ues / 4;
    if (ue < n_plc) return {0, true, true, 20 * MS, 15 * MS, 100, 128, 0.98};
    if (ue < n_plc + n_vis) return {1, true, true, 40 * MS, 30 * MS, 1000, 1028, 0.90};
    return {2, false, false, 35 * MS, 15 * MS, 400, 428, 0.0};
}

struct AppMsg {
    int32_t msg_id, ue, cls_code, seq_in_ue;
    int64_t born_ns, due_ns;
    int32_t app_bytes, radio_bytes, num_pkts, rem_to_pull, acked_bytes, egress_pkts_done;
    int64_t egress_done_ns;
};

struct HarqSeg { int32_t msg_idx, bytes; };

struct HarqProc {
    bool awaiting_retx = false;
    int32_t attempt = 0;
    int64_t ready_retx_ns = 0;
    std::vector<HarqSeg> segs;
    int32_t payload_bytes() const {
        int32_t s = 0;
        for (const auto &sg : segs) s += sg.bytes;
        return s;
    }
};

struct PendingCtrlEvent {
    int64_t pub_ns;
    int32_t kind; /* 0 = SR, 1 = ACK+BSR, 2 = NACK, 3 = NWTT_EGRESS */
    int32_t ue;
    int64_t sample_ns;
    int32_t serial, bsr_idx, bytes_val, seq_in_ue, num_pkts;
    int64_t due_ns;
};

struct TasFrame { int32_t msg_idx, wire_bytes; int64_t ready_ns; };

/* Optional Synchronized-Realization Input from Python (for Mechanical vs PRNG Variance Decomposition) */
struct SyncEpisodeInput {
    int32_t ep_id = 0;
    std::vector<double> mean_sinr_db;
    std::vector<std::vector<std::array<double, 6>>> subband_sinr_db;
    std::vector<std::vector<double>> cqi_obs_db;
    struct RawArrival { int64_t born_ns, due_ns; int32_t ue, cls_code, seq, app_b; };
    std::vector<RawArrival> arrivals;
    /* Keyed uniform draw table: crc_draws[batch * num_ues * 8 + pos * num_ues * 4 + ue * 4 + (attempt-1)] */
    std::vector<double> crc_draws;
};

/* 5. Independent 6-Subband EESM + LDPC BG2 + Optional Exogenous Impulse Channel */
class IndepCppSubbandChannel {
public:
    int32_t num_ues = 16, total_batches = 1020, prbs_per_slot = 51, min_mcs = 0, max_mcs = 16;
    double temporal_rho = 0.85, olla_step_down = 0.45, olla_step_up = 0.05, impulse_bler_floor = 0.0;
    bool is_exogenous_impulse = false;
    const SyncEpisodeInput *sync_in = nullptr;
    std::array<std::array<int32_t, 129>, 21> wtab{};
    std::vector<double> mean_sinr_db, delta_olla, la_off_db;
    std::vector<int32_t> la_floor_mcs;
    std::vector<std::vector<std::array<double, 6>>> subband_sinr_db;
    std::vector<std::vector<double>> cqi_obs_db;

    struct PendingOlla { int64_t fb_pub_ns; int32_t ue; bool ok; bool la_active; };
    std::vector<PendingOlla> pending_olla;
    int64_t flushed_cut_ns = -1;
    int32_t init_tx_cnt = 0, init_nack_cnt = 0, pre_la_init_nack_cnt = 0;

    void init(int32_t ep, const SimRegimeSpec &rg, int32_t tot_b, const SyncEpisodeInput *sync_ep = nullptr) {
        num_ues = rg.num_ues;
        total_batches = tot_b;
        prbs_per_slot = rg.prbs_per_slot;
        min_mcs = rg.min_mcs;
        max_mcs = rg.max_mcs;
        olla_step_down = rg.olla_step_down_db;
        olla_step_up = olla_step_down * (rg.target_bler / std::max(1e-6, 1.0 - rg.target_bler));
        impulse_bler_floor = rg.impulse_bler_floor;
        is_exogenous_impulse = rg.is_exogenous_impulse;
        sync_in = sync_ep;
        flushed_cut_ns = -1;
        init_tx_cnt = 0;
        init_nack_cnt = 0;
        pre_la_init_nack_cnt = 0;
        pending_olla.clear();

        for (int32_t m = 0; m <= 20; ++m) {
            wtab[m][0] = 0;
            for (int32_t w = 1; w <= prbs_per_slot; ++w) wtab[m][w] = compute_ts38214_net_ip_bytes(m, w);
        }

        delta_olla.assign(num_ues, rg.olla_init_bias_db);
        la_off_db.assign(num_ues, 0.0);
        la_floor_mcs.assign(num_ues, min_mcs);

        if (sync_ep != nullptr && (int32_t)sync_ep->mean_sinr_db.size() == num_ues) {
            mean_sinr_db = sync_ep->mean_sinr_db;
            subband_sinr_db = sync_ep->subband_sinr_db;
            cqi_obs_db = sync_ep->cqi_obs_db;
            return;
        }

        mean_sinr_db.assign(num_ues, 0.0);
        subband_sinr_db.assign(num_ues, std::vector<std::array<double, 6>>(tot_b + 3));
        cqi_obs_db.assign(num_ues, std::vector<double>(tot_b + 3, 0.0));

        const double rho_sh = 0.92;
        const double inno_sh = std::sqrt(1.0 - rho_sh * rho_sh);
        const double inno_t = std::sqrt(1.0 - temporal_rho * temporal_rho);
        const double mp_norm = 1.0 / std::sqrt(0.72 * 0.72 + 0.48 * 0.48 + 0.50 * 0.50);
        auto inf_pl = [](double d_m) {
            return 31.84 + 21.50 * std::log10(std::max(1.0, d_m)) + 19.0 * std::log10(4.0);
        };
        const double pl_ref = inf_pl(40.0);

        for (int32_t u = 0; u < num_ues; ++u) {
            double d_m = 20.0 + 48.0 * prng_u01(0xC0FFEE12ULL, ep, 0xD157ULL, u);
            double m_db = rg.base_mean_sinr_db - 0.55 * (inf_pl(d_m) - pl_ref) + rg.sinr_offset_db;
            mean_sinr_db[u] = m_db;
            double z_sh = prng_normal(0xC0FFEE12ULL, ep, 0x5A00ULL, u);
            std::array<double, 6> z_sb{};
            for (int32_t k = 0; k < 6; ++k) z_sb[k] = prng_normal(0xC0FFEE12ULL, ep, 0x5B00ULL, u, k);
            for (int32_t b = 0; b < tot_b + 3; ++b) {
                std::array<double, 6> sb{};
                for (int32_t k = 0; k < 6; ++k) {
                    double cz = mp_norm * (0.72 * z_sb[k] + 0.48 * z_sb[(k + 5) % 6] + 0.50 * z_sb[(k + 1) % 6]);
                    sb[k] = m_db + 3.1 * z_sh + 2.9 * cz;
                }
                subband_sinr_db[u][b] = sb;
                std::array<int32_t, 6> eq_w = {9, 9, 8, 9, 8, 8};
                double w_eff = eesm_eff_db(sb, eq_w, 4.35);
                double raw_cqi = w_eff + 1.0 * prng_normal(0xC0FFEE12ULL, ep, 0xCC11ULL, u, b);
                int32_t q_idx = std::clamp((int32_t)std::llround((raw_cqi + 6.0) / 1.5), 0, 15);
                cqi_obs_db[u][b] = -6.0 + 1.5 * (double)q_idx;

                z_sh = rho_sh * z_sh + inno_sh * prng_normal(0xC0FFEE12ULL, ep, 0x5A01ULL, u, b);
                for (int32_t k = 0; k < 6; ++k) {
                    z_sb[k] = temporal_rho * z_sb[k] + inno_t * prng_normal(0xC0FFEE12ULL, ep, 0x5B01ULL, u, b, k);
                }
            }
        }
    }

    static double eesm_eff_db(const std::array<double, 6> &sb, const std::array<int32_t, 6> &w, double beta) {
        int32_t tot = 0;
        double max_a = -1e30;
        std::array<double, 6> ak{};
        for (int32_t k = 0; k < 6; ++k) {
            if (w[k] <= 0) continue;
            tot += w[k];
            double g = std::clamp(sb[k], -20.0, 40.0);
            ak[k] = -std::pow(10.0, 0.1 * g) / beta;
            if (ak[k] > max_a) max_a = ak[k];
        }
        if (tot <= 0) return sb[0];
        double acc = 0.0;
        for (int32_t k = 0; k < 6; ++k) {
            if (w[k] > 0) acc += (double)w[k] * std::exp(std::max(-60.0, ak[k] - max_a));
        }
        double log_m = max_a + std::log(std::max(1e-30, acc / (double)tot));
        return 10.0 * std::log10(std::max(1e-3, -beta * log_m));
    }

    int32_t sinr_to_mcs(double sinr_db) const {
        int32_t m = min_mcs;
        for (int32_t idx = min_mcs; idx <= max_mcs; ++idx) {
            if (sinr_db >= NR_MCS_TAB1[idx].thresh_db) m = idx;
            else break;
        }
        return m;
    }

    void flush_olla(int64_t cut_ns) {
        if (cut_ns <= flushed_cut_ns) return;
        flushed_cut_ns = cut_ns;
        std::vector<PendingOlla> rem;
        for (const auto &ev : pending_olla) {
            if (ev.fb_pub_ns < cut_ns) {
                if (ev.ok) {
                    if (!ev.la_active) delta_olla[ev.ue] = std::min(6.0, delta_olla[ev.ue] + olla_step_up);
                } else {
                    delta_olla[ev.ue] = std::max(-6.0, delta_olla[ev.ue] - olla_step_down);
                }
            } else {
                rem.push_back(ev);
            }
        }
        pending_olla.swap(rem);
    }

    int32_t public_mean_mcs(int32_t u) const { return sinr_to_mcs(mean_sinr_db[u]); }

    int32_t public_mcs(int32_t u, int32_t batch) {
        flush_olla((int64_t)batch * PERIOD_NS + DECISION_OFFSET_NS);
        int32_t pb = std::clamp(batch - 1, 0, (int32_t)cqi_obs_db[u].size() - 1);
        double base_est = cqi_obs_db[u][pb] + delta_olla[u];
        int32_t m_base = sinr_to_mcs(base_est);
        if (la_off_db[u] < -1e-9) {
            int32_t m_safe = sinr_to_mcs(base_est + la_off_db[u]);
            int32_t eff_floor = std::max(min_mcs, la_floor_mcs[u]);
            return std::max(std::min(m_base, eff_floor), m_safe);
        }
        return m_base;
    }

    int32_t min_width(int32_t mcs, int32_t target_b, int32_t max_w) const {
        return wtab_min_width(wtab[std::clamp(mcs, 0, 20)].data(), target_b, max_w);
    }

    bool decode_tb(int32_t ep, int32_t ue, int32_t batch, int32_t pos, int32_t attempt, int32_t mcs, int32_t start_prb, int32_t width_prbs, int32_t cap_bytes) {
        int32_t b_idx = std::clamp(batch, 0, (int32_t)subband_sinr_db[ue].size() - 1);
        const McsEntry &me = NR_MCS_TAB1[std::clamp(mcs, 0, 20)];
        double beta = (me.qm == 2) ? 1.52 : ((me.qm == 4) ? 4.35 : 11.80);

        std::array<int32_t, 6> ov = {0, 0, 0, 0, 0, 0};
        for (int32_t p = 0; p < std::max(1, width_prbs); ++p) {
            int32_t prb = (start_prb + p) % prbs_per_slot;
            int32_t sb = std::min(5, (prb * 6) / prbs_per_slot);
            ov[sb] += 1;
        }
        double gamma_eff = eesm_eff_db(subband_sinr_db[ue][b_idx], ov, beta);
        double ir_gain = 10.0 * std::log10(1.0 + 0.82 * (double)std::max(0, attempt - 1));

        int32_t tbs_bits = std::max(64, cap_bytes * 8 + 24);
        int32_t n_cb = std::max(1, (tbs_bits + 3839) / 3840);
        double coded_cb = ((double)tbs_bits / (double)n_cb) / std::max(0.08, me.r_1024 / 1024.0);
        double fbl_pen = 0.45 * std::sqrt(256.0 / std::max(256.0, coded_cb));

        const double shift_10pct = 1.2815515655446004 / std::sqrt(2.0);
        double z = ((gamma_eff + ir_gain) - (me.thresh_db + fbl_pen)) / (std::sqrt(2.0) * 1.15) + shift_10pct;
        double p_cb = 0.5 * std::erfc(std::clamp(z, -8.0, 8.0));
        double phy_bler = std::clamp((n_cb == 1) ? p_cb : (1.0 - std::pow(1.0 - p_cb, n_cb)), 1e-6, 0.999999);
        double tb_bler = phy_bler;
        if (impulse_bler_floor > 0.0) {
            if (is_exogenous_impulse) {
                double imp_err = (attempt <= 1) ? impulse_bler_floor : (impulse_bler_floor * std::pow(0.25, attempt - 1));
                tb_bler = std::clamp(imp_err, 1e-6, 0.999999);
            } else {
                double imp_floor = (attempt <= 1) ? impulse_bler_floor : std::pow(impulse_bler_floor, attempt);
                tb_bler = std::clamp(std::max(phy_bler, imp_floor), 1e-6, 0.999999);
            }
        }

        double u_draw = 0.5;
        if (sync_in != nullptr && !sync_in->crc_draws.empty()) {
            size_t d_idx = ((size_t)batch * (size_t)num_ues * 8ULL)
                         + ((size_t)pos * (size_t)num_ues * 4ULL)
                         + ((size_t)ue * 4ULL)
                         + (size_t)std::clamp(attempt - 1, 0, 3);
            u_draw = (d_idx < sync_in->crc_draws.size()) ? sync_in->crc_draws[d_idx] : prng_u01(0xC0FFEE12ULL, ep, 0xC8C0ULL, batch, pos * 128 + ue, attempt);
        } else {
            u_draw = prng_u01(0xC0FFEE12ULL, ep, 0xC8C0ULL, batch, pos * 128 + ue, attempt);
        }
        bool ok = u_draw >= tb_bler;
        bool ok_for_olla = is_exogenous_impulse ? (u_draw >= phy_bler) : ok;
        if (attempt <= 1) {
            init_tx_cnt += 1;
            if (!ok) init_nack_cnt += 1;
            int32_t pb_u = std::clamp(batch - 1, 0, (int32_t)cqi_obs_db[ue].size() - 1);
            int32_t m_uncomp = sinr_to_mcs(cqi_obs_db[ue][pb_u] + delta_olla[ue]);
            const McsEntry &me_u = NR_MCS_TAB1[std::clamp(m_uncomp, 0, 20)];
            double beta_u = (me_u.qm == 2) ? 1.52 : ((me_u.qm == 4) ? 4.35 : 11.80);
            double ge_u = eesm_eff_db(subband_sinr_db[ue][b_idx], ov, beta_u);
            int32_t cap_u = std::max(1, wtab[std::clamp(m_uncomp, 0, 20)][std::clamp(width_prbs, 1, prbs_per_slot)]);
            int32_t tbs_u = std::max(64, cap_u * 8 + 24);
            int32_t ncb_u = std::max(1, (tbs_u + 3839) / 3840);
            double ccb_u = ((double)tbs_u / (double)ncb_u) / std::max(0.08, me_u.r_1024 / 1024.0);
            double fbl_u = 0.45 * std::sqrt(256.0 / std::max(256.0, ccb_u));
            double z_u = (ge_u - (me_u.thresh_db + fbl_u)) / (std::sqrt(2.0) * 1.15) + shift_10pct;
            double pcb_u = 0.5 * std::erfc(std::clamp(z_u, -8.0, 8.0));
            double phy_u = std::clamp((ncb_u == 1) ? pcb_u : (1.0 - std::pow(1.0 - pcb_u, ncb_u)), 1e-6, 0.999999);
            double tb_u = (impulse_bler_floor > 0.0 && is_exogenous_impulse) ? std::clamp(impulse_bler_floor, 1e-6, 0.999999)
                        : ((impulse_bler_floor > 0.0) ? std::max(phy_u, impulse_bler_floor) : phy_u);
            if (u_draw < tb_u) pre_la_init_nack_cnt += 1;

            int64_t slot_off = (pos == 0) ? SLOT_OFF_U0_NS : SLOT_OFF_U1_NS;
            int64_t fb_pub = (int64_t)batch * PERIOD_NS + slot_off + SLOT_NS + DECODE_FWD_NS;
            pending_olla.push_back({fb_pub, ue, ok_for_olla, la_off_db[ue] < -1e-9});
        }
        return ok;
    }
};

/* 6. Causal gNB Ledger */
struct GnbUeLedger {
    UeClassInfo spec;
    int64_t phase_anchor_ns = -1, ep_dur_ns = 5000 * MS, last_issue_ns = -1;
    int64_t sr_sample_ns = -1, bsr_sample_ns = -1, bsr_pub_ns = -1, since_ns = -1, last_cut_ns = 0;
    int32_t issued = 0, sr_serial = 0, bsr_serial = 0, lower_bytes = 0, upper_bytes = 0;
    int32_t post_bsr_empty_ack_cap = 0, retry_debt_bytes = 0, retry_pending_cnt = 0, acked_since_empty = 0;
    int32_t pub_comp_periods = 0, pub_miss_periods = 0, settled_period_idx = -1;
    double vq_starvation = 0.0;

    struct InflightEntry { int32_t serial, cap_b; bool is_retx; };
    std::vector<InflightEntry> inflight;
    std::vector<bool> timely_cyc;

    int32_t active_unrep_tscai() const {
        if (!spec.is_periodic || phase_anchor_ns < 0) return 0;
        if (last_cut_ns < phase_anchor_ns + 400 * US) return 0;
        int64_t max_k = (std::min(last_cut_ns - 400 * US, ep_dur_ns - 1) - phase_anchor_ns) / spec.period_ns;
        if (max_k < 0) return 0;
        int64_t min_k = std::max<int64_t>(0, (last_cut_ns - spec.nom_dl_ns - phase_anchor_ns) / spec.period_ns);
        int32_t tot = 0;
        for (int64_t k = min_k; k <= max_k; ++k) {
            int64_t rel_k = phase_anchor_ns + k * spec.period_ns;
            if (rel_k >= ep_dur_ns) break;
            if (rel_k <= bsr_sample_ns) continue;
            if (rel_k + 400 * US <= last_cut_ns && rel_k + spec.nom_dl_ns > last_cut_ns - 500 * US) {
                if (k < (int64_t)timely_cyc.size() && !timely_cyc[k]) tot += spec.nom_ip_b;
            }
        }
        return tot;
    }

    int32_t uncovered_bsr() const {
        int32_t eff_up = upper_bytes;
        if (spec.is_periodic && phase_anchor_ns >= 0 && bsr_sample_ns >= 0 && (last_cut_ns - bsr_sample_ns >= spec.nom_dl_ns)) eff_up = 0;
        int32_t gross = eff_up + active_unrep_tscai();
        int32_t booked = post_bsr_empty_ack_cap;
        for (const auto &tb : inflight) if (tb.serial > bsr_serial && !tb.is_retx) booked += tb.cap_b;
        return std::max(0, gross - booked);
    }

    int32_t estimate(int32_t &src_code) const {
        int32_t rem = uncovered_bsr();
        if (retry_debt_bytes > 0) { src_code = 1; return retry_debt_bytes + rem; }
        if (rem > 0) { src_code = 2; return rem; }
        if (sr_sample_ns > bsr_sample_ns && sr_serial == issued) { src_code = 3; return spec.nom_ip_b; }
        src_code = 0;
        return 0;
    }

    void refresh_since(int64_t now_ns) {
        int32_t sc = 0;
        if (estimate(sc) <= 0) { since_ns = -1; acked_since_empty = 0; }
        else if (since_ns < 0) since_ns = now_ns;
    }

    void sync_vq(int64_t cut_ns) {
        last_cut_ns = cut_ns;
        if (cut_ns >= PERIOD_NS + 500 * US && !spec.is_periodic) {
            int64_t prev_base = ((cut_ns - 500 * US) / PERIOD_NS - 1) * PERIOD_NS;
            int64_t prev_u1_s = prev_base + 4500 * US;
            if (inflight.empty() && last_issue_ns < prev_base && sr_sample_ns < prev_u1_s && bsr_sample_ns < prev_u1_s) {
                if (upper_bytes > 0 || retry_debt_bytes > 0 || since_ns >= 0) {
                    lower_bytes = 0; upper_bytes = 0; retry_debt_bytes = 0; retry_pending_cnt = 0;
                    post_bsr_empty_ack_cap = 0; bsr_sample_ns = prev_u1_s; bsr_serial = issued;
                    since_ns = -1; acked_since_empty = 0;
                }
            }
        }
        if (!spec.is_periodic) {
            int32_t sc = 0;
            if (estimate(sc) > 0) vq_starvation = std::min(8.0, vq_starvation + 0.12);
            else vq_starvation = std::max(0.0, vq_starvation - 0.02);
        }
        if (spec.is_periodic && spec.is_protected && phase_anchor_ns >= 0) {
            while (true) {
                int32_t nxt = settled_period_idx + 1;
                int64_t rel = phase_anchor_ns + (int64_t)nxt * spec.period_ns;
                if (rel >= ep_dur_ns) break;
                int64_t latest_due = rel + 400 * US + spec.nom_dl_ns;
                if (latest_due >= cut_ns) break;
                settled_period_idx = nxt;
                if (nxt < (int64_t)timely_cyc.size() && timely_cyc[nxt]) pub_comp_periods += 1;
                else pub_miss_periods += 1;
            }
        }
        refresh_since(cut_ns);
    }
};

/* 7. Unified Stateless Batch Decision Engine (`v8` + All Baselines) */
struct PolicySpec {
    std::string arm;
    int32_t seed = 11;
    std::string kind;
    bool use_vq = true;
    bool use_oarc_la = false;
    int32_t r_min = -1;
    int32_t r_stress = -1;
    int32_t mode_code = 0;          /* 0 = pred_vq, 1 = settled_vq, 2 = novq */
    int32_t mask_class_id = 0;      /* 1 = PredVQ_PureContract */
    double fixed_risk_s = -1.0;     /* > 0 overrides adaptive risk_s */
    double eta_pred = 0.15;
    std::vector<double> theta;
    std::vector<double> hyper;
};

struct BatchUeSnap {
    int32_t ue_id = 0;
    int32_t cls_code = 0;
    bool is_per = false;
    bool is_prot = false;
    int32_t nom_dl_ns = 15000000;
    int32_t nom_ip_b = 128;
    double sla_target = 0.0;
    int32_t est_b = 0;
    int64_t rem_ns = 15000000;
    int32_t m_now = 10;
    int32_t m_bar = 10;
    int32_t acked_since_empty = 0;
    int32_t retry_debt_bytes = 0;
    int32_t pub_comp = 0;
    int32_t pub_miss = 0;
    int32_t allowed_bud = 0;
    int32_t r_hard = -1;
    int32_t drift_act = 0;
    double q_rc = 0.0;
    double q_lyap = 0.0;
    bool has_q_lyap = false;
    double vq_starvation = 0.0;
    double ema_rate = 40.0;
    double risk_s = 0.0;
    bool has_risk_s = false;
};

struct BatchCtxSnap {
    int32_t batch = 0;
    int32_t num_ues = 16;
    int32_t prbs_per_slot = 51;
    int32_t max_grants_slot = 2;
    int32_t max_grants_batch = 4;
    int32_t min_mcs = 0;
    int32_t max_mcs = 16;
    double temporal_rho = 0.85;
    int32_t next_tscai = 0;
    double v_t = 4.0;
    double b_hat = 0.10;
    double last_excess_bler = 0.0;
    double risk_s = 1.0;
    double max_prot_debt = 0.0;
    int32_t link_stress = 0;
    double period_ms = 5.0;
    double deliv_u0_ms = 4.30;
    double deliv_u1_ms = 9.60;
    double retx_factor = 0.25;
    int32_t kappa_u0 = 1;
    int32_t kappa_u1 = 2;
    std::array<std::array<int32_t, 129>, 21> wtab{};
    std::vector<BatchUeSnap> elig;
};

static inline double softplus_225(double x) {
    x = std::clamp(x, -10.0, 10.0);
    return std::log1p(std::exp(x));
}

static inline double softplus_909(double x) {
    return (x < 20.0) ? std::log1p(std::exp(x)) : x;
}

static std::vector<std::pair<int32_t, int32_t>> order_slots_from_snap(
    const std::vector<std::pair<int32_t, int32_t>> &raw_chosen,
    const BatchCtxSnap &bc
) {
    auto find_u = [&](int32_t uid) -> const BatchUeSnap * {
        for (const auto &e : bc.elig) if (e.ue_id == uid) return &e;
        return nullptr;
    };
    std::vector<std::pair<int32_t, int32_t>> out;
    for (int32_t pos = 0; pos < 2; ++pos) {
        std::vector<int32_t> ues, widths;
        for (const auto &g : raw_chosen) {
            if (g.second == pos) {
                ues.push_back(g.first);
                const BatchUeSnap *e = find_u(g.first);
                int32_t w = e ? wtab_min_width(bc.wtab[e->m_now].data(), e->est_b, bc.prbs_per_slot) : 1;
                widths.push_back(w);
            }
        }
        int32_t n = (int32_t)ues.size();
        if (n == 1) {
            out.push_back({ues[0], pos});
        } else if (n == 2) {
            if (widths[0] + widths[1] > bc.prbs_per_slot && widths[1] <= 22 && widths[0] > 35) {
                out.push_back({ues[1], pos});
                out.push_back({ues[0], pos});
            } else {
                out.push_back({ues[0], pos});
                out.push_back({ues[1], pos});
            }
        } else if (n > 2) {
            int32_t sum_w = 0;
            for (int32_t w : widths) sum_w += w;
            if (sum_w <= bc.prbs_per_slot) {
                for (int32_t u : ues) out.push_back({u, pos});
            } else {
                std::vector<int32_t> ord(n);
                for (int32_t i = 0; i < n; ++i) ord[i] = i;
                std::stable_sort(ord.begin(), ord.end(), [&](int32_t a, int32_t b) {
                    int ga = (widths[a] <= 22) ? 0 : 1;
                    int gb = (widths[b] <= 22) ? 0 : 1;
                    if (ga != gb) return ga < gb;
                    return widths[a] < widths[b];
                });
                for (int32_t idx : ord) out.push_back({ues[idx], pos});
            }
        }
    }
    return out;
}

/* Exact `v8` Parametric Multi-Attempt HARQ Survival & PredVQ Helper */
static double v8_rem_surv(int32_t m_rem, int32_t s_allow, double e_init, double e_retx) {
    double q0 = 1.0 - e_init;
    double p0 = 1.0;
    for (int32_t z = 0; z < m_rem; ++z) p0 *= q0;
    if (s_allow <= 0) return p0;
    double p_1 = 1.0;
    for (int32_t z = 0; z < m_rem - 1; ++z) p_1 *= q0;
    double p1 = p0 + (double)m_rem * (e_init * (1.0 - e_retx)) * p_1;
    if (s_allow == 1) return std::min(1.0, p1);
    double p2 = 0.0;
    if (m_rem >= 2) {
        double p_2 = 1.0;
        for (int32_t z = 0; z < m_rem - 2; ++z) p_2 *= q0;
        double er1 = e_init * (1.0 - e_retx);
        p2 = p1 + 0.5 * (double)(m_rem * (m_rem - 1)) * (er1 * er1) * p_2;
    } else {
        p2 = 1.0 - e_init * (e_retx * e_retx);
    }
    return std::min(1.0, p2);
}

static void v8_slot_attempts_and_miss(
    const BatchCtxSnap &bc,
    int32_t est_b,
    double rem_ms,
    int32_t cap_slot,
    int32_t cap_full,
    int32_t cap_bar,
    bool is_retx,
    double b_hat,
    int32_t pos,
    int32_t &out_n_att,
    double &out_pi_miss
) {
    if (est_b <= 0 || cap_slot <= 0 || cap_full <= 0) {
        out_n_att = 0; out_pi_miss = 1.0; return;
    }
    double b_cl = std::clamp(b_hat, 0.02, 0.48);
    int32_t min_ec = std::min(est_b, cap_slot);
    int32_t tbs_bits = std::max(64, min_ec * 8 + 24);
    int32_t n_cb = std::max(1, (tbs_bits + 3839) / 3840);
    double e_init = (n_cb > 1) ? (1.0 - std::pow(1.0 - b_cl, (double)n_cb)) : b_cl;
    double e_retx = std::clamp(bc.retx_factor * e_init, 0.008, 0.35);
    double e_first = is_retx ? e_retx : e_init;
    int32_t kappa_p = (pos == 0) ? bc.kappa_u0 : bc.kappa_u1;
    double deliv_p = (pos == 0) ? bc.deliv_u0_ms : bc.deliv_u1_ms;

    if (cap_slot >= est_b) {
        if (rem_ms < deliv_p) { out_n_att = 0; out_pi_miss = 1.0; return; }
        int32_t n_att = 1;
        for (int32_t r = 1; r < 4; ++r) {
            double t_r = (double)(kappa_p + (r - 1) * bc.kappa_u0) * bc.period_ms + (bc.deliv_u0_ms + 0.30);
            if (rem_ms >= t_r) n_att = 1 + r;
            else break;
        }
        out_n_att = n_att;
        out_pi_miss = std::min(1.0, e_first * std::pow(e_retx, (double)(n_att - 1)));
        return;
    }

    int32_t rem_after = std::max(1, est_b - cap_slot);
    int32_t cap_fut = std::max(1, (cap_full >= cap_bar) ? cap_full : ((cap_full + cap_bar) / 2));
    int32_t m_after = std::max(1, (int32_t)std::ceil((double)rem_after / (double)cap_fut));
    int32_t m_total = 1 + m_after;
    int32_t k_avail = (int32_t)std::floor((rem_ms - (bc.deliv_u0_ms - 0.15)) / bc.period_ms) + 1;
    int32_t slack_b = k_avail - m_total;
    if (slack_b < 0) { out_n_att = 0; out_pi_miss = 1.0; return; }
    int32_t m_rem = std::min(6, m_after);
    int32_t k_u0 = std::max(1, bc.kappa_u0);
    int32_t s_ok = slack_b / k_u0;
    double p_surv = (1.0 - e_first) * v8_rem_surv(m_rem, s_ok, e_init, e_retx);
    int32_t n_att = 1;
    if (slack_b >= kappa_p) {
        for (int32_t r = 1; r < 4; ++r) {
            if (slack_b >= kappa_p + (r - 1) * k_u0) n_att = 1 + r;
            else break;
        }
        double er_pow = 1.0;
        for (int32_t r = 0; r < n_att - 1; ++r) er_pow *= e_retx;
        double pi_this = e_first * er_pow;
        int32_t s_nk = (slack_b - kappa_p) / k_u0;
        p_surv += (e_first - pi_this) * v8_rem_surv(m_rem, s_nk, e_init, e_retx);
    }
    out_n_att = n_att;
    out_pi_miss = std::clamp(1.0 - p_surv, 0.0, 1.0);
}

static double v8_skip_miss(
    const BatchCtxSnap &bc,
    int32_t est_b,
    double rem_ms,
    int32_t cap_full,
    int32_t cap_bar,
    bool is_retx,
    double b_hat
) {
    double rem_next = rem_ms - bc.period_ms;
    int32_t n_nx0 = 0;
    double pi_nx0 = 1.0;
    v8_slot_attempts_and_miss(bc, est_b, rem_next, cap_full, cap_full, cap_bar, is_retx, b_hat, 0, n_nx0, pi_nx0);
    if (is_retx && n_nx0 == 1) {
        int32_t n_nx1 = 0;
        double pi_nx1 = 1.0;
        v8_slot_attempts_and_miss(bc, est_b, rem_next, cap_full, cap_full, cap_bar, is_retx, b_hat, 1, n_nx1, pi_nx1);
        if (n_nx1 <= 0) {
            double b_cl = std::clamp(b_hat, 0.02, 0.48);
            pi_nx0 = std::min(1.0, pi_nx0 + b_cl);
        }
    }
    return pi_nx0;
}

static void v8_predvq_terms(
    bool is_prot,
    double sla_target,
    double q_settled,
    double rem_bud_r,
    int32_t n_u0,
    double pi_u0,
    int32_t n_u1,
    double pi_u1,
    double pi_skip,
    bool fin_u0,
    bool fin_u1,
    double risk_s,
    double eta_pred,
    double u1_disc,
    double &out_q0,
    double &out_q1
) {
    (void)sla_target;
    (void)rem_bud_r;
    if (!is_prot || n_u0 <= 0) { out_q0 = 0.0; out_q1 = 0.0; return; }
    double save_u0 = std::max(0.0, pi_skip - pi_u0);
    double save_u1 = (n_u1 > 0) ? std::max(0.0, pi_skip - pi_u1) : 0.0;
    double g_u0 = fin_u0 ? 1.0 : 0.85;
    double g_u1 = 0.0;
    if (n_u1 <= 0) g_u1 = 0.0;
    else if (fin_u1) {
        double sr = (1.0 - pi_u1) / std::max(1e-4, 1.0 - pi_u0);
        g_u1 = std::clamp(sr * u1_disc, 0.0, 1.0);
    } else {
        g_u1 = 1.0;
    }
    double lyap_w = (std::max(0.0, q_settled) + 0.5) * eta_pred;
    double rs_q = std::clamp(risk_s, 0.0, 1.0);
    double p0 = 0.0, p1 = 0.0;
    if (fin_u0) {
        p0 = rs_q * lyap_w * save_u0;
        p1 = (n_u1 > 0 && fin_u1) ? (rs_q * lyap_w * save_u1 * u1_disc) : 0.0;
    } else {
        double s_frag = (n_u1 > 0) ? save_u1 : save_u0;
        double p_frag = rs_q * lyap_w * s_frag;
        p0 = 0.85 * p_frag;
        p1 = (n_u1 > 0) ? p_frag : 0.0;
    }
    double q_pert = q_settled + 0.90 * std::max(0.0, risk_s);
    out_q0 = q_pert * g_u0 + p0;
    out_q1 = q_pert * g_u1 + p1;
}


static inline double v9_contract_weight(bool use_cw, double cw_exp, double sla_target) {
    if (!use_cw) return 1.0;
    double eps_u = std::max(0.004, 1.0 - sla_target);
    return std::clamp(std::pow(0.02 / eps_u, cw_exp), 0.45, 2.20);
}

static inline double v9_backlog_weight(bool use_cw, bool split_bp, double cw_exp, double sla_target) {
    double om = v9_contract_weight(use_cw, cw_exp, sla_target);
    return split_bp ? std::max(1.0, om) : om;
}

static void v9_predvq_terms(
    bool is_prot,
    double sla_target,
    double q_settled,
    int32_t n_u0,
    double pi_u0,
    int32_t n_u1,
    double pi_u1,
    double pi_skip,
    bool fin_u0,
    bool fin_u1,
    double risk_s,
    double eta_pred,
    double pert_coef,
    bool use_cw,
    bool split_bp,
    double cw_exp,
    double u1_disc,
    double &out_q0,
    double &out_q1
) {
    if (!is_prot || n_u0 <= 0) { out_q0 = 0.0; out_q1 = 0.0; return; }
    double om_p = v9_contract_weight(use_cw, cw_exp, sla_target);
    double om_q = split_bp ? std::max(1.0, om_p) : om_p;
    double q_w = std::max(0.0, q_settled) * om_q;
    double save_u0 = std::max(0.0, pi_skip - pi_u0);
    double save_u1 = (n_u1 > 0) ? std::max(0.0, pi_skip - pi_u1) : 0.0;
    double g_u0 = fin_u0 ? 1.0 : 0.85;
    double g_u1 = 0.0;
    if (n_u1 <= 0) g_u1 = 0.0;
    else if (fin_u1) {
        double sr = (1.0 - pi_u1) / std::max(1e-4, 1.0 - pi_u0);
        g_u1 = std::clamp(sr * u1_disc, 0.0, 1.0);
    } else {
        g_u1 = 1.0;
    }
    double rs = std::max(0.0, risk_s);
    double rs_q = std::min(1.0, rs);
    double lyap_w = (q_w + 0.5 * om_q) * eta_pred;
    double p0 = 0.0, p1 = 0.0;
    if (fin_u0) {
        p0 = rs_q * lyap_w * save_u0;
        p1 = (n_u1 > 0 && fin_u1) ? (rs_q * lyap_w * save_u1 * u1_disc) : 0.0;
    } else {
        double s_frag = (n_u1 > 0) ? save_u1 : save_u0;
        double p_frag = rs_q * lyap_w * s_frag;
        p0 = 0.85 * p_frag;
        p1 = (n_u1 > 0) ? p_frag : 0.0;
    }
    double q_pert = q_w + pert_coef * om_p * rs;
    out_q0 = q_pert * g_u0 + p0;
    out_q1 = q_pert * g_u1 + p1;
}

static std::vector<std::pair<int32_t, int32_t>> decide_grants_on_snap(
    const PolicySpec &ps,
    const BatchCtxSnap &bc,
    std::vector<double> *ema_update_out = nullptr
) {
    if (bc.elig.empty()) return {};
    const int32_t n_elig = (int32_t)bc.elig.size();
    const double inv_prb = 1.0 / (double)std::max(1, bc.prbs_per_slot);


    /* 6.85 Peer-Reviewed Centralized `Lyap-CPPO-PID` (`lyap_cppo_pid_14d`, `293p`, `14 -> 16 -> 3` + `w_prb`, `w_vq`) */
    if (ps.kind == "lyap_cppo_pid_14d") {
        const auto &th = ps.theta;
        if (th.size() < 293) return {};
        const bool use_vq = ps.use_vq && (ps.mode_code != 2);
        const double prb_w = 0.08 * softplus_225(th[291]);
        const double vq_w = use_vq ? softplus_225(th[292]) : 0.0;
        const double g_batch = (double)std::max(1, bc.max_grants_batch);
        const double cong_feat = 0.5 * std::min(2.0, (double)n_elig / (2.0 * g_batch)) + 0.5 * std::min(2.0, (double)bc.next_tscai / g_batch);
        const double ref_hor_ms = std::max(5.0, 4.0 * bc.period_ms);

        struct Lyap14Item {
            int32_t u, eb, m_now, drift_act;
            bool is_per, is_prot;
            double rem_ms, q_rc, l_u0, l_u1, l_skip;
        };
        std::vector<Lyap14Item> items;
        items.reserve(n_elig);

        for (const auto &e : bc.elig) {
            double rem_ms = (double)e.rem_ns / 1000000.0;
            int32_t m_now = std::clamp(e.m_now, 0, 20);
            int32_t cap_full = bc.wtab[m_now][bc.prbs_per_slot];
            bool is_retx = (e.retry_debt_bytes > 0);
            double is_prot_f = (e.is_per && e.is_prot) ? 1.0 : 0.0;
            double eps_c = (is_prot_f > 0.5) ? std::max(0.004, 1.0 - e.sla_target) : 1.0;
            double f1 = (is_prot_f > 0.5) ? std::min(1.5, 0.02 / eps_c) : 0.0;
            double is_asy_f = e.is_per ? 0.0 : 1.0;
            double comp_1s = (cap_full >= e.est_b) ? 1.0 : 0.0;
            double rel_fade = (double)(e.m_now - e.m_bar) / 5.0;
            double comp_ratio = std::min(0.99, (double)e.acked_since_empty / (double)std::max(1, e.nom_ip_b));
            double vq_lvl = use_vq ? std::min(2.5, std::max(0.0, e.q_rc)) : 0.0;
            double vq_fair = (!use_vq || e.is_per) ? 0.0 : (std::tanh(std::max(0.0, e.vq_starvation) / 2.0) / (1.0 + 3.0 * std::max(0.0, bc.max_prot_debt)));

            std::array<double, 14> feat = {
                is_prot_f, f1, is_asy_f,
                std::min(1.5, (double)e.est_b / 1000.0),
                std::clamp(rem_ms / ref_hor_ms, -0.5, 1.5),
                (double)(e.m_now - 5) / 11.0,
                rel_fade, comp_1s,
                std::min(1.5, (double)cap_full / (double)std::max(1, e.est_b)),
                comp_ratio, is_retx ? 1.0 : 0.0,
                vq_lvl, vq_fair, cong_feat
            };

            std::array<double, 16> hid{};
            for (int32_t h = 0; h < 16; ++h) {
                double s = th[224 + h];
                for (int32_t j = 0; j < 14; ++j) s += th[h * 14 + j] * feat[j];
                hid[h] = std::tanh(s);
            }
            double l_u0 = th[288], l_u1 = th[289], l_skip = th[290];
            for (int32_t h = 0; h < 16; ++h) {
                l_u0 += th[240 + h] * hid[h];
                l_u1 += th[256 + h] * hid[h];
                l_skip += th[272 + h] * hid[h];
            }
            items.push_back({e.ue_id, e.est_b, m_now, e.drift_act, e.is_per, e.is_prot, rem_ms, e.q_rc, l_u0, l_u1, l_skip});
        }

        std::vector<bool> used(items.size(), false);
        int32_t free_p[2] = {bc.prbs_per_slot, bc.prbs_per_slot}, cnt_p[2] = {0, 0};
        std::vector<std::pair<int32_t, int32_t>> raw_chosen;
        const double inv_vt = 1.0 / bc.v_t;

        while ((int32_t)raw_chosen.size() < bc.max_grants_batch) {
            double best_sc = 0.0;
            int32_t bi = -1, bp = -1, bw = 0;
            for (int32_t pos = 0; pos < 2; ++pos) {
                if (cnt_p[pos] >= bc.max_grants_slot || free_p[pos] <= 0) continue;
                for (size_t i = 0; i < items.size(); ++i) {
                    if (used[i]) continue;
                    const auto &it = items[i];
                    if (it.drift_act == 2 || (it.drift_act == 1 && pos == 0)) continue;
                    int32_t w = wtab_min_width(bc.wtab[it.m_now].data(), it.eb, free_p[pos]);
                    int32_t cap = bc.wtab[it.m_now][w];
                    if (cap <= 0) continue;
                    double frac = std::min(1.0, (double)cap / (double)std::max(1, it.eb));
                    double dl_raw = (it.drift_act == 1 && pos == 1) ? std::max(it.l_u0, it.l_u1) : ((pos == 0) ? it.l_u0 : it.l_u1);
                    double dl_u = dl_raw - it.l_skip;
                    double base_u = (it.is_per && it.is_prot && dl_u >= 0.0) ? (4.0 * std::tanh(dl_u / 4.0)) : (bc.v_t * std::tanh(dl_u * inv_vt));
                    double q_term = (use_vq && it.is_per && it.is_prot && it.rem_ms >= bc.deliv_u0_ms) ? (vq_w * std::max(0.0, it.q_rc) * frac) : 0.0;
                    double sc = base_u * (0.35 + 0.65 * frac) - prb_w * ((double)w * inv_prb) + q_term;
                    if (sc > best_sc) { best_sc = sc; bi = (int32_t)i; bp = pos; bw = w; }
                }
            }
            if (bi < 0) break;
            used[bi] = true; cnt_p[bp] += 1; free_p[bp] -= bw;
            raw_chosen.push_back({items[bi].u, bp});
        }
        return order_slots_from_snap(raw_chosen, bc);
    }

    /* 6.9 `v9` Policies: `predvq_v9_mlp` (`256p`), `linear_idx_v9` (`46p`), `hard_plc_predvq_v9` (`256p`) */
    if (ps.kind == "predvq_v9_mlp" || ps.kind == "linear_idx_v9" || ps.kind == "hard_plc_predvq_v9" ||
        ps.kind == "predvq_v9_1_mlp" || ps.kind == "linear_idx_v9_1" || ps.kind == "hard_plc_predvq_v9_1") {
        const bool is_lin = (ps.kind == "linear_idx_v9" || ps.kind == "linear_idx_v9_1");
        const bool is_hard_plc = (ps.kind == "hard_plc_predvq_v9" || ps.kind == "hard_plc_predvq_v9_1");
        const auto &th = ps.theta;
        const bool use_vq = ps.use_vq && (ps.mode_code != 2);
        const bool use_cw = (ps.hyper.size() > 0) ? (ps.hyper[0] > 0.5) : true;
        const bool split_bp = (ps.hyper.size() > 1) ? (ps.hyper[1] > 0.5) : true;
        const bool use_log_f1 = (ps.hyper.size() > 2) ? (ps.hyper[2] > 0.5) : false;
        const bool use_risk_in = (ps.hyper.size() > 3) ? (ps.hyper[3] > 0.5) : true;
        const double cw_exp = (ps.hyper.size() > 4) ? ps.hyper[4] : 0.50;
        const double pert_coef = (ps.hyper.size() > 5) ? ps.hyper[5] : 0.90;
        const double prb_w = is_lin ? (0.08 * softplus_225(th[44])) : (0.08 * softplus_225(th[254]));
        const double vq_w = use_vq ? (is_lin ? softplus_225(th[45]) : softplus_225(th[255])) : 0.0;
        const double g_batch = (double)std::max(1, bc.max_grants_batch);
        const double cong_feat = 0.5 * std::min(2.0, (double)n_elig / (2.0 * g_batch)) + 0.5 * std::min(2.0, (double)bc.next_tscai / g_batch);
        const double ref_hor_ms = std::max(5.0, 4.0 * bc.period_ms);
        const double ln5 = std::log(5.0);

        struct V9Item {
            int32_t u, cls_code, eb, m_now, m_bar, n_u0, n_u1, drift_act;
            bool is_per, is_prot, is_retx;
            double rem_ms, sla_target, q_rc, risk_s, pi_u0, pi_u1, pi_skip, l_u0, l_u1, l_skip;
        };
        std::vector<V9Item> items;
        items.reserve(n_elig);

        for (const auto &e : bc.elig) {
            double rem_ms = (double)e.rem_ns / 1000000.0;
            int32_t m_now = std::clamp(e.m_now, 0, 20);
            int32_t m_bar = std::clamp(e.m_bar, 0, 20);
            int32_t cap_full = bc.wtab[m_now][bc.prbs_per_slot];
            int32_t cap_bar = bc.wtab[m_bar][bc.prbs_per_slot];
            bool is_retx = (e.retry_debt_bytes > 0);
            int32_t n_u0 = 0, n_u1 = 0;
            double pi_u0 = 1.0, pi_u1 = 1.0;
            v8_slot_attempts_and_miss(bc, e.est_b, rem_ms, cap_full, cap_full, cap_bar, is_retx, bc.b_hat, 0, n_u0, pi_u0);
            v8_slot_attempts_and_miss(bc, e.est_b, rem_ms, cap_full, cap_full, cap_bar, is_retx, bc.b_hat, 1, n_u1, pi_u1);
            double pi_skip = v8_skip_miss(bc, e.est_b, rem_ms, cap_full, cap_bar, is_retx, bc.b_hat);

            double s_u = (ps.fixed_risk_s >= 0.0) ? ps.fixed_risk_s : (e.has_risk_s ? e.risk_s : bc.risk_s);
            double is_prot_f = (e.is_per && e.is_prot) ? 1.0 : 0.0;
            double is_asy_f = e.is_per ? 0.0 : 1.0;
            double f0 = 0.0, f1 = 0.0;
            if (ps.mask_class_id != 0) {
                f0 = is_prot_f;
                double eps_c = (is_prot_f > 0.5) ? std::max(0.004, 1.0 - e.sla_target) : 1.0;
                if (use_log_f1) {
                    f1 = (is_prot_f > 0.5) ? std::clamp(std::log(0.10 / eps_c) / ln5, 0.0, 2.0) : 0.0;
                } else {
                    f1 = (is_prot_f > 0.5) ? std::min(1.5, 0.02 / eps_c) : 0.0;
                }
            } else {
                f0 = (e.cls_code == 0) ? 1.0 : 0.0;
                f1 = (e.cls_code == 1) ? 1.0 : 0.0;
            }
            double comp_1s = (cap_full >= e.est_b) ? 1.0 : 0.0;
            double rel_fade = (double)(e.m_now - e.m_bar) / 5.0;
            double gate_u0_ms = bc.deliv_u0_ms + 0.35;
            double uncomp = (e.is_per && rem_ms < gate_u0_ms) ? 1.0 : 0.0;
            double needs_u0 = (comp_1s > 0.5 && rem_ms >= gate_u0_ms && rem_ms < (bc.period_ms + gate_u0_ms + 0.05)) ? 1.0 : 0.0;
            double sunk_trap = (e.is_per && comp_1s < 0.5 && rem_ms < (bc.period_ms + gate_u0_ms)) ? 1.0 : 0.0;
            double mtb_lo = bc.period_ms + gate_u0_ms;
            double mtb_hi = 2.0 * bc.period_ms + gate_u0_ms + 0.55;
            double retry_cliff = (comp_1s < 0.5 && rem_ms >= mtb_lo && rem_ms <= mtb_hi) ? 1.0 : 0.0;
            double eps_u = (is_prot_f > 0.5) ? std::max(0.005, 1.0 - e.sla_target) : 0.20;
            double om_q = (is_prot_f > 0.5) ? v9_backlog_weight(use_cw, split_bp, cw_exp, e.sla_target) : 1.0;
            double q_in = use_vq ? e.q_rc : 0.0;
            double save_sk = std::max(0.0, pi_skip - pi_u0);
            double slot_ex = (use_vq && is_prot_f > 0.5) ? std::min(1.0, std::max(0.0, pi_u1 - pi_u0) / std::max(0.05, 5.0 * eps_u)) : 0.0;
            double skip_urg = (use_vq && is_prot_f > 0.5) ? std::min(1.0, save_sk) : 0.0;
            double vq_lvl = use_vq ? std::min(2.5, q_in * om_q) : 0.0;
            double vq_fair = (!use_vq || e.is_per) ? 0.0 : (std::tanh(std::max(0.0, e.vq_starvation) / 2.0) / (1.0 + 3.0 * std::max(0.0, bc.max_prot_debt)));
            double comp_ratio = std::min(0.99, (double)e.acked_since_empty / (double)std::max(1, e.nom_ip_b));
            double f20_risk = (use_risk_in && use_vq) ? std::clamp(s_u / 1.50, 0.0, 1.0) : 0.0;

            std::array<double, 21> feat = {
                f0, f1, is_asy_f,
                std::min(1.5, (double)e.est_b / 1000.0),
                std::clamp(rem_ms / ref_hor_ms, -0.5, 1.5),
                (double)(e.m_now - 5) / 11.0,
                rel_fade, comp_1s,
                std::min(1.5, (double)cap_full / (double)std::max(1, e.est_b)),
                comp_ratio, is_retx ? 1.0 : 0.0,
                uncomp, needs_u0, sunk_trap, retry_cliff,
                vq_lvl, vq_fair, cong_feat, slot_ex, skip_urg, f20_risk
            };

            double l_u0 = 0.0, l_u1 = 0.0, l_skip = 0.0;
            if (is_lin) {
                l_u0 = th[21];
                l_u1 = th[43];
                for (int32_t j = 0; j < 21; ++j) {
                    l_u0 += th[j] * feat[j];
                    l_u1 += th[22 + j] * feat[j];
                }
                l_skip = 0.0;
            } else {
                std::array<double, 10> hid{};
                for (int32_t h = 0; h < 10; ++h) {
                    double s = th[210 + h];
                    for (int32_t j = 0; j < 21; ++j) s += th[h * 21 + j] * feat[j];
                    hid[h] = std::tanh(s);
                }
                l_u0 = th[250]; l_u1 = th[251]; l_skip = th[252];
                for (int32_t h = 0; h < 10; ++h) {
                    l_u0 += th[220 + h] * hid[h];
                    l_u1 += th[230 + h] * hid[h];
                    l_skip += th[240 + h] * hid[h];
                }
            }
            items.push_back({
                e.ue_id, e.cls_code, e.est_b, m_now, m_bar, n_u0, n_u1, e.drift_act,
                e.is_per, e.is_prot, is_retx, rem_ms, e.sla_target, e.q_rc, s_u,
                pi_u0, pi_u1, pi_skip, l_u0, l_u1, l_skip
            });
        }

        std::vector<bool> used(items.size(), false);
        int32_t free_p[2] = {bc.prbs_per_slot, bc.prbs_per_slot}, cnt_p[2] = {0, 0};
        std::vector<std::pair<int32_t, int32_t>> raw_chosen;

        if (is_hard_plc) {
            std::vector<size_t> plc_ord;
            for (size_t i = 0; i < items.size(); ++i) {
                if (items[i].cls_code == 0 && items[i].n_u0 > 0 && items[i].drift_act != 2) plc_ord.push_back(i);
            }
            std::sort(plc_ord.begin(), plc_ord.end(), [&](size_t a, size_t b) {
                int ra = items[a].is_retx ? 0 : 1;
                int rb = items[b].is_retx ? 0 : 1;
                return std::tie(ra, items[a].rem_ms, items[a].u) < std::tie(rb, items[b].rem_ms, items[b].u);
            });
            for (size_t idx : plc_ord) {
                if ((int32_t)raw_chosen.size() >= bc.max_grants_batch) break;
                const auto &it = items[idx];
                std::vector<int32_t> prefs = (it.drift_act == 1) ? std::vector<int32_t>{1}
                                           : ((it.n_u1 > 0) ? std::vector<int32_t>{0, 1} : std::vector<int32_t>{0});
                for (int32_t pos : prefs) {
                    if (cnt_p[pos] < bc.max_grants_slot && free_p[pos] > 0) {
                        int32_t w = wtab_min_width(bc.wtab[it.m_now].data(), it.eb, free_p[pos]);
                        int32_t cap = bc.wtab[it.m_now][w];
                        if (cap > 0) {
                            used[idx] = true; cnt_p[pos] += 1; free_p[pos] -= w;
                            raw_chosen.push_back({it.u, pos});
                            break;
                        }
                    }
                }
            }
        }

        const double inv_vt = 1.0 / bc.v_t;
        while ((int32_t)raw_chosen.size() < bc.max_grants_batch) {
            double best_sc = 0.0;
            int32_t bi = -1, bp = -1, bw = 0;
            for (int32_t pos = 0; pos < 2; ++pos) {
                if (cnt_p[pos] >= bc.max_grants_slot || free_p[pos] <= 0) continue;
                for (size_t i = 0; i < items.size(); ++i) {
                    if (used[i]) continue;
                    const auto &it = items[i];
                    if (it.drift_act == 2 || (it.drift_act == 1 && pos == 0)) continue;
                    int32_t w = wtab_min_width(bc.wtab[it.m_now].data(), it.eb, free_p[pos]);
                    int32_t cap = bc.wtab[it.m_now][w];
                    if (cap <= 0) continue;
                    double frac = std::min(1.0, (double)cap / (double)std::max(1, it.eb));
                    bool fin = (cap >= it.eb);
                    bool is_prim = (pos == 0) || (it.drift_act == 1 && pos == 1);
                    double dl_raw = (it.drift_act == 1 && pos == 1) ? std::max(it.l_u0, it.l_u1) : ((pos == 0) ? it.l_u0 : it.l_u1);
                    double dl_u = dl_raw - it.l_skip;
                    double base_u = (it.is_prot && dl_u >= 0.0) ? (4.0 * std::tanh(dl_u / 4.0)) : (bc.v_t * std::tanh(dl_u * inv_vt));

                    double q_term = 0.0;
                    if (use_vq && it.is_per && it.is_prot && it.n_u0 > 0) {
                        if (ps.mode_code == 0) {
                            int32_t cap_full = bc.wtab[it.m_now][bc.prbs_per_slot];
                            int32_t n_p = is_prim ? it.n_u0 : it.n_u1;
                            double pi_p = is_prim ? it.pi_u0 : it.pi_u1;
                            if (cap < it.eb && cap_full >= it.eb) {
                                int32_t cap_bar_it = bc.wtab[it.m_bar][bc.prbs_per_slot];
                                v8_slot_attempts_and_miss(bc, it.eb, it.rem_ms, cap, cap_full, cap_bar_it, it.is_retx, bc.b_hat, is_prim ? 0 : 1, n_p, pi_p);
                            }
                            double q0_eff = 0.0, q1_eff = 0.0;
                            v9_predvq_terms(
                                true, it.sla_target, it.q_rc,
                                is_prim ? n_p : it.n_u0,
                                is_prim ? pi_p : it.pi_u0,
                                is_prim ? it.n_u1 : n_p,
                                is_prim ? it.pi_u1 : pi_p,
                                it.pi_skip,
                                is_prim ? fin : (cap_full >= it.eb),
                                fin,
                                it.risk_s, ps.eta_pred, pert_coef, use_cw, split_bp, cw_exp, 0.75, q0_eff, q1_eff
                            );
                            q_term = vq_w * (is_prim ? q0_eff : q1_eff);
                        } else {
                            bool needs_u0 = (it.n_u0 >= 1 && it.n_u1 <= 0);
                            double g_pos = fin ? (is_prim ? 1.0 : (needs_u0 ? 0.0 : 0.75)) : ((pos == 1) ? 1.0 : 0.85);
                            q_term = vq_w * it.q_rc * g_pos;
                        }
                    }
                    double sc = base_u * (0.35 + 0.65 * frac) - prb_w * ((double)w * inv_prb) + q_term;
                    if (sc > best_sc) { best_sc = sc; bi = (int32_t)i; bp = pos; bw = w; }
                }
            }
            if (bi < 0) break;
            used[bi] = true; cnt_p[bp] += 1; free_p[bp] -= bw;
            raw_chosen.push_back({items[bi].u, bp});
        }
        return order_slots_from_snap(raw_chosen, bc);
    }

    /* 7.0 `v8` Policies: `predvq_v8_mlp` (`246p`), `linear_idx_v8` (`44p`), `hard_plc_predvq_v8` (`246p`) */
    if (ps.kind == "predvq_v8_mlp" || ps.kind == "linear_idx_v8" || ps.kind == "hard_plc_predvq_v8") {
        const bool is_lin = (ps.kind == "linear_idx_v8");
        const bool is_hard_plc = (ps.kind == "hard_plc_predvq_v8");
        const auto &th = ps.theta;
        const bool use_vq = ps.use_vq && (ps.mode_code != 2);
        const double prb_w = is_lin ? (0.08 * softplus_225(th[42])) : (0.08 * softplus_225(th[244]));
        const double vq_w = use_vq ? (is_lin ? softplus_225(th[43]) : softplus_225(th[245])) : 0.0;
        const double eff_risk_s = (ps.fixed_risk_s >= 0.0) ? ps.fixed_risk_s : bc.risk_s;
        const double g_batch = (double)std::max(1, bc.max_grants_batch);
        const double cong_feat = 0.5 * std::min(2.0, (double)n_elig / (2.0 * g_batch)) + 0.5 * std::min(2.0, (double)bc.next_tscai / g_batch);
        const double ref_hor_ms = std::max(5.0, 4.0 * bc.period_ms);

        struct V8Item {
            int32_t u, cls_code, eb, m_now, m_bar, n_u0, n_u1, drift_act;
            bool is_per, is_prot, is_retx;
            double rem_ms, sla_target, q_rc, rem_bud_r, pi_u0, pi_u1, pi_skip, l_u0, l_u1, l_skip;
        };
        std::vector<V8Item> items;
        items.reserve(n_elig);

        for (const auto &e : bc.elig) {
            double rem_ms = (double)e.rem_ns / 1000000.0;
            int32_t m_now = std::clamp(e.m_now, 0, 20);
            int32_t m_bar = std::clamp(e.m_bar, 0, 20);
            int32_t cap_full = bc.wtab[m_now][bc.prbs_per_slot];
            int32_t cap_bar = bc.wtab[m_bar][bc.prbs_per_slot];
            bool is_retx = (e.retry_debt_bytes > 0);
            int32_t n_u0 = 0, n_u1 = 0;
            double pi_u0 = 1.0, pi_u1 = 1.0;
            v8_slot_attempts_and_miss(bc, e.est_b, rem_ms, cap_full, cap_full, cap_bar, is_retx, bc.b_hat, 0, n_u0, pi_u0);
            v8_slot_attempts_and_miss(bc, e.est_b, rem_ms, cap_full, cap_full, cap_bar, is_retx, bc.b_hat, 1, n_u1, pi_u1);
            double pi_skip = v8_skip_miss(bc, e.est_b, rem_ms, cap_full, cap_bar, is_retx, bc.b_hat);

            int32_t b_u = std::max(1, e.allowed_bud);
            double rem_bud_r = std::max(0.0, (double)(b_u - e.pub_miss) / (double)b_u);
            double is_prot_f = (e.is_per && e.is_prot) ? 1.0 : 0.0;
            double is_asy_f = e.is_per ? 0.0 : 1.0;
            double f0 = 0.0, f1 = 0.0;
            if (ps.mask_class_id != 0) {
                f0 = is_prot_f;
                double eps_c = (is_prot_f > 0.5) ? std::max(0.005, 1.0 - e.sla_target) : 1.0;
                f1 = (is_prot_f > 0.5) ? std::min(1.5, 0.02 / eps_c) : 0.0;
            } else {
                f0 = (e.cls_code == 0) ? 1.0 : 0.0;
                f1 = (e.cls_code == 1) ? 1.0 : 0.0;
            }
            double comp_1s = (cap_full >= e.est_b) ? 1.0 : 0.0;
            double rel_fade = (double)(e.m_now - e.m_bar) / 5.0;
            double gate_u0_ms = bc.deliv_u0_ms + 0.35;
            double uncomp = (e.is_per && rem_ms < gate_u0_ms) ? 1.0 : 0.0;
            double needs_u0 = (comp_1s > 0.5 && rem_ms >= gate_u0_ms && rem_ms < (bc.period_ms + gate_u0_ms + 0.05)) ? 1.0 : 0.0;
            double sunk_trap = (e.is_per && comp_1s < 0.5 && rem_ms < (bc.period_ms + gate_u0_ms)) ? 1.0 : 0.0;
            double mtb_lo = bc.period_ms + gate_u0_ms;
            double mtb_hi = 2.0 * bc.period_ms + gate_u0_ms + 0.55;
            double retry_cliff = (comp_1s < 0.5 && rem_ms >= mtb_lo && rem_ms <= mtb_hi) ? 1.0 : 0.0;
            double eps_u = (is_prot_f > 0.5) ? std::max(0.01, 1.0 - e.sla_target) : 0.20;
            double q_in = use_vq ? e.q_rc : 0.0;
            double save_sk = std::max(0.0, pi_skip - pi_u0);
            double slot_ex = (use_vq && is_prot_f > 0.5) ? std::min(1.0, std::max(0.0, pi_u1 - pi_u0) / std::max(0.05, 5.0 * eps_u)) : 0.0;
            double skip_urg = (use_vq && is_prot_f > 0.5) ? std::min(1.0, save_sk) : 0.0;
            double vq_lvl = use_vq ? std::min(2.5, q_in) : 0.0;
            double vq_fair = (!use_vq || e.is_per) ? 0.0 : (std::tanh(std::max(0.0, e.vq_starvation) / 2.0) / (1.0 + 3.0 * std::max(0.0, bc.max_prot_debt)));
            double comp_ratio = std::min(0.99, (double)e.acked_since_empty / (double)std::max(1, e.nom_ip_b));

            std::array<double, 20> feat = {
                f0, f1, is_asy_f,
                std::min(1.5, (double)e.est_b / 1000.0),
                std::clamp(rem_ms / ref_hor_ms, -0.5, 1.5),
                (double)(e.m_now - 5) / 11.0,
                rel_fade, comp_1s,
                std::min(1.5, (double)cap_full / (double)std::max(1, e.est_b)),
                comp_ratio, is_retx ? 1.0 : 0.0,
                uncomp, needs_u0, sunk_trap, retry_cliff,
                vq_lvl, vq_fair, cong_feat, slot_ex, skip_urg
            };

            double l_u0 = 0.0, l_u1 = 0.0, l_skip = 0.0;
            if (is_lin) {
                l_u0 = th[20];
                l_u1 = th[41];
                for (int32_t j = 0; j < 20; ++j) {
                    l_u0 += th[j] * feat[j];
                    l_u1 += th[21 + j] * feat[j];
                }
                l_skip = 0.0;
            } else {
                std::array<double, 10> hid{};
                for (int32_t h = 0; h < 10; ++h) {
                    double s = th[200 + h];
                    for (int32_t j = 0; j < 20; ++j) s += th[h * 20 + j] * feat[j];
                    hid[h] = std::tanh(s);
                }
                l_u0 = th[240]; l_u1 = th[241]; l_skip = th[242];
                for (int32_t h = 0; h < 10; ++h) {
                    l_u0 += th[210 + h] * hid[h];
                    l_u1 += th[220 + h] * hid[h];
                    l_skip += th[230 + h] * hid[h];
                }
            }
            items.push_back({
                e.ue_id, e.cls_code, e.est_b, m_now, m_bar, n_u0, n_u1, e.drift_act,
                e.is_per, e.is_prot, is_retx, rem_ms, e.sla_target, e.q_rc, rem_bud_r,
                pi_u0, pi_u1, pi_skip, l_u0, l_u1, l_skip
            });
        }

        std::vector<bool> used(items.size(), false);
        int32_t free_p[2] = {bc.prbs_per_slot, bc.prbs_per_slot}, cnt_p[2] = {0, 0};
        std::vector<std::pair<int32_t, int32_t>> raw_chosen;

        if (is_hard_plc) {
            std::vector<size_t> plc_ord;
            for (size_t i = 0; i < items.size(); ++i) {
                if (items[i].cls_code == 0 && items[i].n_u0 > 0 && items[i].drift_act != 2) plc_ord.push_back(i);
            }
            std::sort(plc_ord.begin(), plc_ord.end(), [&](size_t a, size_t b) {
                int ra = items[a].is_retx ? 0 : 1;
                int rb = items[b].is_retx ? 0 : 1;
                return std::tie(ra, items[a].rem_ms, items[a].u) < std::tie(rb, items[b].rem_ms, items[b].u);
            });
            for (size_t idx : plc_ord) {
                if ((int32_t)raw_chosen.size() >= bc.max_grants_batch) break;
                const auto &it = items[idx];
                std::vector<int32_t> prefs = (it.drift_act == 1) ? std::vector<int32_t>{1}
                                           : ((it.n_u1 > 0) ? std::vector<int32_t>{0, 1} : std::vector<int32_t>{0});
                for (int32_t pos : prefs) {
                    if (cnt_p[pos] < bc.max_grants_slot && free_p[pos] > 0) {
                        int32_t w = wtab_min_width(bc.wtab[it.m_now].data(), it.eb, free_p[pos]);
                        int32_t cap = bc.wtab[it.m_now][w];
                        if (cap > 0) {
                            used[idx] = true; cnt_p[pos] += 1; free_p[pos] -= w;
                            raw_chosen.push_back({it.u, pos});
                            break;
                        }
                    }
                }
            }
        }

        const double inv_vt = 1.0 / bc.v_t;
        while ((int32_t)raw_chosen.size() < bc.max_grants_batch) {
            double best_sc = 0.0;
            int32_t bi = -1, bp = -1, bw = 0;
            for (int32_t pos = 0; pos < 2; ++pos) {
                if (cnt_p[pos] >= bc.max_grants_slot || free_p[pos] <= 0) continue;
                for (size_t i = 0; i < items.size(); ++i) {
                    if (used[i]) continue;
                    const auto &it = items[i];
                    if (it.drift_act == 2 || (it.drift_act == 1 && pos == 0)) continue;
                    int32_t w = wtab_min_width(bc.wtab[it.m_now].data(), it.eb, free_p[pos]);
                    int32_t cap = bc.wtab[it.m_now][w];
                    if (cap <= 0) continue;
                    double frac = std::min(1.0, (double)cap / (double)std::max(1, it.eb));
                    bool fin = (cap >= it.eb);
                    bool is_prim = (pos == 0) || (it.drift_act == 1 && pos == 1);
                    double dl_raw = (it.drift_act == 1 && pos == 1) ? std::max(it.l_u0, it.l_u1) : ((pos == 0) ? it.l_u0 : it.l_u1);
                    double dl_u = dl_raw - it.l_skip;
                    double base_u = (it.is_prot && dl_u >= 0.0) ? (4.0 * std::tanh(dl_u / 4.0)) : (bc.v_t * std::tanh(dl_u * inv_vt));

                    double q_term = 0.0;
                    if (use_vq && it.is_per && it.is_prot && it.n_u0 > 0) {
                        if (ps.mode_code == 0) {
                            int32_t cap_full = bc.wtab[it.m_now][bc.prbs_per_slot];
                            int32_t n_p = is_prim ? it.n_u0 : it.n_u1;
                            double pi_p = is_prim ? it.pi_u0 : it.pi_u1;
                            if (cap < it.eb && cap_full >= it.eb) {
                                int32_t cap_bar_it = bc.wtab[it.m_bar][bc.prbs_per_slot];
                                v8_slot_attempts_and_miss(bc, it.eb, it.rem_ms, cap, cap_full, cap_bar_it, it.is_retx, bc.b_hat, is_prim ? 0 : 1, n_p, pi_p);
                            }
                            double q0_eff = 0.0, q1_eff = 0.0;
                            v8_predvq_terms(
                                true, it.sla_target, it.q_rc, it.rem_bud_r,
                                is_prim ? n_p : it.n_u0,
                                is_prim ? pi_p : it.pi_u0,
                                is_prim ? it.n_u1 : n_p,
                                is_prim ? it.pi_u1 : pi_p,
                                it.pi_skip,
                                is_prim ? fin : (cap_full >= it.eb),
                                fin,
                                eff_risk_s, ps.eta_pred, 0.75, q0_eff, q1_eff
                            );
                            q_term = vq_w * (is_prim ? q0_eff : q1_eff);
                        } else {
                            bool needs_u0 = (it.n_u0 >= 1 && it.n_u1 <= 0);
                            double g_pos = fin ? (is_prim ? 1.0 : (needs_u0 ? 0.0 : 0.75)) : ((pos == 1) ? 1.0 : 0.85);
                            q_term = vq_w * it.q_rc * g_pos;
                        }
                    }
                    double sc = base_u * (0.35 + 0.65 * frac) - prb_w * ((double)w * inv_prb) + q_term;
                    if (sc > best_sc) { best_sc = sc; bi = (int32_t)i; bp = pos; bw = w; }
                }
            }
            if (bi < 0) break;
            used[bi] = true; cnt_p[bp] += 1; free_p[bp] -= bw;
            raw_chosen.push_back({items[bi].u, bp});
        }
        return order_slots_from_snap(raw_chosen, bc);
    }

    /* 7.0b Exact `CausalExact1Batch_BnB_v2` (`causal_exact_1batch_bnb`) */
    if (ps.kind == "causal_exact_1batch_bnb") {
        const double w_vq      = (ps.hyper.size() > 0) ? ps.hyper[0] : 24.0;
        const double v_async   = (ps.hyper.size() > 1) ? ps.hyper[1] : 4.5;
        const double w_fair    = (ps.hyper.size() > 2) ? ps.hyper[2] : 1.10;
        const double w_urg     = (ps.hyper.size() > 3) ? ps.hyper[3] : 0.16;
        const double w_frag    = (ps.hyper.size() > 4) ? ps.hyper[4] : 0.28;
        const double prb_pen   = (ps.hyper.size() > 5) ? ps.hyper[5] : 0.25;
        const double base_plc  = (ps.hyper.size() > 6) ? ps.hyper[6] : 6.5;
        const double base_vis  = (ps.hyper.size() > 7) ? ps.hyper[7] : 3.0;
        const double w_u0_prot = (ps.hyper.size() > 8) ? ps.hyper[8] : 2.5;

        const double v_scale = bc.v_t / 4.0;
        const double p_succ_est = std::max(0.35, 1.0 - std::min(0.60, bc.b_hat));
        const double stress_mult = 1.0 + 6.0 * std::max(0.0, bc.last_excess_bler);

        struct BnbOpt {
            int32_t u, eb, m_now, w_full, crit0, crit1;
            double sc0, sc1;
            bool allow0, allow1;
        };
        std::vector<BnbOpt> opts;
        for (const auto &e : bc.elig) {
            if (e.est_b <= 0 || e.drift_act == 2) continue;
            int32_t m_now = std::clamp(e.m_now, 0, 20);
            int32_t w_full = wtab_min_width(bc.wtab[m_now].data(), e.est_b, bc.prbs_per_slot);
            int32_t cap_full = bc.wtab[m_now][w_full];
            if (w_full <= 0 || cap_full <= 0) continue;
            double rem_ms = (double)e.rem_ns / 1000000.0;
            bool fin = (cap_full >= e.est_b);
            double frac = std::min(1.0, (double)cap_full / (double)std::max(1, e.est_b));

            if (e.is_per && e.is_prot) {
                int32_t cap_slot_full = bc.wtab[m_now][bc.prbs_per_slot];
                bool uncomp = false, needs_u0 = false;
                if (cap_slot_full <= 0) uncomp = true;
                else if (cap_slot_full >= e.est_b) {
                    uncomp = rem_ms < 4.30;
                    needs_u0 = (rem_ms >= 4.30 && rem_ms < 9.30);
                } else {
                    int32_t kf = (int32_t)std::floor((rem_ms - 4.30) / 5.0);
                    if (kf <= 0) uncomp = true;
                    else {
                        int32_t cf = 0; double rk = 1.0;
                        for (int32_t z = 0; z < kf; ++z) {
                            rk *= bc.temporal_rho;
                            int32_t mk = std::clamp((int32_t)std::llrint(rk * e.m_now + (1.0 - rk) * e.m_bar), bc.min_mcs, bc.max_mcs);
                            cf += bc.wtab[mk][bc.prbs_per_slot];
                        }
                        uncomp = (e.est_b - cap_slot_full) > cf;
                    }
                }
                if (uncomp) continue;
                int32_t ct = 0;
                if (ps.r_min >= 0 && e.r_hard >= 0) {
                    int32_t rem_b = e.allowed_bud - e.pub_miss;
                    if (rem_b <= e.r_hard) ct = (rem_b == 0) ? 3 : ((rem_b == 1) ? 2 : 1);
                }
                bool is_plc = (e.nom_dl_ns <= 20000000);
                double base_p = (is_plc ? base_plc : base_vis) * stress_mult;
                double retx_b = (e.retry_debt_bytes > 0) ? ((is_plc ? 2.5 : 1.5) * stress_mult) : 0.0;
                double urg_p = 1.0 + 0.25 * (15.0 / std::max(4.5, rem_ms));
                double u0_harq = w_u0_prot * (is_plc ? 1.2 : 0.5) * stress_mult;
                bool allow0 = (e.drift_act != 1);
                bool allow1 = !needs_u0;
                double sc0 = -1e9, sc1 = -1e9;
                int32_t crit0 = 0, crit1 = 0;
                if (allow0) {
                    double g0 = fin ? 1.0 : 0.85;
                    sc0 = p_succ_est * ((base_p + retx_b + w_vq * e.q_rc * g0) * urg_p + u0_harq) * (0.35 + 0.65 * frac) - prb_pen * ((double)w_full * inv_prb);
                    if (ct > 0) crit0 = 10000 + ((needs_u0 || is_plc) ? 2500 : 0) + ((ct == 3) ? 1000 : 0) + (int32_t)(std::max(0.0, 45.0 - rem_ms) * 10.0) + (fin ? 5 : 0);
                }
                if (allow1) {
                    bool is_lp = (e.drift_act == 1);
                    double g1 = fin ? (is_lp ? 1.0 : 0.65) : 1.0;
                    sc1 = p_succ_est * ((base_p + retx_b + w_vq * e.q_rc * g1) * urg_p + (is_lp ? u0_harq : 0.0)) * (0.35 + 0.65 * frac) - prb_pen * ((double)w_full * inv_prb);
                    if (ct > 0) crit1 = 10000 + ((ct == 3) ? 1000 : 0) + (int32_t)(std::max(0.0, 45.0 - rem_ms) * 10.0) + ((is_lp || !fin) ? 5 : 0);
                }
                if ((allow0 && (crit0 > 0 || sc0 > 0.0)) || (allow1 && (crit1 > 0 || sc1 > 0.0))) {
                    opts.push_back({e.ue_id, e.est_b, m_now, w_full, crit0, crit1, sc0, sc1, allow0, allow1});
                }
            } else {
                double starv = std::min(3.0, e.vq_starvation);
                double fair_mult = 1.0 + w_fair * starv;
                double rel_ch = std::max(0.55, 1.0 + 0.08 * (double)(m_now - e.m_bar));
                bool needs_u0_a = fin && (rem_ms >= 4.65 && rem_ms < 9.65);
                double stale0 = (fin && rem_ms < 4.65) ? 0.35 : 1.0;
                double stale1 = (fin && rem_ms < 9.65) ? 0.35 : 1.0;
                double urg0 = 1.0 + w_urg * (15.0 / std::max(4.5, rem_ms)) + (needs_u0_a ? 0.75 : 0.0);
                double urg1 = 1.0 + w_urg * (15.0 / std::max(4.5, rem_ms)) + ((fin && rem_ms >= 9.65) ? 0.35 : 0.0);
                double val_base = v_async * v_scale * p_succ_est * fair_mult * rel_ch * (fin ? 1.0 : (w_frag * frac));
                double sc0 = val_base * urg0 * stale0 - prb_pen * ((double)w_full * inv_prb);
                double sc1 = val_base * urg1 * stale1 * 0.96 - prb_pen * ((double)w_full * inv_prb);
                if (sc0 > 0.0 || sc1 > 0.0) {
                    opts.push_back({e.ue_id, e.est_b, m_now, w_full, 0, 0, sc0, sc1, sc0 > 0.0, sc1 > 0.0});
                }
            }
        }
        std::stable_sort(opts.begin(), opts.end(), [](const BnbOpt &a, const BnbOpt &b) {
            int32_t ca = std::max(a.crit0, a.crit1), cb = std::max(b.crit0, b.crit1);
            if (ca != cb) return ca > cb;
            return std::max(a.sc0, a.sc1) > std::max(b.sc0, b.sc1);
        });
        const int32_t n_opt = (int32_t)opts.size();
        std::vector<int32_t> best_cp(n_opt, 0);
        std::vector<double> best_sp(n_opt, 0.0);
        for (int32_t i = 0; i < n_opt; ++i) {
            best_cp[i] = std::max(opts[i].crit0, opts[i].crit1);
            best_sp[i] = std::max({0.0, opts[i].sc0, opts[i].sc1});
        }
        int32_t best_crit = 0;
        double best_sc = 0.0;
        std::vector<std::pair<int32_t, int32_t>> best_picks, cur_picks;

        std::function<void(int32_t, int32_t, int32_t, int32_t, int32_t, int32_t, double)> dfs =
            [&](int32_t idx, int32_t c0, int32_t c1, int32_t rem0, int32_t rem1, int32_t cur_c, double cur_s) {
                if (cur_c > best_crit || (cur_c == best_crit && cur_s > best_sc)) {
                    best_crit = cur_c; best_sc = cur_s; best_picks = cur_picks;
                }
                int32_t rem_slots = bc.max_grants_batch - (c0 + c1);
                if (idx >= n_opt || rem_slots <= 0) return;
                int32_t end_i = std::min(n_opt, idx + rem_slots);
                int32_t ub_c = cur_c;
                double ub_s = cur_s;
                for (int32_t k = idx; k < end_i; ++k) { ub_c += best_cp[k]; ub_s += best_sp[k]; }
                if (ub_c < best_crit || (ub_c == best_crit && ub_s <= best_sc + 1e-9)) return;

                const auto &op = opts[idx];
                struct Br { int32_t pos, c_add; double s_add; };
                std::vector<Br> brs;
                if (op.allow0 && c0 < bc.max_grants_slot && rem0 > 0) brs.push_back({0, op.crit0, op.sc0});
                if (op.allow1 && c1 < bc.max_grants_slot && rem1 > 0) brs.push_back({1, op.crit1, op.sc1});
                std::stable_sort(brs.begin(), brs.end(), [](const Br &a, const Br &b) {
                    if (a.c_add != b.c_add) return a.c_add > b.c_add;
                    return a.s_add > b.s_add;
                });
                for (const auto &br : brs) {
                    int32_t rem_p = (br.pos == 0) ? rem0 : rem1;
                    int32_t w = op.w_full;
                    double s_use = br.s_add;
                    if (rem_p < op.w_full) {
                        w = wtab_min_width(bc.wtab[op.m_now].data(), op.eb, rem_p);
                        if (w <= 0) continue;
                        s_use = br.s_add * ((double)w / (double)std::max(1, op.w_full));
                    }
                    if (br.c_add == 0 && s_use <= 0.0) continue;
                    cur_picks.push_back({op.u, br.pos});
                    if (br.pos == 0) dfs(idx + 1, c0 + 1, c1, rem0 - w, rem1, cur_c + br.c_add, cur_s + s_use);
                    else dfs(idx + 1, c0, c1 + 1, rem0, rem1 - w, cur_c + br.c_add, cur_s + s_use);
                    cur_picks.pop_back();
                }
                dfs(idx + 1, c0, c1, rem0, rem1, cur_c, cur_s);
            };
        dfs(0, 0, 0, bc.prbs_per_slot, bc.prbs_per_slot, 0, 0.0);
        return order_slots_from_snap(best_picks, bc);
    }

    /* 7.1 `oarc_v5_mlp` (`225p`), `deep_mlp` (`909p`), `linear_idx_oarc_v5` (`40p`) */
    if (ps.kind == "oarc_v5_mlp" || ps.kind == "deep_mlp" || ps.kind == "linear_idx_oarc_v5") {
        const bool is_deep = (ps.kind == "deep_mlp");
        const bool is_lin = (ps.kind == "linear_idx_oarc_v5");
        const auto &th = ps.theta;
        const double prb_w = is_lin ? (0.08 * softplus_225(th[38])) : (is_deep ? (0.08 * softplus_909(th[907])) : (0.08 * softplus_225(th[223])));
        const double vq_w = ps.use_vq ? (is_lin ? softplus_225(th[39]) : (is_deep ? softplus_909(th[908]) : softplus_225(th[224]))) : 0.0;

        double max_debt = ps.use_vq ? bc.max_prot_debt : 0.0;
        const double starv_gate = 1.0 / (1.0 + 3.0 * std::max(0.0, max_debt));
        const double g_scale = 4.0 / (double)std::max(1, bc.max_grants_batch);
        const int32_t n_el_eff = std::max(1, (int32_t)std::llrint((double)n_elig * g_scale));
        const int32_t nx_eff = (int32_t)std::llrint((double)bc.next_tscai * g_scale);
        const double f17 = 0.5 * ((n_el_eff > 16) ? 2.0 : ((double)n_el_eff / 8.0)) + 0.5 * ((double)nx_eff / 4.0);

        struct OItem {
            int32_t u, eb, m_now, w_full, cap_wfull, ct, drift_act;
            bool needs_u0, tight_harq_ok, force_slot_sr;
            double base_u0, base_u1, lyap_u0, edf_urg, ct_bonus;
        };
        std::vector<OItem> items;
        items.reserve(n_elig);

        for (const auto &e : bc.elig) {
            const int32_t *wt = bc.wtab[e.m_now].data();
            const int32_t cap_full = wt[bc.prbs_per_slot];
            const double rem_ms = (double)e.rem_ns / 1000000.0;
            const double comp1 = (cap_full >= e.est_b) ? 1.0 : 0.0;
            const double f11 = (e.is_per && rem_ms < 4.65) ? 1.0 : 0.0;
            const double f12 = (comp1 > 0.5 && rem_ms >= 4.65 && rem_ms < 9.70) ? 1.0 : 0.0;
            const double f13 = (e.is_per && comp1 < 0.5 && rem_ms < 9.65) ? 1.0 : 0.0;
            const double f14 = (comp1 < 0.5 && rem_ms >= 9.65 && rem_ms <= 15.2) ? 1.0 : 0.0;
            const double f15 = ps.use_vq ? std::min(2.5, e.q_rc) : 0.0;
            const double f16 = (ps.use_vq && !e.is_per) ? (std::tanh(std::max(0.0, e.vq_starvation) / 2.0) * starv_gate) : 0.0;

            std::array<double, 18> f = {
                (e.cls_code == 0) ? 1.0 : 0.0, (e.cls_code == 1) ? 1.0 : 0.0, (e.cls_code == 2) ? 1.0 : 0.0,
                std::min(1.5, (double)e.est_b / 1000.0), std::clamp(rem_ms / 20.0, -0.5, 1.5),
                ((double)e.m_now - 5.0) / 11.0, (double)(e.m_now - e.m_bar) / 5.0, comp1,
                std::min(1.5, (double)cap_full / (double)e.est_b),
                std::min(0.99, (double)e.acked_since_empty / (double)e.nom_ip_b),
                (e.retry_debt_bytes > 0) ? 1.0 : 0.0,
                f11, f12, f13, f14, f15, f16, f17
            };

            double l_u0 = 0.0, l_u1 = 0.0, l_skip = 0.0;
            if (is_lin) {
                l_u0 = th[18]; l_u1 = th[37];
                for (int32_t j = 0; j < 18; ++j) { l_u0 += th[j] * f[j]; l_u1 += th[19 + j] * f[j]; }
            } else if (!is_deep) {
                std::array<double, 10> h{};
                for (int32_t r = 0; r < 10; ++r) {
                    double s = th[180 + r];
                    for (int32_t j = 0; j < 18; ++j) s += th[r * 18 + j] * f[j];
                    h[r] = std::tanh(s);
                }
                l_u0 = th[220]; l_u1 = th[221]; l_skip = th[222];
                for (int32_t r = 0; r < 10; ++r) {
                    l_u0 += th[190 + r] * h[r]; l_u1 += th[200 + r] * h[r]; l_skip += th[210 + r] * h[r];
                }
            } else {
                int32_t idx = 0;
                std::array<double, 24> h1{};
                for (int32_t j = 0; j < 24; ++j) {
                    double s = th[idx + 18];
                    for (int32_t i = 0; i < 18; ++i) s += th[idx + i] * f[i];
                    idx += 19; h1[j] = std::tanh(s);
                }
                std::array<double, 16> h2{};
                for (int32_t k = 0; k < 16; ++k) {
                    double s = th[idx + 24];
                    for (int32_t j = 0; j < 24; ++j) s += th[idx + j] * h1[j];
                    idx += 25; h2[k] = std::tanh(s);
                }
                double out3[3] = {0.0, 0.0, 0.0};
                for (int32_t m = 0; m < 3; ++m) {
                    double s = th[idx + 16];
                    for (int32_t k = 0; k < 16; ++k) s += th[idx + k] * h2[k];
                    idx += 17; out3[m] = s;
                }
                l_u0 = out3[0]; l_u1 = out3[1]; l_skip = out3[2];
            }

            bool uncomp = false, needs_u0 = false;
            if (e.is_per) {
                if (cap_full <= 0) uncomp = true;
                else if (cap_full >= e.est_b) { uncomp = rem_ms < 4.30; needs_u0 = (rem_ms >= 4.30 && rem_ms < 9.30); }
                else {
                    int32_t kf = (int32_t)std::floor((rem_ms - 4.30) / 5.0);
                    if (kf <= 0) uncomp = true;
                    else {
                        int32_t cf = 0; double rk = 1.0;
                        for (int32_t z = 0; z < kf; ++z) {
                            rk *= bc.temporal_rho;
                            int32_t mk = std::clamp((int32_t)std::llrint(rk * e.m_now + (1.0 - rk) * e.m_bar), bc.min_mcs, bc.max_mcs);
                            cf += bc.wtab[mk][bc.prbs_per_slot];
                        }
                        uncomp = (e.est_b - cap_full) > cf;
                    }
                }
            } else {
                uncomp = (f11 > 0.5 || f13 > 0.5);
                needs_u0 = (f12 > 0.5);
            }
            int32_t ct = 0;
            if (e.is_per && e.is_prot && !uncomp && ps.r_min >= 0 && e.r_hard >= 0) {
                int32_t rem_b = e.allowed_bud - e.pub_miss;
                if (rem_b <= e.r_hard) ct = (rem_b == 0) ? 3 : ((rem_b == 1) ? 2 : 1);
            }
            const double dl0 = l_u0 - l_skip;
            const double dl1 = (e.drift_act == 1) ? (std::max(l_u0, l_u1) - l_skip) : (l_u1 - l_skip);
            const double bu0 = (e.is_prot && dl0 >= 0.0) ? (4.0 * std::tanh(dl0 / 4.0)) : (bc.v_t * std::tanh(dl0 / bc.v_t));
            const double bu1 = (e.is_prot && dl1 >= 0.0) ? (4.0 * std::tanh(dl1 / 4.0)) : (bc.v_t * std::tanh(dl1 / bc.v_t));
            const double lyap = (ps.use_vq && vq_w > 0.0 && e.is_prot && !uncomp) ? (vq_w * e.q_rc) : 0.0;
            const int32_t wf = wtab_min_width(wt, e.est_b, bc.prbs_per_slot);
            const double edf_urg = (ct > 0) ? (-py_round2_from_ns(e.rem_ns)) : 0.0;
            items.push_back({e.ue_id, e.est_b, e.m_now, wf, wt[wf], ct, e.drift_act, needs_u0, false, true, bu0, bu1, lyap, edf_urg, 0.1 * ct});
        }

        std::vector<bool> used(items.size(), false);
        int32_t free_p[2] = {bc.prbs_per_slot, bc.prbs_per_slot}, cnt_p[2] = {0, 0};
        std::vector<std::pair<int32_t, int32_t>> raw_chosen;
        for (int32_t g = 0; g < bc.max_grants_batch; ++g) {
            std::tuple<int, int, int, int, double, int, double> best_k = {0, 0, 0, 0, 0.0, 0, 0.0};
            int32_t bi = -1, bp = -1, bw = 0;
            for (int32_t pos = 0; pos < 2; ++pos) {
                if (cnt_p[pos] >= bc.max_grants_slot || free_p[pos] <= 0) continue;
                for (size_t i = 0; i < items.size(); ++i) {
                    if (used[i]) continue;
                    const auto &c = items[i];
                    if (c.drift_act == 2 || (pos == 0 && c.drift_act == 1)) continue;
                    int32_t w = (free_p[pos] >= c.w_full) ? c.w_full : wtab_min_width(bc.wtab[c.m_now].data(), c.eb, free_p[pos]);
                    int32_t cap = bc.wtab[c.m_now][w];
                    if (cap <= 0) continue;
                    bool fin = cap >= c.eb;
                    double frac = fin ? 1.0 : ((double)cap / (double)c.eb);
                    bool is_lp1 = (c.drift_act == 1);
                    double g_pos = (pos == 0) ? (fin ? 1.0 : 0.85) : (fin ? (is_lp1 ? 1.0 : (c.needs_u0 ? 0.0 : 0.75)) : 1.0);
                    double bu = (pos == 0) ? c.base_u0 : c.base_u1;
                    double sc = bu * (0.35 + 0.65 * frac) - prb_w * ((double)w * inv_prb) + c.lyap_u0 * g_pos;
                    std::tuple<int, int, int, int, double, int, double> key;
                    if (c.ct > 0 && !(pos == 1 && c.needs_u0)) {
                        int sp = (pos == 0) ? (fin ? 1 : 0) : (((is_lp1 && fin) || !fin) ? 1 : 0);
                        key = {1, (pos == 0 && c.needs_u0) ? 1 : 0, (c.ct == 3) ? 1 : 0, 0, c.edf_urg, sp, sc + c.ct_bonus};
                    } else {
                        key = {0, 0, 0, 0, 0.0, 0, sc};
                    }
                    if (key > best_k) { best_k = key; bi = (int32_t)i; bp = pos; bw = w; }
                }
            }
            if (bi < 0) break;
            used[bi] = true; free_p[bp] -= bw; cnt_p[bp] += 1;
            raw_chosen.push_back({items[bi].u, bp});
        }
        return order_slots_from_snap(raw_chosen, bc);
    }

    /* 7.2 `lgqp_qmix_2tier` (`326p`) */
    if (ps.kind == "lgqp_qmix_2tier") {
        const auto &th = ps.theta;
        double load_n = std::min(1.5, (double)n_elig / (double)std::max(1, 2 * bc.max_grants_batch));
        double w_dpp = softplus_225(th[325]);
        struct QAgentOut { int32_t u, eb, m_now, ct, drift_act; bool needs_u0; std::array<double, 5> q; double vq_d, edf_urg; };
        std::vector<QAgentOut> agents;
        agents.reserve(n_elig);
        for (const auto &e : bc.elig) {
            const int32_t *wt = bc.wtab[e.m_now].data();
            const int32_t cap_full = wt[bc.prbs_per_slot];
            double rem_ms = (double)e.rem_ns / 1000000.0;
            double ql = e.has_q_lyap ? e.q_lyap : e.q_rc;
            std::array<double, 10> x = {
                (e.cls_code == 0) ? 1.0 : 0.0, (e.cls_code == 1) ? 1.0 : 0.0, (e.cls_code == 2) ? 1.0 : 0.0,
                std::min(1.5, (double)e.est_b / 1000.0), std::clamp(rem_ms / 20.0, -0.5, 1.5),
                ((double)e.m_now - 5.0) / 11.0, (e.retry_debt_bytes > 0) ? 1.0 : 0.0,
                std::min(3.0, std::max(0.0, ql)),
                e.is_per ? 0.0 : std::min(2.0, std::max(0.0, e.vq_starvation) / 4.0), load_n
            };
            std::array<double, 20> h{};
            for (int32_t r = 0; r < 20; ++r) {
                double s = th[200 + r];
                for (int32_t j = 0; j < 10; ++j) s += th[r * 10 + j] * x[j];
                h[r] = std::tanh(s);
            }
            std::array<double, 5> qv{};
            for (int32_t a = 0; a < 5; ++a) {
                double s = th[320 + a];
                for (int32_t r = 0; r < 20; ++r) s += th[220 + a * 20 + r] * h[r];
                qv[a] = s;
            }
            bool uncomp = false, needs_u0 = false;
            if (ps.r_min >= 0) {
                if (e.is_per) {
                    if (cap_full <= 0) uncomp = true;
                    else if (cap_full >= e.est_b) { uncomp = rem_ms < 4.30; needs_u0 = (rem_ms >= 4.30 && rem_ms < 9.30); }
                    else {
                        int32_t kf = (int32_t)std::floor((rem_ms - 4.30) / 5.0);
                        if (kf <= 0) uncomp = true;
                        else {
                            int32_t cf = 0; double rk = 1.0;
                            for (int32_t z = 0; z < kf; ++z) {
                                rk *= bc.temporal_rho;
                                int32_t mk = std::clamp((int32_t)std::llrint(rk * e.m_now + (1.0 - rk) * e.m_bar), bc.min_mcs, bc.max_mcs);
                                cf += bc.wtab[mk][bc.prbs_per_slot];
                            }
                            uncomp = (e.est_b - cap_full) > cf;
                        }
                    }
                } else {
                    needs_u0 = (cap_full >= e.est_b && rem_ms >= 4.65 && rem_ms < 9.70);
                }
            }
            int32_t ct = 0;
            if (e.is_per && e.is_prot && !uncomp && ps.r_min >= 0 && e.r_hard >= 0) {
                int32_t rem_b = e.allowed_bud - e.pub_miss;
                if (rem_b <= e.r_hard) ct = (rem_b == 0) ? 3 : ((rem_b == 1) ? 2 : 1);
            }
            double edf_urg = (ct > 0) ? (-py_round2_from_ns(e.rem_ns)) : 0.0;
            agents.push_back({e.ue_id, e.est_b, e.m_now, ct, (ps.r_min >= 0) ? e.drift_act : 0, needs_u0, qv, e.is_prot ? (w_dpp * ql) : 0.0, edf_urg});
        }
        std::vector<bool> used(agents.size(), false);
        int32_t free_p[2] = {bc.prbs_per_slot, bc.prbs_per_slot}, cnt_p[2] = {0, 0};
        std::vector<std::pair<int32_t, int32_t>> raw_chosen;
        for (int32_t g = 0; g < bc.max_grants_batch; ++g) {
            std::tuple<int, int, int, int, double, int, double> best_k = {0, 0, 0, 0, 0.0, 0, 0.0};
            int32_t bi = -1, bp = -1, bw = 0;
            for (int32_t pos = 0; pos < 2; ++pos) {
                if (cnt_p[pos] >= bc.max_grants_slot || free_p[pos] <= 0) continue;
                for (size_t i = 0; i < agents.size(); ++i) {
                    if (used[i]) continue;
                    const auto &ag = agents[i];
                    if (ag.drift_act == 2 || (pos == 0 && ag.drift_act == 1)) continue;
                    int32_t w = wtab_min_width(bc.wtab[ag.m_now].data(), ag.eb, free_p[pos]);
                    int32_t cap = bc.wtab[ag.m_now][w];
                    if (w <= 0 || cap <= 0) continue;
                    bool fin = cap >= ag.eb;
                    int32_t act = fin ? (1 + pos) : (3 + pos);
                    double frac = fin ? 1.0 : ((double)cap / (double)ag.eb);
                    double sc = (ag.q[act] - ag.q[0]) + ag.vq_d * frac - 0.04 * ((double)w * inv_prb);
                    std::tuple<int, int, int, int, double, int, double> key;
                    if (ag.ct > 0 && !(pos == 1 && ag.needs_u0)) {
                        bool is_lp1 = (ag.drift_act == 1);
                        int sp = (pos == 0) ? (fin ? 1 : 0) : (((is_lp1 && fin) || !fin) ? 1 : 0);
                        key = {1, (pos == 0 && ag.needs_u0) ? 1 : 0, (ag.ct == 3) ? 1 : 0, 0, ag.edf_urg, sp, sc + 0.1 * ag.ct};
                    } else {
                        if (sc <= 0.0) continue;
                        key = {0, 0, 0, 0, 0.0, 0, sc};
                    }
                    if (key > best_k) { best_k = key; bi = (int32_t)i; bp = pos; bw = w; }
                }
            }
            if (bi < 0) break;
            used[bi] = true; free_p[bp] -= bw; cnt_p[bp] += 1;
            raw_chosen.push_back({agents[bi].u, bp});
        }
        return order_slots_from_snap(raw_chosen, bc);
    }

    /* 7.3 `cg_type1_pf` */
    if (ps.kind == "cg_type1_pf") {
        struct CgProt { int32_t prio, retx_ord; double rem_ms; int32_t u; bool needs_u0, fin_full; };
        struct AsyncPf { double neg_sc; int32_t u; };
        std::vector<CgProt> cg_prot;
        std::vector<AsyncPf> async_pf;
        for (const auto &e : bc.elig) {
            if (e.est_b <= 0) continue;
            double rem_ms = (double)e.rem_ns / 1000000.0;
            int32_t cap_full = bc.wtab[e.m_now][bc.prbs_per_slot];
            if (e.is_per && e.is_prot) {
                bool uncomp = false, needs_u0 = false;
                if (cap_full <= 0) uncomp = true;
                else if (cap_full >= e.est_b) { uncomp = rem_ms < 4.30; needs_u0 = (rem_ms >= 4.30 && rem_ms < 9.30); }
                else {
                    int32_t m_nxt = std::clamp((int32_t)std::llrint(bc.temporal_rho * e.m_now + (1.0 - bc.temporal_rho) * e.m_bar), bc.min_mcs, bc.max_mcs);
                    int32_t cap_nxt = bc.wtab[m_nxt][bc.prbs_per_slot];
                    int32_t rem_after = e.est_b - cap_full;
                    if (rem_after <= cap_nxt) uncomp = rem_ms < 9.30;
                    else uncomp = (rem_ms < 14.30) || (rem_after > 2 * cap_nxt);
                }
                if (uncomp) continue;
                bool fin_full = cap_full >= e.est_b;
                bool is_plc = (e.cls_code == 0);
                bool is_retx = (e.retry_debt_bytes > 0);
                int32_t prio = (needs_u0 || (is_plc && is_retx)) ? 0 : (is_plc ? 1 : 2);
                cg_prot.push_back({prio, is_retx ? 0 : 1, rem_ms, e.ue_id, needs_u0, fin_full});
            } else {
                double b_per_prb = (double)bc.wtab[e.m_now][std::min(10, bc.prbs_per_slot)] / 10.0;
                double pf_sc = b_per_prb / std::max(5.0, e.ema_rate);
                double urg = 15.0 / std::max(4.5, rem_ms);
                async_pf.push_back({-pf_sc * urg, e.ue_id});
            }
        }
        std::sort(cg_prot.begin(), cg_prot.end(), [](const CgProt &a, const CgProt &b) {
            return std::tie(a.prio, a.retx_ord, a.rem_ms, a.u) < std::tie(b.prio, b.retx_ord, b.rem_ms, b.u);
        });
        std::sort(async_pf.begin(), async_pf.end(), [](const AsyncPf &a, const AsyncPf &b) {
            return std::tie(a.neg_sc, a.u) < std::tie(b.neg_sc, b.u);
        });

        std::vector<bool> used_u(bc.num_ues, false);
        int32_t free_p[2] = {bc.prbs_per_slot, bc.prbs_per_slot}, cnt_p[2] = {0, 0};
        std::vector<std::pair<int32_t, int32_t>> raw_chosen;
        std::vector<int32_t> served_b(bc.num_ues, 0);
        auto find_e = [&](int32_t uid) -> const BatchUeSnap * {
            for (const auto &x : bc.elig) if (x.ue_id == uid) return &x;
            return nullptr;
        };
        auto try_place = [&](int32_t u, const std::vector<int32_t> &prefs) {
            if (used_u[u] || (int32_t)raw_chosen.size() >= bc.max_grants_batch) return;
            const BatchUeSnap *ep = find_e(u);
            if (!ep) return;
            for (int32_t pos : prefs) {
                if (cnt_p[pos] >= bc.max_grants_slot || free_p[pos] <= 0) continue;
                int32_t w = wtab_min_width(bc.wtab[ep->m_now].data(), ep->est_b, free_p[pos]);
                int32_t cap = bc.wtab[ep->m_now][w];
                if (w <= 0 || cap <= 0) continue;
                raw_chosen.push_back({u, pos});
                used_u[u] = true; cnt_p[pos] += 1; free_p[pos] -= w;
                served_b[u] = std::min(ep->est_b, cap);
                return;
            }
        };
        for (const auto &c : cg_prot) {
            if (c.needs_u0) try_place(c.u, {0});
            else if (c.fin_full) try_place(c.u, {0, 1});
            else try_place(c.u, {1, 0});
        }
        for (const auto &a : async_pf) try_place(a.u, {0, 1});
        if (ema_update_out && (int32_t)ema_update_out->size() == bc.num_ues) {
            for (int32_t u = 0; u < bc.num_ues; ++u) {
                UeClassInfo ci = get_ue_class_info(u, bc.num_ues);
                if (!ci.is_protected) (*ema_update_out)[u] = 0.95 * (*ema_update_out)[u] + 0.05 * (double)served_b[u];
            }
        }
        return order_slots_from_snap(raw_chosen, bc);
    }

    /* 7.4 `fixed_plc_pure_vqdpp` */
    if (ps.kind == "fixed_plc_pure_vqdpp") {
        const double v_async  = (ps.hyper.size() > 0) ? ps.hyper[0] : 1.80;
        const double base_vis = (ps.hyper.size() > 2) ? ps.hyper[2] : 1.50;
        const double w_vis    = (ps.hyper.size() > 4) ? ps.hyper[4] : 12.0;
        const double w_fair   = (ps.hyper.size() > 5) ? ps.hyper[5] : 0.60;
        const double prb_pen  = (ps.hyper.size() > 6) ? ps.hyper[6] : 0.015;
        const double v_scale  = bc.v_t / 4.0;
        const double gate_starv = 1.0 / (1.0 + 3.0 * std::max(0.0, bc.max_prot_debt));

        struct PlcCand { double rem_ms; int32_t u, pref_pos, w, m_now, eb; };
        struct ResPre { int32_t u, cls_code, eb, m_now, ct, drift_act; int64_t rem_ns; double rem_ms, q_rc, starv; bool is_per, is_prot, uncomp, needs_u0; int32_t retry_b; };
        std::vector<PlcCand> plc_cands;
        std::vector<ResPre> res_pre;

        for (const auto &e : bc.elig) {
            if (e.est_b <= 0) continue;
            const int32_t *wt = bc.wtab[e.m_now].data();
            const int32_t cap_full = wt[bc.prbs_per_slot];
            const double rem_ms = (double)e.rem_ns / 1000000.0;
            bool uncomp = false, needs_u0 = false;
            int32_t ct = 0;
            if (e.is_per && e.is_prot) {
                if (cap_full <= 0) uncomp = true;
                else if (cap_full >= e.est_b) { uncomp = rem_ms < 4.30; needs_u0 = (rem_ms >= 4.30 && rem_ms < 9.30); }
                else {
                    int32_t kf = (int32_t)std::floor((rem_ms - 4.30) / 5.0);
                    if (kf <= 0) uncomp = true;
                    else {
                        int32_t cf = 0; double rk = 1.0;
                        for (int32_t z = 0; z < kf; ++z) {
                            rk *= bc.temporal_rho;
                            int32_t mk = std::clamp((int32_t)std::llrint(rk * e.m_now + (1.0 - rk) * e.m_bar), bc.min_mcs, bc.max_mcs);
                            cf += bc.wtab[mk][bc.prbs_per_slot];
                        }
                        uncomp = (e.est_b - cap_full) > cf;
                    }
                }
                if (e.drift_act == 2) continue;
                if (e.cls_code == 0) {
                    if (!uncomp) {
                        int32_t w = wtab_min_width(wt, e.est_b, bc.prbs_per_slot);
                        if (w > 0) plc_cands.push_back({rem_ms, e.ue_id, (e.drift_act == 1) ? 1 : 0, w, e.m_now, e.est_b});
                    }
                    continue;
                }
                if (!uncomp && ps.r_min >= 0 && e.r_hard >= 0) {
                    int32_t rem_b = e.allowed_bud - e.pub_miss;
                    if (rem_b <= e.r_hard) ct = (rem_b == 0) ? 3 : ((rem_b == 1) ? 2 : 1);
                }
            }
            res_pre.push_back({e.ue_id, e.cls_code, e.est_b, e.m_now, ct, e.drift_act, e.rem_ns, rem_ms, e.q_rc, e.vq_starvation, e.is_per, e.is_prot, uncomp, needs_u0, e.retry_debt_bytes});
        }
        std::sort(plc_cands.begin(), plc_cands.end(), [](const PlcCand &a, const PlcCand &b) {
            return std::tie(a.rem_ms, a.u) < std::tie(b.rem_ms, b.u);
        });
        std::vector<bool> used_u(bc.num_ues, false);
        int32_t free_p[2] = {bc.prbs_per_slot, bc.prbs_per_slot}, cnt_p[2] = {0, 0};
        std::vector<std::pair<int32_t, int32_t>> raw_chosen;
        for (const auto &p : plc_cands) {
            if ((int32_t)raw_chosen.size() >= bc.max_grants_batch) break;
            bool placed = false;
            std::vector<int32_t> prefs = (p.pref_pos == 0) ? std::vector<int32_t>{0, 1} : std::vector<int32_t>{1};
            for (int32_t pos : prefs) {
                if (cnt_p[pos] < bc.max_grants_slot && free_p[pos] >= p.w) {
                    raw_chosen.push_back({p.u, pos}); used_u[p.u] = true; cnt_p[pos] += 1; free_p[pos] -= p.w; placed = true; break;
                }
            }
            if (!placed) {
                for (int32_t pos : {0, 1}) {
                    if (cnt_p[pos] < bc.max_grants_slot && free_p[pos] > 0) {
                        int32_t wp = wtab_min_width(bc.wtab[p.m_now].data(), p.eb, free_p[pos]);
                        if (wp > 0) { raw_chosen.push_back({p.u, pos}); used_u[p.u] = true; cnt_p[pos] += 1; free_p[pos] -= wp; break; }
                    }
                }
            }
        }
        while ((int32_t)raw_chosen.size() < bc.max_grants_batch) {
            std::tuple<int, int, int, int, double, int, double> best_k = {0, 0, 0, 0, 0.0, 0, -1e9};
            int32_t bu = -1, bp = -1, bw = 0;
            for (int32_t pos = 0; pos < 2; ++pos) {
                if (cnt_p[pos] >= bc.max_grants_slot || free_p[pos] <= 0) continue;
                for (const auto &r : res_pre) {
                    if (used_u[r.u] || r.drift_act == 2 || (r.drift_act == 1 && pos == 0)) continue;
                    int32_t w = wtab_min_width(bc.wtab[r.m_now].data(), r.eb, free_p[pos]);
                    int32_t cap = bc.wtab[r.m_now][w];
                    if (w <= 0 || cap <= 0) continue;
                    bool fin = cap >= r.eb;
                    double frac = std::min(1.0, (double)cap / (double)std::max(1, r.eb));
                    double urg = std::min(2.4, 15.0 / std::max(4.0, r.rem_ms));
                    std::tuple<int, int, int, int, double, int, double> key;
                    if (r.is_prot && r.is_per) {
                        if (r.uncomp || (pos == 1 && r.needs_u0)) continue;
                        double qw = base_vis + w_vis * r.q_rc;
                        if (r.retry_b > 0) qw *= 1.30;
                        double g_pos = fin ? ((pos == 0) ? 1.0 : 0.75) : ((pos == 1) ? 1.0 : 0.85);
                        double sc = qw * g_pos * (0.40 + 0.60 * frac) * (0.6 + 0.4 * urg) - prb_pen * (double)w;
                        if (r.ct > 0) {
                            int sp = ((pos == 0 && fin) || (pos == 1 && !fin)) ? 1 : 0;
                            key = {1, (pos == 0 && r.needs_u0) ? 1 : 0, (r.ct == 3) ? 1 : 0, 0, -py_round2_from_ns(r.rem_ns), sp, sc + 0.1 * r.ct};
                        } else key = {0, 0, 0, 0, 0.0, 0, sc};
                    } else {
                        if (fin && r.rem_ms < ((pos == 0) ? 4.65 : 9.65)) continue;
                        double starv = 2.0 * std::tanh(r.starv / 2.0) * gate_starv;
                        double sc = (v_async * v_scale) * (1.0 + w_fair * starv) * urg * (0.35 + 0.65 * frac) * ((pos == 0) ? 1.0 : 0.85) - prb_pen * (double)w;
                        key = {0, 0, 0, 0, 0.0, 0, sc};
                    }
                    if (key > best_k) { best_k = key; bu = r.u; bp = pos; bw = w; }
                }
            }
            if (bu < 0) break;
            used_u[bu] = true; free_p[bp] -= bw; cnt_p[bp] += 1;
            raw_chosen.push_back({bu, bp});
        }
        return order_slots_from_snap(raw_chosen, bc);
    }

    return {};
}

/* 8. Minimal Self-Contained JSON Parser */
static void skip_ws(const std::string &s, size_t &i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i;
}

static std::string parse_json_str(const std::string &s, size_t &i) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '"') return "";
    ++i;
    std::string out;
    while (i < s.size() && s[i] != '"') {
        if (s[i] == '\\' && i + 1 < s.size()) ++i;
        out.push_back(s[i++]);
    }
    if (i < s.size() && s[i] == '"') ++i;
    return out;
}

static double parse_json_num(const std::string &s, size_t &i) {
    skip_ws(s, i);
    size_t start = i;
    while (i < s.size() && (std::isdigit((unsigned char)s[i]) || s[i] == '-' || s[i] == '+' || s[i] == '.' || s[i] == 'e' || s[i] == 'E')) ++i;
    return std::strtod(s.substr(start, i - start).c_str(), nullptr);
}

static bool parse_json_bool(const std::string &s, size_t &i) {
    skip_ws(s, i);
    if (s.compare(i, 4, "true") == 0) { i += 4; return true; }
    if (s.compare(i, 5, "false") == 0) { i += 5; return false; }
    return false;
}

static std::vector<double> parse_json_num_arr(const std::string &s, size_t &i) {
    std::vector<double> v;
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '[') return v;
    ++i;
    while (i < s.size()) {
        skip_ws(s, i);
        if (i < s.size() && s[i] == ']') { ++i; break; }
        v.push_back(parse_json_num(s, i));
        skip_ws(s, i);
        if (i < s.size() && s[i] == ',') ++i;
    }
    return v;
}

static PolicySpec parse_policy_obj(const std::string &s, size_t &i) {
    PolicySpec ps;
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '{') return ps;
    ++i;
    while (i < s.size()) {
        skip_ws(s, i);
        if (i < s.size() && s[i] == '}') { ++i; break; }
        std::string key = parse_json_str(s, i);
        skip_ws(s, i);
        if (i < s.size() && s[i] == ':') ++i;
        if (key == "arm") ps.arm = parse_json_str(s, i);
        else if (key == "seed") ps.seed = (int32_t)parse_json_num(s, i);
        else if (key == "kind") ps.kind = parse_json_str(s, i);
        else if (key == "use_vq") ps.use_vq = parse_json_bool(s, i);
        else if (key == "use_oarc_la") ps.use_oarc_la = parse_json_bool(s, i);
        else if (key == "r_min") ps.r_min = (int32_t)parse_json_num(s, i);
        else if (key == "r_stress") ps.r_stress = (int32_t)parse_json_num(s, i);
        else if (key == "mode_code") ps.mode_code = (int32_t)parse_json_num(s, i);
        else if (key == "mask_class_id") ps.mask_class_id = (int32_t)parse_json_num(s, i);
        else if (key == "fixed_risk_s") ps.fixed_risk_s = parse_json_num(s, i);
        else if (key == "eta_pred") ps.eta_pred = parse_json_num(s, i);
        else if (key == "theta") ps.theta = parse_json_num_arr(s, i);
        else if (key == "hyper") ps.hyper = parse_json_num_arr(s, i);
        skip_ws(s, i);
        if (i < s.size() && s[i] == ',') ++i;
    }
    return ps;
}

static std::vector<PolicySpec> load_exported_policies(const std::string &path) {
    std::ifstream ifs(path);
    std::stringstream buffer;
    buffer << ifs.rdbuf();
    std::string s = buffer.str();
    std::vector<PolicySpec> out;
    size_t i = s.find('[');
    if (i == std::string::npos) return out;
    ++i;
    while (i < s.size()) {
        skip_ws(s, i);
        if (i >= s.size() || s[i] == ']') break;
        if (s[i] == '{') out.push_back(parse_policy_obj(s, i));
        skip_ws(s, i);
        if (i < s.size() && s[i] == ',') ++i;
    }
    return out;
}

static std::vector<SyncEpisodeInput> load_sync_episodes(const std::string &path, int32_t num_ues) {
    std::ifstream ifs(path);
    std::stringstream buffer;
    buffer << ifs.rdbuf();
    std::string s = buffer.str();
    std::vector<SyncEpisodeInput> out;
    size_t i = s.find('[');
    if (i == std::string::npos) return out;
    ++i;
    while (i < s.size()) {
        skip_ws(s, i);
        if (i >= s.size() || s[i] == ']') break;
        if (s[i] == '{') {
            ++i;
            SyncEpisodeInput se;
            while (i < s.size()) {
                skip_ws(s, i);
                if (i < s.size() && s[i] == '}') { ++i; break; }
                std::string k = parse_json_str(s, i);
                skip_ws(s, i);
                if (i < s.size() && s[i] == ':') ++i;
                if (k == "ep_id") se.ep_id = (int32_t)parse_json_num(s, i);
                else if (k == "mean_sinr_db") se.mean_sinr_db = parse_json_num_arr(s, i);
                else if (k == "subband_flat") {
                    auto flat = parse_json_num_arr(s, i);
                    int32_t nb = (int32_t)(flat.size() / std::max<size_t>(1, (size_t)num_ues * 6ULL));
                    se.subband_sinr_db.assign(num_ues, std::vector<std::array<double, 6>>(nb));
                    for (int32_t u = 0; u < num_ues; ++u) {
                        for (int32_t b = 0; b < nb; ++b) {
                            for (int32_t sb = 0; sb < 6; ++sb) {
                                se.subband_sinr_db[u][b][sb] = flat[((size_t)u * nb + b) * 6ULL + sb];
                            }
                        }
                    }
                } else if (k == "cqi_flat") {
                    auto flat = parse_json_num_arr(s, i);
                    int32_t nb = (int32_t)(flat.size() / std::max<size_t>(1, (size_t)num_ues));
                    se.cqi_obs_db.assign(num_ues, std::vector<double>(nb, 0.0));
                    for (int32_t u = 0; u < num_ues; ++u) {
                        for (int32_t b = 0; b < nb; ++b) se.cqi_obs_db[u][b] = flat[(size_t)u * nb + b];
                    }
                } else if (k == "arrivals_flat") {
                    auto flat = parse_json_num_arr(s, i);
                    for (size_t z = 0; z + 5 < flat.size(); z += 6) {
                        se.arrivals.push_back({
                            (int64_t)flat[z], (int64_t)flat[z + 1],
                            (int32_t)flat[z + 2], (int32_t)flat[z + 3],
                            (int32_t)flat[z + 4], (int32_t)flat[z + 5]
                        });
                    }
                } else if (k == "crc_draws") {
                    se.crc_draws = parse_json_num_arr(s, i);
                }
                skip_ws(s, i);
                if (i < s.size() && s[i] == ',') ++i;
            }
            out.push_back(std::move(se));
        }
        skip_ws(s, i);
        if (i < s.size() && s[i] == ',') ++i;
    }
    return out;
}

/* 9. Stateful Runtime Wrapper Around `decide_grants_on_snap` */
struct PolicyRuntime {
    const PolicySpec *spec = nullptr;
    int32_t num_ues = 16;
    double n_ewma = 0.0, s_ewma = 0.0, last_excess_bler = 0.0, cusum_stat = 0.0, cusum_stat_16 = 0.0;
    bool stress_latched = false;
    std::vector<double> q_rc, eps_buf, ue_nack_ewma, ema_rate;
    std::vector<int32_t> last_comp, last_miss, allowed_bud, prev_done, prev_ret, retx_prev;

    void init(const PolicySpec &ps, int32_t n_u, int64_t ep_dur_ns, int32_t plc_override = -1) {
        spec = &ps;
        num_ues = n_u;
        n_ewma = 0.0; s_ewma = 0.0; last_excess_bler = 0.0; cusum_stat = 0.0; cusum_stat_16 = 0.0; stress_latched = false;
        q_rc.assign(n_u, 0.0);
        eps_buf.assign(n_u, 0.0);
        /* Exact match to Python `CrossLayerCausalFrontendV45.reset()`: target-BLER prior `0.10`! */
        ue_nack_ewma.assign(n_u, 0.10);
        ema_rate.assign(n_u, 40.0);
        last_comp.assign(n_u, 0);
        last_miss.assign(n_u, 0);
        allowed_bud.assign(n_u, 0);
        prev_done.assign(n_u, 0);
        prev_ret.assign(n_u, 0);
        retx_prev.assign(n_u, 0);

        for (int32_t u = 0; u < n_u; ++u) {
            UeClassInfo ci = get_ue_class_info(u, n_u, plc_override);
            if (ci.is_periodic && ci.is_protected) {
                int32_t n_per = std::max(1, (int32_t)(ep_dur_ns / ci.period_ns));
                allowed_bud[u] = (int32_t)std::floor((1.0 - ci.sla_target) * (double)n_per + 1e-9);
                double p_miss = 1.0 - ci.sla_target;
                double se = std::sqrt(std::max(1e-9, p_miss * (1.0 - p_miss) / (double)n_per));
                eps_buf[u] = std::max(0.002, p_miss - 1.28 * se);
            }
        }
    }

    std::vector<uint64_t> batch_lat_ns;
    bool record_lat = false;

    std::vector<std::pair<int32_t, int32_t>> select_grants(
        int32_t batch, int64_t cut_ns, const std::vector<GnbUeLedger> &ledgers,
        IndepCppSubbandChannel &ch, const SimRegimeSpec &rg
    ) {
        ch.flush_olla(cut_ns);
        const int32_t eff_r_min = rg.force_raw_unshielded ? -1 : spec->r_min;
        const int32_t eff_r_stress = rg.force_raw_unshielded ? -1 : spec->r_stress;

        int32_t d_done_all = 0, d_nack_all = 0;
        for (int32_t u = 0; u < num_ues; ++u) {
            const auto &st = ledgers[u];
            int32_t cd = st.issued - (int32_t)st.inflight.size();
            int32_t dtb = std::max(0, cd - prev_done[u]);
            int32_t exp_r = std::max(0, prev_ret[u] - retx_prev[u]);
            int32_t dn = std::clamp(st.retry_pending_cnt - exp_r, 0, dtb);
            d_done_all += dtb; d_nack_all += dn;
            if (dtb > 0) {
                double a = 1.0 - std::pow(0.88, dtb);
                ue_nack_ewma[u] = (1.0 - a) * ue_nack_ewma[u] + a * ((double)dn / (double)dtb);
            }
            if (st.spec.is_periodic && st.spec.is_protected) {
                int32_t dc = st.pub_comp_periods - last_comp[u];
                int32_t dm = st.pub_miss_periods - last_miss[u];
                if (dc > 0 || dm > 0) {
                    last_comp[u] = st.pub_comp_periods;
                    last_miss[u] = st.pub_miss_periods;
                    q_rc[u] = std::max(0.0, q_rc[u] + (double)dm - eps_buf[u] * (double)(dc + dm));
                }
            }
        }
        n_ewma = 0.96 * n_ewma + (double)d_done_all;
        s_ewma = 0.96 * s_ewma + (double)d_nack_all;
        if (d_done_all > 0) {
            cusum_stat = std::clamp(
                cusum_stat + (double)d_nack_all * std::log(2.0) + (double)(d_done_all - d_nack_all) * std::log(8.0 / 9.0),
                0.0, 10.0
            );
            double c16_max = (spec && spec->hyper.size() > 19 && spec->hyper[19] > 0.0) ? spec->hyper[19] : 10.0;
            cusum_stat_16 = std::clamp(
                cusum_stat_16 + (double)d_nack_all * std::log(0.16 / 0.10) + (double)(d_done_all - d_nack_all) * std::log(0.84 / 0.90),
                0.0, c16_max
            );
        }
        double b_hat = (s_ewma + 1.2) / (n_ewma + 12.0);
        last_excess_bler = std::max(0.0, b_hat - 0.10);
        double nu = (n_ewma + 12.0) * 0.10 * 0.90;
        double l_inv = std::log(1.0 / 0.12);
        double hb = 0.90 * l_inv / 3.0;
        double eb_rad = hb + std::sqrt(hb * hb + 2.0 * nu * l_inv);
        bool raw_stress = ((s_ewma + 1.2) - 0.10 * (n_ewma + 12.0)) > eb_rad;
        if (raw_stress) stress_latched = true;
        else if (((s_ewma + 1.2) - 0.10 * (n_ewma + 12.0)) < 0.25 * eb_rad) stress_latched = false;

        double max_q = 0.0;
        for (int32_t u = 0; u < num_ues; ++u) if (ledgers[u].spec.is_protected && q_rc[u] > max_q) max_q = q_rc[u];
        double theta_risk = std::clamp(2.2 * last_excess_bler + 0.35 * max_q, 0.0, 4.0);
        double v_t = std::max(1.25, 4.0 * std::exp(-0.55 * std::max(0.0, theta_risk - 0.08)));

        bool is_v91_kind = (spec->kind == "predvq_v9_1_mlp" || spec->kind == "linear_idx_v9_1" || spec->kind == "hard_plc_predvq_v9_1");
        bool is_v9_kind = (spec->kind == "predvq_v9_mlp" || spec->kind == "linear_idx_v9" || spec->kind == "hard_plc_predvq_v9");
        bool is_v8_kind = (spec->kind == "predvq_v8_mlp" || spec->kind == "linear_idx_v8" || spec->kind == "hard_plc_predvq_v8");
        bool uses_la = !rg.is_exogenous_impulse && (
            is_v91_kind || is_v9_kind || is_v8_kind || spec->kind == "causal_exact_1batch_bnb" || spec->kind == "oarc_v5_mlp"
            || spec->kind == "deep_mlp" || spec->kind == "linear_idx_oarc_v5"
            || spec->kind == "fixed_plc_pure_vqdpp" || spec->use_oarc_la
        );
        bool la_uses_vq = spec->use_vq && (spec->mode_code != 2);
        for (int32_t u = 0; u < num_ues; ++u) {
            if (uses_la && ledgers[u].spec.is_periodic && ledgers[u].spec.is_protected) {
                bool is_cpt = ledgers[u].spec.nom_dl_ns <= 20 * MS;
                double u_exc = std::max(0.0, ue_nack_ewma[u] - 0.10);
                double qu = la_uses_vq ? std::min(2.0, q_rc[u]) : 0.0;
                double dyn_off = 1.35 * (-24.0 * last_excess_bler - 20.0 * u_exc - 2.0 * qu);
                ch.la_off_db[u] = (dyn_off < -0.25) ? std::max(-5.5, dyn_off) : 0.0;
                ch.la_floor_mcs[u] = std::max(rg.min_mcs, is_cpt ? 0 : 3);
            } else {
                ch.la_off_db[u] = 0.0;
                ch.la_floor_mcs[u] = rg.min_mcs;
            }
        }

        BatchCtxSnap bc;
        bc.batch = batch;
        bc.num_ues = num_ues;
        bc.prbs_per_slot = rg.prbs_per_slot;
        bc.max_grants_slot = rg.max_grants_slot;
        bc.max_grants_batch = rg.max_grants_batch;
        bc.min_mcs = rg.min_mcs;
        bc.max_mcs = rg.max_mcs;
        bc.temporal_rho = ch.temporal_rho;
        bc.v_t = v_t;
        bc.b_hat = b_hat;
        double max_la_db = 0.0;
        for (int32_t u = 0; u < num_ues; ++u) {
            if (ledgers[u].spec.is_protected) max_la_db = std::max(max_la_db, -ch.la_off_db[u]);
        }
        bc.last_excess_bler = last_excess_bler;
        bc.risk_s = (spec->fixed_risk_s >= 0.0) ? spec->fixed_risk_s : std::min(
            1.50, std::max(0.0, 1.35 * (cusum_stat - 3.0)) + std::max(0.0, 0.90 * (max_la_db - 0.5))
        );
        double v9_max_q = max_q;
        if (is_v9_kind || is_v91_kind) {
            bool use_cw = (spec->hyper.size() > 0) ? (spec->hyper[0] > 0.5) : true;
            bool split_bp = (spec->hyper.size() > 1) ? (spec->hyper[1] > 0.5) : true;
            double cw_exp = (spec->hyper.size() > 4) ? spec->hyper[4] : 0.50;
            v9_max_q = 0.0;
            for (int32_t u = 0; u < num_ues; ++u) {
                if (ledgers[u].spec.is_protected) {
                    double om_q = v9_backlog_weight(use_cw, split_bp, cw_exp, ledgers[u].spec.sla_target);
                    v9_max_q = std::max(v9_max_q, q_rc[u] * om_q);
                }
            }
        }
        bc.max_prot_debt = (is_v9_kind || is_v91_kind) ? v9_max_q : max_q;
        if (is_v91_kind && spec->hyper.size() > 18 && spec->hyper[18] > 0.0) {
            double vt_la_th = spec->hyper[17], vt_la_gn = spec->hyper[18];
            double sum_la = 0.0; int32_t cnt_la = 0;
            for (int32_t j = 0; j < num_ues; ++j) {
                if (ledgers[j].spec.is_protected) { sum_la += std::max(0.0, -ch.la_off_db[j]); ++cnt_la; }
            }
            double avg_la = (cnt_la > 0) ? (sum_la / (double)cnt_la) : 0.0;
            if (avg_la > vt_la_th) {
                double th_unm = std::min(4.0, 2.2 * last_excess_bler + 0.35 * max_q + vt_la_gn * (avg_la - vt_la_th));
                bc.v_t = std::max(1.25, 4.0 * std::exp(-0.55 * std::max(0.0, th_unm - 0.08)));
            }
        }
        bc.link_stress = stress_latched ? 1 : 0;
        bc.wtab = ch.wtab;

        int64_t cut_next = cut_ns + PERIOD_NS;
        int32_t nx = 0;
        for (int32_t u = 0; u < num_ues; ++u) {
            const auto &st = ledgers[u];
            if (!st.spec.is_periodic || st.phase_anchor_ns < 0 || cut_next < st.phase_anchor_ns + 400 * US) continue;
            int64_t kc = (cut_next - 400 * US - st.phase_anchor_ns) / st.spec.period_ns;
            int64_t rk = st.phase_anchor_ns + kc * st.spec.period_ns;
            if (rk >= 0 && rk < st.ep_dur_ns && rk + 400 * US > cut_ns && rk + 400 * US <= cut_next) nx += 1;
        }
        bc.next_tscai = nx;

        for (int32_t k = 0; k < num_ues; ++k) {
            int32_t u = (batch + k) % num_ues;
            int32_t sc = 0;
            int32_t eb = ledgers[u].estimate(sc);
            if (eb <= 0) continue;
            const auto &st = ledgers[u];
            int64_t rem_ns = st.spec.nom_dl_ns;
            if (st.spec.is_periodic && st.phase_anchor_ns >= 0 && cut_ns >= st.phase_anchor_ns) {
                int64_t kc = (cut_ns - st.phase_anchor_ns) / st.spec.period_ns;
                rem_ns = (st.phase_anchor_ns + kc * st.spec.period_ns + st.spec.nom_dl_ns) - cut_ns;
            } else if (st.since_ns >= 0) {
                int64_t el = std::max<int64_t>(0, cut_ns - st.since_ns);
                rem_ns = st.spec.nom_dl_ns - (el + 2500 * US);
            }
            int32_t r_h = -1;
            if (st.spec.is_periodic && st.spec.is_protected && eff_r_min >= 0) {
                int32_t b_u = allowed_bud[u];
                int32_t r_nom = std::min(eff_r_min, std::max(1, (int32_t)std::floor(0.60 * b_u)));
                r_h = (stress_latched && eff_r_stress > r_nom) ? std::min(b_u, std::max(r_nom, eff_r_stress)) : r_nom;
            }
            BatchUeSnap eu;
            eu.ue_id = u;
            eu.cls_code = st.spec.cls_code;
            eu.is_per = st.spec.is_periodic;
            eu.is_prot = st.spec.is_protected;
            eu.nom_dl_ns = (int32_t)st.spec.nom_dl_ns;
            eu.nom_ip_b = st.spec.nom_ip_b;
            eu.sla_target = st.spec.sla_target;
            eu.est_b = eb;
            eu.rem_ns = rem_ns;
            eu.m_now = ch.public_mcs(u, batch);
            eu.m_bar = ch.public_mean_mcs(u);
            eu.acked_since_empty = st.acked_since_empty;
            eu.retry_debt_bytes = st.retry_debt_bytes;
            eu.pub_comp = st.pub_comp_periods;
            eu.pub_miss = st.pub_miss_periods;
            eu.allowed_bud = allowed_bud[u];
            eu.r_hard = r_h;
            eu.drift_act = 0;
            eu.q_rc = q_rc[u];
            eu.vq_starvation = st.vq_starvation;
            eu.ema_rate = ema_rate[u];
            if (is_v91_kind) {
                if (spec->fixed_risk_s >= 0.0) {
                    eu.risk_s = std::clamp(spec->fixed_risk_s, 0.0, 1.50);
                } else {
                    bool use_cw = (spec->hyper.size() > 0) ? (spec->hyper[0] > 0.5) : true;
                    bool split_bp = (spec->hyper.size() > 1) ? (spec->hyper[1] > 0.5) : true;
                    double cw_exp = (spec->hyper.size() > 4) ? spec->hyper[4] : 0.50;
                    double cusum_h = (spec->hyper.size() > 6) ? spec->hyper[6] : 2.80;
                    double cusum_sl = (spec->hyper.size() > 7) ? spec->hyper[7] : 2.00;
                    double debt_c = (spec->hyper.size() > 8) ? spec->hyper[8] : 0.65;
                    double debt_db = (spec->hyper.size() > 9) ? spec->hyper[9] : 0.85;
                    double r_safe = (spec->hyper.size() > 11) ? spec->hyper[11] : 3.0;
                    double bud_gain = (spec->hyper.size() > 12) ? spec->hyper[12] : 2.25;
                    double avg_la_th = (spec->hyper.size() > 13) ? spec->hyper[13] : 1.65;
                    double avg_la_gn = (spec->hyper.size() > 14) ? spec->hyper[14] : 1.40;
                    double frac_st = (spec->hyper.size() > 15) ? spec->hyper[15] : 0.38;
                    double frac_sp = (spec->hyper.size() > 16) ? spec->hyper[16] : 0.42;
                    double sum_la = 0.0; int32_t cnt_la = 0;
                    for (int32_t j = 0; j < num_ues; ++j) {
                        if (ledgers[j].spec.is_protected) { sum_la += std::max(0.0, -ch.la_off_db[j]); ++cnt_la; }
                    }
                    double avg_la = (cnt_la > 0) ? (sum_la / (double)cnt_la) : 0.0;
                    double s_la_cell = (avg_la_gn > 0.0) ? std::max(0.0, avg_la_gn * (avg_la - avg_la_th)) : 0.0;
                    double s_cell = std::max(0.0, cusum_sl * (cusum_stat_16 - cusum_h)) + s_la_cell;
                    if (st.spec.is_periodic && st.spec.is_protected) {
                        double om_q = v9_backlog_weight(use_cw, split_bp, cw_exp, st.spec.sla_target);
                        double q_w = std::max(0.0, q_rc[u]) * om_q;
                        double s_debt = (debt_c > 0.0) ? std::max(0.0, debt_c * (q_w - debt_db)) : 0.0;
                        int32_t b_u = std::max(1, allowed_bud[u]);
                        int32_t r_u = std::max(0, b_u - st.pub_miss_periods);
                        double u_abs = std::max(0.0, (r_safe - (double)r_u) / std::max(1.0, r_safe));
                        double u_frac = std::max(0.0, ((double)st.pub_miss_periods / (double)b_u - frac_st) / std::max(0.05, frac_sp));
                        double s_bud = std::min(1.50, bud_gain * std::max(u_abs, u_frac));
                        eu.risk_s = std::min(1.50, s_cell + s_debt + s_bud);
                    } else {
                        eu.risk_s = std::min(1.50, s_cell);
                    }
                }
                eu.has_risk_s = true;
            } else if (is_v9_kind) {
                if (spec->fixed_risk_s >= 0.0) {
                    eu.risk_s = std::clamp(spec->fixed_risk_s, 0.0, 1.50);
                } else {
                    bool use_cw = (spec->hyper.size() > 0) ? (spec->hyper[0] > 0.5) : true;
                    bool split_bp = (spec->hyper.size() > 1) ? (spec->hyper[1] > 0.5) : true;
                    double cw_exp = (spec->hyper.size() > 4) ? spec->hyper[4] : 0.50;
                    double cusum_h = (spec->hyper.size() > 6) ? spec->hyper[6] : 3.0;
                    double cusum_sl = (spec->hyper.size() > 7) ? spec->hyper[7] : 1.35;
                    double debt_c = (spec->hyper.size() > 8) ? spec->hyper[8] : 0.65;
                    double debt_db = (spec->hyper.size() > 9) ? spec->hyper[9] : 0.50;
                    bool lin_bud = (spec->hyper.size() > 10) ? (spec->hyper[10] > 0.5) : true;
                    double r_safe = (spec->hyper.size() > 11) ? spec->hyper[11] : 3.0;
                    double bud_gain = (spec->hyper.size() > 12) ? spec->hyper[12] : 2.25;
                    double s_cell = std::max(0.0, cusum_sl * (cusum_stat - cusum_h));
                    if (st.spec.is_periodic && st.spec.is_protected) {
                        double om_q = v9_backlog_weight(use_cw, split_bp, cw_exp, st.spec.sla_target);
                        double q_w = std::max(0.0, q_rc[u]) * om_q;
                        double s_debt = (debt_c > 0.0) ? std::max(0.0, debt_c * (q_w - debt_db)) : 0.0;
                        int32_t b_u = std::max(1, allowed_bud[u]);
                        int32_t r_u = std::max(0, b_u - st.pub_miss_periods);
                        double s_bud = (lin_bud && bud_gain > 0.0)
                            ? std::min(1.50, bud_gain * std::max(0.0, (r_safe - (double)r_u) / std::max(1.0, r_safe)))
                            : 0.0;
                        eu.risk_s = std::min(1.50, s_cell + s_debt + s_bud);
                    } else {
                        eu.risk_s = std::min(1.50, s_cell);
                    }
                }
                eu.has_risk_s = true;
            }
            bc.elig.push_back(eu);
        }

        std::vector<std::pair<int32_t, int32_t>> chosen;
        if (record_lat) {
            auto t0_d = std::chrono::steady_clock::now();
            chosen = decide_grants_on_snap(*spec, bc, &ema_rate);
            auto t1_d = std::chrono::steady_clock::now();
            batch_lat_ns.push_back((uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(t1_d - t0_d).count());
        } else {
            chosen = decide_grants_on_snap(*spec, bc, &ema_rate);
        }

        std::vector<bool> granted(num_ues, false);
        for (const auto &g : chosen) granted[g.first] = true;
        for (int32_t u = 0; u < num_ues; ++u) {
            prev_done[u] = ledgers[u].issued - (int32_t)ledgers[u].inflight.size();
            prev_ret[u] = ledgers[u].retry_pending_cnt;
            retx_prev[u] = (granted[u] && ledgers[u].retry_pending_cnt > 0) ? 1 : 0;
        }
        return chosen;
    }
};

/* 10. Full Episode Discrete-Event Simulator */
struct EpMetrics {
    double met = 0.0, sf = 0.0, plc = 0.0, vis = 0.0, async_aet = 0.0, async_wue = 0.0, prb_util = 0.0, emp_bler = 0.0, pre_la_bler = 0.0;
    int64_t partial_retx = 0, nack_leftover_events = 0, lost_leftover_bytes = 0, maxtx_drop_bytes = 0, exp_drop_bytes = 0, byte_imbal = 0, fallback_merges = 0, all8_skips = 0;
};

static EpMetrics simulate_one_episode(
    int32_t ep,
    const SimRegimeSpec &rg,
    const PolicySpec &ps,
    const SyncEpisodeInput *sync_ep = nullptr,
    std::vector<uint64_t> *lat_ns_out = nullptr
) {
    const int64_t ep_dur_ns = 5000 * MS;
    const int64_t drain_ns = 100 * MS;
    const int32_t src_batches = (int32_t)(ep_dur_ns / PERIOD_NS);
    const int32_t tot_batches = (int32_t)((ep_dur_ns + drain_ns) / PERIOD_NS);
    const int32_t n_u = rg.num_ues;
    const int32_t n_plc = (rg.plc_count_override > 0) ? rg.plc_count_override : (n_u / 4);
    const int32_t n_vis = n_u / 4;

    std::vector<AppMsg> msgs;
    if (sync_ep != nullptr && !sync_ep->arrivals.empty()) {
        msgs.reserve(sync_ep->arrivals.size());
        for (int32_t id = 0; id < (int32_t)sync_ep->arrivals.size(); ++id) {
            const auto &r = sync_ep->arrivals[id];
            int32_t np = (r.app_b + MTU_PAYLOAD_BYTES - 1) / MTU_PAYLOAD_BYTES;
            int32_t rb = r.app_b + UDP_IPV4_BYTES * np;
            msgs.push_back({id, r.ue, r.cls_code, r.seq, r.born_ns, r.due_ns, r.app_b, rb, np, rb, 0, 0, -1});
        }
    } else {
        struct RawMsg { int64_t born; int32_t u, cls, seq, app_b; int64_t due; };
        std::vector<RawMsg> raw;
        for (int32_t u = 0; u < n_u; ++u) {
            UeClassInfo ci = get_ue_class_info(u, n_u, rg.plc_count_override);
            if (ci.is_periodic) {
                int32_t idx_in_cls = (ci.cls_code == 0) ? u : (u - n_plc);
                int32_t cls_sz = (ci.cls_code == 0) ? n_plc : n_vis;
                int64_t phase_b = ((int64_t)idx_in_cls * (ci.period_ns / PERIOD_NS)) / std::max(1, cls_sz);
                int64_t jit = (int64_t)(prng_u01(0x72AFF1CULL, ep, 0xFA5EULL, u) * 400.0 * (double)US);
                int64_t t = phase_b * PERIOD_NS + jit;
                int32_t seq = 0;
                while (t < ep_dur_ns) {
                    raw.push_back({t, u, ci.cls_code, seq++, ci.nom_app_b, t + ci.nom_dl_ns});
                    t += ci.period_ns;
                }
            } else {
                int64_t t = (int64_t)(prng_u01(0x72AFF1CULL, ep, 0x1017ULL, u) * 50.0 * (double)MS);
                int32_t seq = 0;
                while (t < ep_dur_ns) {
                    int32_t app_b = (prng_u01(0x72AFF1CULL, ep, 0x512EULL, u, seq) < 0.5) ? 200 : 400;
                    int64_t dl = (prng_u01(0x72AFF1CULL, ep, 0xDEADULL, u, seq) < 0.5) ? (15 * MS) : (20 * MS);
                    raw.push_back({t, u, 2, seq, app_b, t + dl});
                    t += 20 * MS + (int64_t)(prng_u01(0x72AFF1CULL, ep, 0x6A90ULL, u, seq) * 30.0 * (double)MS);
                    seq += 1;
                }
            }
        }
        std::sort(raw.begin(), raw.end(), [](const RawMsg &a, const RawMsg &b) {
            return std::tie(a.born, a.u, a.seq) < std::tie(b.born, b.u, b.seq);
        });
        msgs.reserve(raw.size());
        for (int32_t id = 0; id < (int32_t)raw.size(); ++id) {
            const auto &r = raw[id];
            int32_t np = (r.app_b + MTU_PAYLOAD_BYTES - 1) / MTU_PAYLOAD_BYTES;
            int32_t rb = r.app_b + UDP_IPV4_BYTES * np;
            msgs.push_back({id, r.u, r.cls, r.seq, r.born, r.due, r.app_b, rb, np, rb, 0, 0, -1});
        }
    }

    std::vector<std::vector<int32_t>> ue_active_q(n_u);
    std::vector<std::array<HarqProc, MAX_HARQ_PROCS>> ue_harq(n_u);
    int64_t c_partial_retx = 0, c_nack_leftover = 0, c_lost_leftover_b = 0, c_maxtx_drop_b = 0, c_exp_drop_b = 0, c_fb_merges = 0, c_all8_skips = 0;
    std::vector<GnbUeLedger> ledgers(n_u);
    for (int32_t u = 0; u < n_u; ++u) {
        ledgers[u].spec = get_ue_class_info(u, n_u, rg.plc_count_override);
        ledgers[u].ep_dur_ns = ep_dur_ns;
        if (ledgers[u].spec.is_periodic) {
            int32_t idx_in_cls = (ledgers[u].spec.cls_code == 0) ? u : (u - n_plc);
            int32_t cls_sz = (ledgers[u].spec.cls_code == 0) ? n_plc : n_vis;
            int64_t phase_b = ((int64_t)idx_in_cls * (ledgers[u].spec.period_ns / PERIOD_NS)) / std::max(1, cls_sz);
            ledgers[u].phase_anchor_ns = phase_b * PERIOD_NS;
            ledgers[u].timely_cyc.assign((size_t)(ep_dur_ns / ledgers[u].spec.period_ns + 2), false);
        }
    }

    IndepCppSubbandChannel ch;
    ch.init(ep, rg, tot_batches, sync_ep);
    PolicyRuntime prt;
    prt.init(ps, n_u, ep_dur_ns, rg.plc_count_override);
    if (lat_ns_out != nullptr) prt.record_lat = true;

    std::vector<PendingCtrlEvent> ctrl_q;
    std::vector<TasFrame> tas_q;
    int64_t tas_cursor_ns = 0;
    size_t msg_cursor = 0;
    int64_t total_prb_used = 0;

    auto ue_buffer_bytes = [&](int32_t u, int64_t now_ns) {
        std::vector<int32_t> kept;
        for (int32_t mid : ue_active_q[u]) {
            if (msgs[mid].due_ns <= now_ns && msgs[mid].rem_to_pull > 0) { c_exp_drop_b += msgs[mid].rem_to_pull; msgs[mid].rem_to_pull = 0; }
            if (msgs[mid].rem_to_pull > 0) kept.push_back(mid);
        }
        ue_active_q[u].swap(kept);
        int32_t tot = 0;
        for (int32_t mid : ue_active_q[u]) tot += msgs[mid].rem_to_pull;
        for (int32_t hp = 0; hp < MAX_HARQ_PROCS; ++hp) if (ue_harq[u][hp].awaiting_retx) tot += ue_harq[u][hp].payload_bytes();
        return tot;
    };

    auto advance_tas_port = [&](int64_t up_to_ns) {
        size_t head = 0;
        while (head < tas_q.size()) {
            const TasFrame &fr = tas_q[head];
            int64_t t_earliest = std::max(tas_cursor_ns, fr.ready_ns);
            if (t_earliest > up_to_ns) break;
            int64_t tx_dur_ns = (int64_t)fr.wire_bytes * 80LL;
            int64_t cyc = t_earliest / PERIOD_NS;
            int64_t tx_start = -1;
            for (int32_t step = 0; step < 8; ++step) {
                int64_t open_ns = (cyc + step) * PERIOD_NS + 100 * US;
                int64_t close_ns = open_ns + 320 * US;
                int64_t cand_s = std::max(t_earliest, open_ns);
                if (cand_s + tx_dur_ns <= close_ns) { tx_start = cand_s; break; }
            }
            if (tx_start < 0 || tx_start + tx_dur_ns > up_to_ns) break;
            int64_t tx_end = tx_start + tx_dur_ns;
            tas_cursor_ns = tx_end;
            AppMsg &m = msgs[fr.msg_idx];
            m.egress_pkts_done += 1;
            if (m.egress_pkts_done >= m.num_pkts) {
                m.egress_done_ns = tx_end;
                ctrl_q.push_back({tx_end, 3, m.ue, tx_end, 0, 0, 0, m.seq_in_ue, m.num_pkts, m.due_ns});
            }
            head += 1;
        }
        if (head > 0) tas_q.erase(tas_q.begin(), tas_q.begin() + (ptrdiff_t)head);
    };

    for (int32_t batch = 0; batch < tot_batches; ++batch) {
        int64_t base_ns = (int64_t)batch * PERIOD_NS;
        int64_t cut_ns = base_ns + DECISION_OFFSET_NS;

        while (msg_cursor < msgs.size() && msgs[msg_cursor].born_ns <= cut_ns) {
            ue_active_q[msgs[msg_cursor].ue].push_back((int32_t)msg_cursor);
            msg_cursor += 1;
        }
        advance_tas_port(cut_ns - 1);

        std::vector<PendingCtrlEvent> future_ctrl;
        for (const auto &ev : ctrl_q) {
            if (ev.pub_ns < cut_ns) {
                auto &st = ledgers[ev.ue];
                if (ev.kind == 0) {
                    if (ev.sample_ns > st.sr_sample_ns) {
                        st.sr_sample_ns = ev.sample_ns; st.sr_serial = ev.serial; st.refresh_since(ev.pub_ns);
                    }
                } else if (ev.kind == 1) {
                    for (auto it = st.inflight.begin(); it != st.inflight.end(); ++it) {
                        if (it->serial == ev.serial) {
                            if (it->is_retx) {
                                st.retry_debt_bytes = std::max(0, st.retry_debt_bytes - ev.bytes_val);
                                st.retry_pending_cnt = std::max(0, st.retry_pending_cnt - 1);
                            }
                            st.inflight.erase(it);
                            break;
                        }
                    }
                    int32_t lo_b = 0, hi_b = 0;
                    decode_3gpp_short_bsr(ev.bsr_idx, lo_b, hi_b);
                    if (ev.sample_ns >= st.bsr_sample_ns) {
                        st.bsr_sample_ns = ev.sample_ns; st.bsr_pub_ns = ev.pub_ns; st.bsr_serial = ev.serial;
                        st.lower_bytes = lo_b; st.upper_bytes = hi_b; st.post_bsr_empty_ack_cap = 0;
                        if (hi_b == 0 && st.retry_debt_bytes == 0) st.acked_since_empty = 0;
                        else st.acked_since_empty += ev.bytes_val;
                    }
                    st.refresh_since(ev.pub_ns);
                } else if (ev.kind == 2) {
                    bool was_retx = false;
                    for (auto it = st.inflight.begin(); it != st.inflight.end(); ++it) {
                        if (it->serial == ev.serial) { was_retx = it->is_retx; st.inflight.erase(it); break; }
                    }
                    if (!was_retx) { st.retry_debt_bytes += ev.bytes_val; st.retry_pending_cnt += 1; }
                    st.refresh_since(ev.pub_ns);
                } else if (ev.kind == 3) {
                    if (ev.sample_ns <= ev.due_ns) {
                        if (st.spec.is_periodic && ev.seq_in_ue < (int32_t)st.timely_cyc.size()) st.timely_cyc[ev.seq_in_ue] = true;
                        else if (!st.spec.is_periodic) st.vq_starvation = std::max(0.0, st.vq_starvation - 0.85);
                    } else if (!st.spec.is_periodic) {
                        st.vq_starvation = std::min(8.0, st.vq_starvation + 0.50);
                    }
                }
            } else {
                future_ctrl.push_back(ev);
            }
        }
        ctrl_q.swap(future_ctrl);
        for (int32_t u = 0; u < n_u; ++u) ledgers[u].sync_vq(cut_ns);

        auto grants = prt.select_grants(batch, cut_ns, ledgers, ch, rg);
        std::vector<bool> granted_in_batch(n_u, false);
        for (const auto &g : grants) if (g.first >= 0 && g.first < n_u) granted_in_batch[g.first] = true;

        for (int32_t pos = 0; pos < 2; ++pos) {
            int64_t slot_start = base_ns + ((pos == 0) ? SLOT_OFF_U0_NS : SLOT_OFF_U1_NS);
            int64_t slot_end = slot_start + SLOT_NS;
            while (msg_cursor < msgs.size() && msgs[msg_cursor].born_ns <= slot_start) {
                ue_active_q[msgs[msg_cursor].ue].push_back((int32_t)msg_cursor);
                msg_cursor += 1;
            }
            if (pos == 1) {
                for (int32_t u = 0; u < n_u; ++u) {
                    int32_t rb = ue_buffer_bytes(u, slot_start);
                    if (!granted_in_batch[u] && rb > 0) {
                        ctrl_q.push_back({slot_end, 0, u, slot_start, ledgers[u].issued, 0, 0, 0, 0, 0});
                    }
                }
            }
            int32_t free_prbs = rg.prbs_per_slot;
            int32_t prb_cursor = (batch * 17 + pos * 23) % rg.prbs_per_slot;

            for (const auto &g : grants) {
                if (g.second != pos || free_prbs <= 0) continue;
                int32_t u = g.first;
                int32_t sc = 0;
                int32_t est_need = std::max(32, ledgers[u].estimate(sc));
                int32_t pub_m = ch.public_mcs(u, batch);
                int32_t w = ch.min_width(pub_m, est_need, free_prbs);
                if (w <= 0) continue;
                int32_t cap_b = ch.wtab[pub_m][w];
                if (cap_b <= 0) continue;
                free_prbs -= w;
                total_prb_used += w;

                int32_t hp_sel = -1;
                int64_t best_t = INT64_MAX;
                for (int32_t hp = 0; hp < MAX_HARQ_PROCS; ++hp) {
                    if (ue_harq[u][hp].awaiting_retx && ue_harq[u][hp].ready_retx_ns <= slot_start && ue_harq[u][hp].ready_retx_ns < best_t) {
                        best_t = ue_harq[u][hp].ready_retx_ns;
                        hp_sel = hp;
                    }
                }
                std::vector<HarqSeg> tx_segs;
                int32_t attempt = 1, used_b = 0;
                (void)ue_buffer_bytes(u, slot_start);

                bool had_leftover = false;
                if (hp_sel >= 0) {
                    auto &hp = ue_harq[u][hp_sel];
                    int32_t orig_attempt = hp.attempt;
                    int64_t orig_ready_ns = hp.ready_retx_ns;
                    attempt = orig_attempt + 1;
                    std::vector<HarqSeg> unsent_leftover;
                    for (const auto &sg : hp.segs) {
                        if (used_b < cap_b) {
                            int32_t take = std::min(sg.bytes, cap_b - used_b);
                            tx_segs.push_back({sg.msg_idx, take});
                            used_b += take;
                            if (sg.bytes > take) unsent_leftover.push_back({sg.msg_idx, sg.bytes - take});
                        } else unsent_leftover.push_back(sg);
                    }
                    hp.awaiting_retx = false;
                    hp.segs.clear();
                    if (!unsent_leftover.empty()) {
                        had_leftover = true;
                        ++c_partial_retx;
                        int32_t hp_left = -1;
                        for (int32_t h2 = 0; h2 < MAX_HARQ_PROCS; ++h2) {
                            if (h2 != hp_sel && !ue_harq[u][h2].awaiting_retx) { hp_left = h2; break; }
                        }
                        if (hp_left >= 0) {
                            auto &hl = ue_harq[u][hp_left];
                            hl.awaiting_retx = true;
                            hl.attempt = orig_attempt;
                            hl.ready_retx_ns = orig_ready_ns;
                            hl.segs = std::move(unsent_leftover);
                        } else {
                            ++c_fb_merges;
                            hp.awaiting_retx = true;
                            hp.attempt = orig_attempt;
                            hp.ready_retx_ns = orig_ready_ns;
                            hp.segs = std::move(unsent_leftover);
                        }
                    }
                } else {
                    for (int32_t hp = 0; hp < MAX_HARQ_PROCS; ++hp) if (!ue_harq[u][hp].awaiting_retx) { hp_sel = hp; break; }
                    if (hp_sel < 0) { ++c_all8_skips; continue; } /* All 8 HARQ processes active: never clobber an active HARQ process */
                    while (!ue_active_q[u].empty() && used_b < cap_b) {
                        int32_t mid = ue_active_q[u].front();
                        int32_t take = std::min(msgs[mid].rem_to_pull, cap_b - used_b);
                        msgs[mid].rem_to_pull -= take;
                        used_b += take;
                        if (take > 0) tx_segs.push_back({mid, take});
                        if (msgs[mid].rem_to_pull <= 0) ue_active_q[u].erase(ue_active_q[u].begin());
                    }
                }

                int32_t rem_buf = ue_buffer_bytes(u, slot_start);
                int32_t bsr_idx = encode_3gpp_short_bsr(rem_buf);
                int32_t serial = ++ledgers[u].issued;
                ledgers[u].last_issue_ns = slot_start;
                ledgers[u].inflight.push_back({serial, cap_b, attempt > 1});
                int64_t fb_pub = slot_end + DECODE_FWD_NS;

                if (used_b <= 0) {
                    ctrl_q.push_back({fb_pub, 1, u, slot_start, serial, bsr_idx, 0, 0, 0, 0});
                    continue;
                }

                bool ok = ch.decode_tb(ep, u, batch, pos, attempt, pub_m, prb_cursor, w, cap_b);
                prb_cursor = (prb_cursor + w) % rg.prbs_per_slot;

                if (ok) {
                    for (const auto &sg : tx_segs) {
                        AppMsg &m = msgs[sg.msg_idx];
                        m.acked_bytes += sg.bytes;
                        if (m.acked_bytes >= m.radio_bytes) {
                            int32_t rem_app = m.app_bytes;
                            for (int32_t pk = 0; pk < m.num_pkts; ++pk) {
                                int32_t chunk = std::min(MTU_PAYLOAD_BYTES, rem_app);
                                rem_app -= chunk;
                                tas_q.push_back({sg.msg_idx, std::max(84, chunk + 70), fb_pub});
                            }
                        }
                    }
                    ctrl_q.push_back({fb_pub, 1, u, slot_start, serial, bsr_idx, used_b, 0, 0, 0});
                } else {
                    if (attempt < MAX_HARQ_TX) {
                        auto &hp = ue_harq[u][hp_sel];
                        if (had_leftover) ++c_nack_leftover;
                        if (hp.awaiting_retx && !hp.segs.empty()) {
                            std::vector<HarqSeg> merged = std::move(tx_segs);
                            merged.insert(merged.end(), hp.segs.begin(), hp.segs.end());
                            hp.segs = std::move(merged);
                        } else {
                            hp.segs = std::move(tx_segs);
                        }
                        hp.awaiting_retx = true; hp.attempt = attempt; hp.ready_retx_ns = fb_pub;
                        ctrl_q.push_back({fb_pub, 2, u, slot_start, serial, 0, used_b, 0, 0, 0});
                    } else {
                        c_maxtx_drop_b += used_b;
                        ctrl_q.push_back({fb_pub, 1, u, slot_start, serial, bsr_idx, 0, 0, 0, 0});
                    }
                }
            }
        }
    }
    advance_tas_port(ep_dur_ns + drain_ns + 50 * MS);

    std::vector<int32_t> ue_tot(n_u, 0), ue_ok(n_u, 0);
    int32_t cls_tot[3] = {0, 0, 0}, cls_ok[3] = {0, 0, 0};
    for (const auto &m : msgs) {
        ue_tot[m.ue] += 1; cls_tot[m.cls_code] += 1;
        if (m.egress_done_ns >= 0 && m.egress_done_ns <= m.due_ns) {
            ue_ok[m.ue] += 1; cls_ok[m.cls_code] += 1;
        }
    }

    double sf_sum = 0.0, async_wue = 1.0;
    bool all_met = true;
    for (int32_t u = 0; u < n_u; ++u) {
        UeClassInfo ci = get_ue_class_info(u, n_u, rg.plc_count_override);
        double rate = (ue_tot[u] > 0) ? ((double)ue_ok[u] / (double)ue_tot[u]) : 1.0;
        if (ci.is_protected) {
            if (rate + 1e-12 < ci.sla_target) { all_met = false; sf_sum += (ci.sla_target - rate); }
        } else async_wue = std::min(async_wue, rate);
    }

    EpMetrics em;
    em.met = all_met ? 1.0 : 0.0;
    em.sf = sf_sum;
    em.plc = (cls_tot[0] > 0) ? ((double)cls_ok[0] / (double)cls_tot[0]) : 1.0;
    em.vis = (cls_tot[1] > 0) ? ((double)cls_ok[1] / (double)cls_tot[1]) : 1.0;
    em.async_aet = (cls_tot[2] > 0) ? ((double)cls_ok[2] / (double)cls_tot[2]) : 0.0;
    em.async_wue = async_wue;
    em.prb_util = (double)total_prb_used / (double)std::max<int64_t>(1, (int64_t)src_batches * 2LL * (int64_t)rg.prbs_per_slot);
    em.emp_bler = (ch.init_tx_cnt > 0) ? ((double)ch.init_nack_cnt / (double)ch.init_tx_cnt) : 0.0;
    em.pre_la_bler = (ch.init_tx_cnt > 0) ? ((double)ch.pre_la_init_nack_cnt / (double)ch.init_tx_cnt) : 0.0;
    int64_t tot_radio = 0, tot_acct = c_maxtx_drop_b + c_exp_drop_b;
    for (const auto &m : msgs) { tot_radio += m.radio_bytes; tot_acct += m.acked_bytes + m.rem_to_pull; }
    for (int32_t u = 0; u < n_u; ++u) for (int32_t h = 0; h < MAX_HARQ_PROCS; ++h) if (ue_harq[u][h].awaiting_retx) tot_acct += ue_harq[u][h].payload_bytes();
    em.partial_retx = c_partial_retx;
    em.nack_leftover_events = c_nack_leftover;
    em.lost_leftover_bytes = c_lost_leftover_b;
    em.maxtx_drop_bytes = c_maxtx_drop_b;
    em.exp_drop_bytes = c_exp_drop_b;
    em.byte_imbal = tot_radio - tot_acct;
    em.fallback_merges = c_fb_merges;
    em.all8_skips = c_all8_skips;
    if (lat_ns_out != nullptr) lat_ns_out->insert(lat_ns_out->end(), prt.batch_lat_ns.begin(), prt.batch_lat_ns.end());
    return em;
}

/* 11. Built-In Cross-Language Policy Parity Verifier (`--verify-parity <in.json> <out.json>`) */
static int run_verify_parity_mode(const std::string &in_path, const std::string &out_path) {
    std::ifstream ifs(in_path);
    std::stringstream buf;
    buf << ifs.rdbuf();
    std::string s = buf.str();

    std::vector<PolicySpec> policies;
    std::vector<BatchCtxSnap> snaps;

    size_t i = s.find('{');
    if (i == std::string::npos) return 4;
    ++i;
    while (i < s.size()) {
        skip_ws(s, i);
        if (i < s.size() && s[i] == '}') break;
        std::string top_k = parse_json_str(s, i);
        skip_ws(s, i);
        if (i < s.size() && s[i] == ':') ++i;
        if (top_k == "policies") {
            skip_ws(s, i);
            if (i < s.size() && s[i] == '[') {
                ++i;
                while (i < s.size()) {
                    skip_ws(s, i);
                    if (i < s.size() && s[i] == ']') { ++i; break; }
                    if (s[i] == '{') policies.push_back(parse_policy_obj(s, i));
                    skip_ws(s, i);
                    if (i < s.size() && s[i] == ',') ++i;
                }
            }
        } else if (top_k == "snapshots") {
            skip_ws(s, i);
            if (i < s.size() && s[i] == '[') {
                ++i;
                while (i < s.size()) {
                    skip_ws(s, i);
                    if (i < s.size() && s[i] == ']') { ++i; break; }
                    if (s[i] == '{') {
                        ++i;
                        BatchCtxSnap bc;
                        while (i < s.size()) {
                            skip_ws(s, i);
                            if (i < s.size() && s[i] == '}') { ++i; break; }
                            std::string bk = parse_json_str(s, i);
                            skip_ws(s, i);
                            if (i < s.size() && s[i] == ':') ++i;
                            if (bk == "batch") bc.batch = (int32_t)parse_json_num(s, i);
                            else if (bk == "num_ues") bc.num_ues = (int32_t)parse_json_num(s, i);
                            else if (bk == "prbs_per_slot") bc.prbs_per_slot = (int32_t)parse_json_num(s, i);
                            else if (bk == "max_grants_slot") bc.max_grants_slot = (int32_t)parse_json_num(s, i);
                            else if (bk == "max_grants_batch") bc.max_grants_batch = (int32_t)parse_json_num(s, i);
                            else if (bk == "min_mcs") bc.min_mcs = (int32_t)parse_json_num(s, i);
                            else if (bk == "max_mcs") bc.max_mcs = (int32_t)parse_json_num(s, i);
                            else if (bk == "temporal_rho") bc.temporal_rho = parse_json_num(s, i);
                            else if (bk == "next_tscai") bc.next_tscai = (int32_t)parse_json_num(s, i);
                            else if (bk == "v_t") bc.v_t = parse_json_num(s, i);
                            else if (bk == "b_hat") bc.b_hat = parse_json_num(s, i);
                            else if (bk == "last_excess_bler") bc.last_excess_bler = parse_json_num(s, i);
                            else if (bk == "risk_s") bc.risk_s = parse_json_num(s, i);
                            else if (bk == "max_prot_debt") bc.max_prot_debt = parse_json_num(s, i);
                            else if (bk == "link_stress") bc.link_stress = (int32_t)parse_json_num(s, i);
                            else if (bk == "wtab_flat") {
                                auto wf = parse_json_num_arr(s, i);
                                int32_t stride = bc.prbs_per_slot + 1;
                                for (int32_t m = 0; m < 21; ++m) {
                                    for (int32_t p = 0; p < stride && (size_t)(m * stride + p) < wf.size(); ++p) {
                                        bc.wtab[m][p] = (int32_t)wf[m * stride + p];
                                    }
                                }
                            } else if (bk == "elig") {
                                skip_ws(s, i);
                                if (i < s.size() && s[i] == '[') {
                                    ++i;
                                    while (i < s.size()) {
                                        skip_ws(s, i);
                                        if (i < s.size() && s[i] == ']') { ++i; break; }
                                        if (s[i] == '{') {
                                            ++i;
                                            BatchUeSnap eu;
                                            while (i < s.size()) {
                                                skip_ws(s, i);
                                                if (i < s.size() && s[i] == '}') { ++i; break; }
                                                std::string ek = parse_json_str(s, i);
                                                skip_ws(s, i);
                                                if (i < s.size() && s[i] == ':') ++i;
                                                if (ek == "ue_id") eu.ue_id = (int32_t)parse_json_num(s, i);
                                                else if (ek == "cls_code") eu.cls_code = (int32_t)parse_json_num(s, i);
                                                else if (ek == "is_per") eu.is_per = parse_json_bool(s, i);
                                                else if (ek == "is_prot") eu.is_prot = parse_json_bool(s, i);
                                                else if (ek == "nom_dl_ns") eu.nom_dl_ns = (int32_t)parse_json_num(s, i);
                                                else if (ek == "nom_ip_b") eu.nom_ip_b = (int32_t)parse_json_num(s, i);
                                                else if (ek == "sla_target") eu.sla_target = parse_json_num(s, i);
                                                else if (ek == "est_b") eu.est_b = (int32_t)parse_json_num(s, i);
                                                else if (ek == "rem_ns") eu.rem_ns = (int64_t)parse_json_num(s, i);
                                                else if (ek == "m_now") eu.m_now = (int32_t)parse_json_num(s, i);
                                                else if (ek == "m_bar") eu.m_bar = (int32_t)parse_json_num(s, i);
                                                else if (ek == "acked_since_empty") eu.acked_since_empty = (int32_t)parse_json_num(s, i);
                                                else if (ek == "retry_debt_bytes") eu.retry_debt_bytes = (int32_t)parse_json_num(s, i);
                                                else if (ek == "pub_comp") eu.pub_comp = (int32_t)parse_json_num(s, i);
                                                else if (ek == "pub_miss") eu.pub_miss = (int32_t)parse_json_num(s, i);
                                                else if (ek == "allowed_bud") eu.allowed_bud = (int32_t)parse_json_num(s, i);
                                                else if (ek == "r_hard") eu.r_hard = (int32_t)parse_json_num(s, i);
                                                else if (ek == "drift_act") eu.drift_act = (int32_t)parse_json_num(s, i);
                                                else if (ek == "q_rc") eu.q_rc = parse_json_num(s, i);
                                                else if (ek == "q_lyap") { eu.q_lyap = parse_json_num(s, i); eu.has_q_lyap = true; }
                                                else if (ek == "vq_starvation") eu.vq_starvation = parse_json_num(s, i);
                                                else if (ek == "ema_rate") eu.ema_rate = parse_json_num(s, i);
                                                else if (ek == "risk_s") { eu.risk_s = parse_json_num(s, i); eu.has_risk_s = true; }
                                                skip_ws(s, i);
                                                if (i < s.size() && s[i] == ',') ++i;
                                            }
                                            bc.elig.push_back(eu);
                                        }
                                        skip_ws(s, i);
                                        if (i < s.size() && s[i] == ',') ++i;
                                    }
                                }
                            }
                            skip_ws(s, i);
                            if (i < s.size() && s[i] == ',') ++i;
                        }
                        snaps.push_back(std::move(bc));
                    }
                    skip_ws(s, i);
                    if (i < s.size() && s[i] == ',') ++i;
                }
            }
        }
        skip_ws(s, i);
        if (i < s.size() && s[i] == ',') ++i;
    }

    std::ofstream ofs(out_path);
    ofs << "{\n  \"decisions\": {\n";
    for (size_t pi = 0; pi < policies.size(); ++pi) {
        if (pi > 0) ofs << ",\n";
        ofs << "    \"" << policies[pi].arm << "\": [";
        for (size_t si = 0; si < snaps.size(); ++si) {
            if (si > 0) ofs << ",";
            auto g = decide_grants_on_snap(policies[pi], snaps[si], nullptr);
            ofs << "[";
            for (size_t gi = 0; gi < g.size(); ++gi) {
                if (gi > 0) ofs << ",";
                ofs << "[" << g[gi].first << "," << g[gi].second << "]";
            }
            ofs << "]";
        }
        ofs << "]";
    }
    ofs << "\n  }\n}\n";
    return 0;
}

} /* namespace nr_tsn_v91 */


/* 11.5 Built-In Byte-Conservation Unit Test (`--unit-test-harq-conservation`) */
static int run_harq_byte_conservation_unit_test() {
    using namespace nr_tsn_v91;
    // Reproduces the exact partial-retx + NACK scenario:
    // 100 B TB fails initial TX -> retx grant capacity is 60 B (40 B leftover) -> 60 B retx receives NACK
    // -> subsequent grants must deliver ALL 100 B with 0 overwritten/lost bytes and exact byte conservation.
    std::array<HarqProc, MAX_HARQ_PROCS> procs{};
    int32_t msg_radio_bytes = 100;
    int32_t msg_acked_bytes = 0;
    int32_t maxtx_dropped_bytes = 0;

    // Initial TX of 100 B fails (attempt=1)
    procs[0].awaiting_retx = true;
    procs[0].attempt = 1;
    procs[0].ready_retx_ns = 1000;
    procs[0].segs = {{0, 100}};

    // Helper implementing the exact fixed partial-retx + NACK/ACK handler
    auto step_retx = [&](int32_t cap_b, bool ok, int64_t slot_start, int64_t fb_pub) {
        int32_t hp_sel = -1;
        int64_t best_t = INT64_MAX;
        for (int32_t hp = 0; hp < MAX_HARQ_PROCS; ++hp) {
            if (procs[hp].awaiting_retx && procs[hp].ready_retx_ns <= slot_start && procs[hp].ready_retx_ns < best_t) {
                best_t = procs[hp].ready_retx_ns;
                hp_sel = hp;
            }
        }
        if (hp_sel < 0) return;
        auto &hp = procs[hp_sel];
        int32_t orig_attempt = hp.attempt;
        int64_t orig_ready = hp.ready_retx_ns;
        int32_t attempt = orig_attempt + 1;
        int32_t used_b = 0;
        std::vector<HarqSeg> tx_segs, unsent_leftover;
        for (const auto &sg : hp.segs) {
            if (used_b < cap_b) {
                int32_t take = std::min(sg.bytes, cap_b - used_b);
                tx_segs.push_back({sg.msg_idx, take});
                used_b += take;
                if (sg.bytes > take) unsent_leftover.push_back({sg.msg_idx, sg.bytes - take});
            } else {
                unsent_leftover.push_back(sg);
            }
        }
        hp.awaiting_retx = false;
        hp.segs.clear();
        if (!unsent_leftover.empty()) {
            int32_t hp_left = -1;
            for (int32_t h2 = 0; h2 < MAX_HARQ_PROCS; ++h2) {
                if (h2 != hp_sel && !procs[h2].awaiting_retx) { hp_left = h2; break; }
            }
            if (hp_left >= 0) {
                procs[hp_left].awaiting_retx = true;
                procs[hp_left].attempt = orig_attempt;
                procs[hp_left].ready_retx_ns = orig_ready;
                procs[hp_left].segs = std::move(unsent_leftover);
            } else {
                hp.awaiting_retx = true;
                hp.attempt = orig_attempt;
                hp.ready_retx_ns = orig_ready;
                hp.segs = std::move(unsent_leftover);
            }
        }
        if (ok) {
            for (const auto &sg : tx_segs) msg_acked_bytes += sg.bytes;
        } else {
            if (attempt < MAX_HARQ_TX) {
                if (hp.awaiting_retx && !hp.segs.empty()) {
                    std::vector<HarqSeg> merged = std::move(tx_segs);
                    merged.insert(merged.end(), hp.segs.begin(), hp.segs.end());
                    hp.segs = std::move(merged);
                } else {
                    hp.segs = std::move(tx_segs);
                }
                hp.awaiting_retx = true;
                hp.attempt = attempt;
                hp.ready_retx_ns = fb_pub;
            } else {
                maxtx_dropped_bytes += used_b;
            }
        }
    };

    // Step 1: 60 B partial retx receives NACK -> 60 B (attempt=2) and 40 B leftover (attempt=1) MUST BOTH survive!
    step_retx(60, false, 2000, 3000);
    int32_t pending_after_nack = 0;
    for (int32_t h = 0; h < MAX_HARQ_PROCS; ++h) if (procs[h].awaiting_retx) pending_after_nack += procs[h].payload_bytes();
    if (pending_after_nack != 100) {
        std::cerr << "FAIL step 1: expected 100 pending bytes after partial-retx NACK, got " << pending_after_nack << "\n";
        return 11;
    }

    // Step 2: 40 B leftover (earlier ready_retx_ns=1000, attempt=1->2) succeeds (ACK)
    step_retx(60, true, 4000, 5000);
    // Step 3: 60 B NACKed segment (attempt=2->3) succeeds (ACK)
    step_retx(60, true, 6000, 7000);

    int32_t pending_end = 0;
    for (int32_t h = 0; h < MAX_HARQ_PROCS; ++h) if (procs[h].awaiting_retx) pending_end += procs[h].payload_bytes();
    int32_t imbal = msg_radio_bytes - (msg_acked_bytes + pending_end + maxtx_dropped_bytes);
    if (msg_acked_bytes != 100 || pending_end != 0 || imbal != 0) {
        std::cerr << "FAIL end: acked=" << msg_acked_bytes << " pending=" << pending_end << " imbal=" << imbal << "\n";
        return 12;
    }
    std::cout << "HARQ_BYTE_CONSERVATION_UNIT_TEST: PASS (100B->60B partial-retx NACK -> 100B acked, 0B lost, imbal=0)" << std::endl;
    return 0;
}

int main(int argc, char **argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--unit-test-harq-conservation") return run_harq_byte_conservation_unit_test();
    }
    using namespace nr_tsn_v91;
    if (argc >= 4 && std::string(argv[1]) == "--verify-parity") {
        return run_verify_parity_mode(argv[2], argv[3]);
    }

    std::string pol_path, out_path, sync_path, only_regime = "all";
    int32_t ep_start = 1016, ep_count = 64;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--policies" && i + 1 < argc) pol_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--sync-episodes" && i + 1 < argc) sync_path = argv[++i];
        else if (a == "--ep-start" && i + 1 < argc) ep_start = std::atoi(argv[++i]);
        else if (a == "--ep-count" && i + 1 < argc) ep_count = std::atoi(argv[++i]);
        else if (a == "--regime" && i + 1 < argc) only_regime = argv[++i];
    }
    if (pol_path.empty() || out_path.empty()) {
        std::cerr << "Usage: indep_nr_tsn_stack_sim_v8 --policies <json> --out <json> [--ep-start 1016] [--ep-count 64] [--regime all] [--sync-episodes <json>]\n";
        return 2;
    }

    auto policies = load_exported_policies(pol_path);
    if (policies.empty()) return 3;

    std::vector<SimRegimeSpec> regimes = {
        {"cpp_16ue_nom",          16, 51,  2, 4, 0, 16,  0.0, 0.10, 0.45, 0.0, 0.00, 8.80, false, false, -1},
        {"cpp_16ue_olla_shk",     16, 51,  2, 4, 0, 16, -1.0, 0.10, 0.18, 2.5, 0.00, 8.80, false, false, -1},
        {"cpp_16ue_bler20_imp",   16, 51,  2, 4, 5, 16,  0.0, 0.10, 0.45, 0.0, 0.20, 8.80, false, true,  -1},
        {"cpp_16ue_eesm_bler20",  16, 51,  2, 4, 0, 16, -3.0, 0.20, 0.35, 1.2, 0.00, 8.80, false, false, -1},
        {"cpp_16ue_plc_heavy",    16, 51,  2, 4, 0, 16,  0.0, 0.10, 0.45, 0.0, 0.00, 8.80, false, false,  6},
        {"cpp_32ue_tight6",       32, 106, 4, 6, 0, 16,  0.0, 0.10, 0.45, 0.0, 0.00, 8.80, false, false, -1},
        {"cpp_32ue_abundant8",    32, 106, 4, 8, 0, 16,  0.0, 0.10, 0.45, 0.0, 0.00, 8.80, false, false, -1}
    };

    std::ofstream ofs(out_path);
    ofs << std::fixed << std::setprecision(6);
    ofs << "{\n  \"ep_start\": " << ep_start << ",\n  \"ep_count\": " << ep_count << ",\n  \"sync_mode\": " << (!sync_path.empty() ? "true" : "false") << ",\n  \"results\": [\n";
    bool first_rec = true;
    for (const auto &rg : regimes) {
        if (only_regime != "all" && rg.name != only_regime) continue;
        std::vector<SyncEpisodeInput> sync_eps;
        if (!sync_path.empty()) {
            sync_eps = load_sync_episodes(sync_path, rg.num_ues);
            if (!sync_eps.empty()) ep_count = (int32_t)sync_eps.size();
        }
        for (const auto &ps : policies) {
            if (!first_rec) ofs << ",\n";
            first_rec = false;
            double s_met = 0, s_sf = 0, s_plc = 0, s_vis = 0, s_aet = 0, s_wue = 0, s_prb = 0, s_bler = 0, s_pre_bler = 0;
            int64_t t_pr = 0, t_nl = 0, t_lb = 0, t_md = 0, t_ed = 0, t_bi = 0, t_fm = 0, t_a8 = 0;
            ofs << "    {\"regime\": \"" << rg.name << "\", \"arm\": \"" << ps.arm << "\", \"seed\": " << ps.seed << ", \"ep_met\": [";
            std::vector<double> ep_aet_vec;
            ep_aet_vec.reserve(ep_count);
            std::vector<uint64_t> lat_ns_all;
            const bool want_lat = (ps.kind == "causal_exact_1batch_bnb" || ps.kind == "predvq_v9_1_mlp" || ps.kind == "predvq_v9_mlp" || ps.kind == "predvq_v8_mlp" || ps.kind == "lyap_cppo_pid_14d");
            for (int32_t k = 0; k < ep_count; ++k) {
                const SyncEpisodeInput *se_ptr = (!sync_eps.empty() && k < (int32_t)sync_eps.size()) ? &sync_eps[k] : nullptr;
                int32_t cur_ep = se_ptr ? se_ptr->ep_id : (ep_start + k);
                bool rec_this = want_lat && (ep_count < 4 || (k >= 1 && k <= 12));
                EpMetrics m = simulate_one_episode(cur_ep, rg, ps, se_ptr, rec_this ? &lat_ns_all : nullptr);
                if (k > 0) ofs << ",";
                ofs << (m.met > 0.5 ? 1 : 0);
                ep_aet_vec.push_back(m.async_aet);
                s_met += m.met; s_sf += m.sf; s_plc += m.plc; s_vis += m.vis;
                s_aet += m.async_aet; s_wue += m.async_wue; s_prb += m.prb_util; s_bler += m.emp_bler; s_pre_bler += m.pre_la_bler;
                t_pr += m.partial_retx; t_nl += m.nack_leftover_events; t_lb += m.lost_leftover_bytes; t_md += m.maxtx_drop_bytes; t_ed += m.exp_drop_bytes; t_bi += std::abs(m.byte_imbal); t_fm += m.fallback_merges; t_a8 += m.all8_skips;
            }
            ofs << "], \"ep_aet\": [";
            for (int32_t k = 0; k < ep_count; ++k) {
                if (k > 0) ofs << ",";
                ofs << ep_aet_vec[k];
            }
            double inv_n = 1.0 / (double)std::max(1, ep_count);
            ofs << "], \"agg\": {\"met\": " << (s_met * inv_n)
                << ", \"sf\": " << (s_sf * inv_n)
                << ", \"plc\": " << (s_plc * inv_n)
                << ", \"vis\": " << (s_vis * inv_n)
                << ", \"async\": " << (s_aet * inv_n)
                << ", \"wue\": " << (s_wue * inv_n)
                << ", \"prb\": " << (s_prb * inv_n)
                << ", \"emp_init_bler\": " << (s_bler * inv_n)
                << ", \"pre_la_init_bler\": " << (s_pre_bler * inv_n) << ", \"partial_retx_cnt\": " << t_pr << ", \"nack_leftover_cnt\": " << t_nl << ", \"lost_leftover_bytes\": " << t_lb << ", \"maxtx_drop_bytes\": " << t_md << ", \"expired_drop_bytes\": " << t_ed << ", \"byte_imbalance\": " << t_bi << ", \"fallback_merge_cnt\": " << t_fm << ", \"all8_skip_cnt\": " << t_a8;
            if (!lat_ns_all.empty()) {
                std::sort(lat_ns_all.begin(), lat_ns_all.end());
                size_t m_l = lat_ns_all.size();
                size_t gt500 = 0;
                for (uint64_t ns_v : lat_ns_all) if (ns_v > 500000ULL) ++gt500;
                ofs << ", \"lat_batches\": " << m_l
                    << ", \"lat_p50_us\": " << ((double)lat_ns_all[(size_t)(0.50 * (double)(m_l - 1))] / 1000.0)
                    << ", \"lat_p99_us\": " << ((double)lat_ns_all[(size_t)(0.99 * (double)(m_l - 1))] / 1000.0)
                    << ", \"lat_p999_us\": " << ((double)lat_ns_all[(size_t)(0.999 * (double)(m_l - 1))] / 1000.0)
                    << ", \"lat_max_us\": " << ((double)lat_ns_all.back() / 1000.0)
                    << ", \"lat_gt500us_cnt\": " << gt500;
            }
            ofs << "}}";
        }
        std::cout << "[C++17 v9.1 Stack] Completed regime=" << rg.name << " (" << policies.size() << " policy instances x " << ep_count << " eps)" << std::endl;
    }
    ofs << "\n  ]\n}\n";
    return 0;
}
