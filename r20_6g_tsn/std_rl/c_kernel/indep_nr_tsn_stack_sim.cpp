/*
 * Standalone Compiled C++17 3GPP NR MAC/HARQ/Subband-PHY + IEEE 802.1Qbv TSN Protocol-Stack Simulator
 * (`indep_nr_tsn_stack_sim.cpp`).
 *
 * Purpose (Addressing Red-Team S0-2 & Important #7):
 *   Provides a genuinely independent compiled C++17 discrete-event protocol-stack cross-validator
 *   sharing ZERO lines of Python `env.py`, `physics.py`, or `vq_ledger.py` runtime code, implementing:
 *     1. Independent SplitMix64 deterministic PRNG (distinct from Python's SHA-256 `keyed_u01`);
 *     2. 3GPP TS 38.211/38.213 Numerology mu=1 (`30 kHz`, `0.5 ms` slot) `DDDDDDDSUU` TDD frame
 *        (`U0 = +4.0 ms`, `U1 = +4.5 ms`, `+0.5 ms` PDCCH cut, `0.5 ms` decode/backhaul delay);
 *     3. 3GPP TS 38.321 8-process asynchronous UL HARQ per UE (`harq_procs[8]`), 5-bit Table 6.1.3.1-1
 *        Short BSR quantization (`0..31` buffer levels), and `0.5 ms` PUCCH SR periodicity;
 *     4. 3GPP TS 38.214 Table 5.1.3.1-1 + §5.1.3.2 exact TBS quantization, TR 38.901 InF-DH NLOS path loss,
 *        6-subband frequency-selective EESM, TS 38.212 LDPC BG2 code-block segmentation (`K_cb = 3840`),
 *        4-bit noisy CQI, IR-HARQ soft combining, and causal OLLA (`fb_pub_ns < cut_ns`);
 *     5. IEEE 802.1Qbv Time-Aware Shaper (TAS) `100 Mbps` switch egress port (`5 ms` cycle, `[+100, +420) us`
 *        protected gate window with strict guard-band overrun check).
 *
 * Evaluates frozen checkpoints exported from Python (`OARC-v5 225p VQ/NoVQ/Shield`, `DeepMLP 909p`,
 * `Published Zhang2024 LyapPPO`, `Published JointFlow2025 Gate-EDF`, and `3GPP CG Type-1 + PF`)
 * zero-shot without any C++-side retuning.
 */

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace nr_tsn_sim {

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

/* 2. 3GPP TS 38.321 Table 6.1.3.1-1 5-bit Short BSR Buffer Size Levels (bytes) */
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
    if (idx <= 0) {
        lo_b = 0;
        hi_b = 0;
        return;
    }
    if (idx >= 31) {
        lo_b = BSR_SHORT_HI[30] + 1;
        hi_b = BSR_SHORT_HI[31];
        return;
    }
    lo_b = BSR_SHORT_HI[idx - 1] + 1;
    hi_b = BSR_SHORT_HI[idx];
}

/* 3. 3GPP TS 38.214 Table 5.1.3.1-1 (MCS 0..20) & §5.1.3.2 TBS Calculation */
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
    int32_t n_re_per_prb = std::min(156, 12 * 12 - 18); /* 126 REs/PRB after DMRS + overhead */
    double n_info = (double)(n_re_per_prb * n_prb * me.qm) * (me.r_1024 / 1024.0);
    int32_t tbs_bits = 24;
    if (n_info <= 3824.0) {
        int32_t n_exp = std::max(3, (int32_t)std::floor(std::log2(std::max(24.0, n_info))) - 6);
        int32_t step = 1 << n_exp;
        int32_t n_q = std::max(24, step * ((int32_t)std::floor(n_info) / step));
        for (int32_t cand : TS38214_TBS_SMALL) {
            if (cand >= n_q) {
                tbs_bits = cand;
                break;
            }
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
    bool force_raw_unshielded = false;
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

static UeClassInfo get_ue_class_info(int32_t ue, int32_t num_ues) {
    int32_t n_plc = num_ues / 4;
    int32_t n_vis = num_ues / 4;
    if (ue < n_plc) {
        return {0, true, true, 20 * MS, 15 * MS, 100, 128, 0.98};
    }
    if (ue < n_plc + n_vis) {
        return {1, true, true, 40 * MS, 30 * MS, 1000, 1028, 0.90};
    }
    return {2, false, false, 35 * MS, 15 * MS, 400, 428, 0.0};
}

/* 5. Application Message & 8-Process HARQ + IEEE 802.1Qbv Structures */
struct AppMsg {
    int32_t msg_id;
    int32_t ue;
    int32_t cls_code;
    int32_t seq_in_ue;
    int64_t born_ns;
    int64_t due_ns;
    int32_t app_bytes;
    int32_t radio_bytes;
    int32_t num_pkts;
    int32_t rem_to_pull;
    int32_t acked_bytes;
    int32_t egress_pkts_done;
    int64_t egress_done_ns;
};

struct HarqSeg {
    int32_t msg_idx;
    int32_t bytes;
};

struct HarqProc {
    bool active = false;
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
    int32_t serial;
    int32_t bsr_idx;
    int32_t bytes_val;
    int32_t seq_in_ue;
    int32_t num_pkts;
    int64_t due_ns;
};

struct TasFrame {
    int32_t msg_idx;
    int32_t wire_bytes;
    int64_t ready_ns;
};

/* 6. Independent 6-Subband EESM + LDPC BG2 + Causal OLLA Channel */
class IndepCppSubbandChannel {
public:
    int32_t num_ues = 16;
    int32_t total_batches = 1020;
    int32_t prbs_per_slot = 51;
    int32_t min_mcs = 0;
    int32_t max_mcs = 16;
    double temporal_rho = 0.85;
    double olla_step_down = 0.45;
    double olla_step_up = 0.05;
    std::array<std::array<int32_t, 129>, 21> wtab{};

    std::vector<double> mean_sinr_db;
    std::vector<std::vector<std::array<double, 6>>> subband_sinr_db;
    std::vector<std::vector<double>> cqi_obs_db;
    std::vector<double> delta_olla;
    std::vector<double> la_off_db;
    std::vector<int32_t> la_floor_mcs;

    struct PendingOlla {
        int64_t fb_pub_ns;
        int32_t ue;
        bool ok;
        bool la_active;
    };
    std::vector<PendingOlla> pending_olla;
    int64_t flushed_cut_ns = -1;
    int32_t init_tx_cnt = 0;
    int32_t init_nack_cnt = 0;

    void init(int32_t ep, const SimRegimeSpec &rg, int32_t tot_b) {
        num_ues = rg.num_ues;
        total_batches = tot_b;
        prbs_per_slot = rg.prbs_per_slot;
        min_mcs = rg.min_mcs;
        max_mcs = rg.max_mcs;
        olla_step_down = rg.olla_step_down_db;
        olla_step_up = olla_step_down * (rg.target_bler / std::max(1e-6, 1.0 - rg.target_bler));
        flushed_cut_ns = -1;
        init_tx_cnt = 0;
        init_nack_cnt = 0;
        pending_olla.clear();

        for (int32_t m = 0; m <= 20; ++m) {
            wtab[m][0] = 0;
            for (int32_t w = 1; w <= prbs_per_slot; ++w) {
                wtab[m][w] = compute_ts38214_net_ip_bytes(m, w);
            }
        }

        mean_sinr_db.assign(num_ues, 0.0);
        subband_sinr_db.assign(num_ues, std::vector<std::array<double, 6>>(tot_b + 3));
        cqi_obs_db.assign(num_ues, std::vector<double>(tot_b + 3, 0.0));
        delta_olla.assign(num_ues, rg.olla_init_bias_db);
        la_off_db.assign(num_ues, 0.0);
        la_floor_mcs.assign(num_ues, min_mcs);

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
            double m_db = 9.75 - 0.55 * (inf_pl(d_m) - pl_ref) + rg.sinr_offset_db;
            mean_sinr_db[u] = m_db;
            double z_sh = prng_normal(0xC0FFEE12ULL, ep, 0x5A00ULL, u);
            std::array<double, 6> z_sb{};
            for (int32_t k = 0; k < 6; ++k) {
                z_sb[k] = prng_normal(0xC0FFEE12ULL, ep, 0x5B00ULL, u, k);
            }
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

    int32_t public_mean_mcs(int32_t u) const {
        return sinr_to_mcs(mean_sinr_db[u]);
    }

    int32_t public_mcs(int32_t u, int32_t batch) {
        flush_olla((int64_t)batch * PERIOD_NS + DECISION_OFFSET_NS);
        int32_t pb = std::clamp(batch - 1, 0, total_batches);
        double base_est = cqi_obs_db[u][pb] + delta_olla[u];
        int32_t m_base = sinr_to_mcs(base_est);
        if (la_off_db[u] < -1e-9) {
            int32_t m_safe = sinr_to_mcs(base_est + la_off_db[u]);
            return std::max(std::min(m_base, la_floor_mcs[u]), m_safe);
        }
        return m_base;
    }

    int32_t min_width(int32_t mcs, int32_t target_b, int32_t max_w) const {
        if (max_w <= 0) return 0;
        if (target_b <= 0) return 1;
        const auto &wt = wtab[std::clamp(mcs, 0, 20)];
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

    bool decode_tb(int32_t ep, int32_t ue, int32_t batch, int32_t pos, int32_t attempt, int32_t mcs, int32_t start_prb, int32_t width_prbs, int32_t cap_bytes) {
        int32_t b_idx = std::clamp(batch, 0, total_batches);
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
        double tb_bler = (n_cb == 1) ? p_cb : (1.0 - std::pow(1.0 - p_cb, n_cb));
        tb_bler = std::clamp(tb_bler, 1e-6, 0.999999);

        bool ok = prng_u01(0xC0FFEE12ULL, ep, 0xC8C0ULL, batch, pos * 128 + ue, attempt) >= tb_bler;
        if (attempt <= 1) {
            init_tx_cnt += 1;
            if (!ok) init_nack_cnt += 1;
            int64_t slot_off = (pos == 0) ? SLOT_OFF_U0_NS : SLOT_OFF_U1_NS;
            int64_t fb_pub = (int64_t)batch * PERIOD_NS + slot_off + SLOT_NS + DECODE_FWD_NS;
            pending_olla.push_back({fb_pub, ue, ok, la_off_db[ue] < -1e-9});
        }
        return ok;
    }
};

/* 7. Causal gNB Ledger (Quantized Short BSR + PUCCH SR + Lyapunov VQ) */
struct GnbUeLedger {
    UeClassInfo spec;
    int64_t phase_anchor_ns = -1;
    int64_t ep_dur_ns = 5000 * MS;
    int32_t issued = 0;
    int64_t last_issue_ns = -1;
    int64_t sr_sample_ns = -1;
    int32_t sr_serial = 0;
    int64_t bsr_sample_ns = -1;
    int64_t bsr_pub_ns = -1;
    int32_t bsr_serial = 0;
    int32_t lower_bytes = 0;
    int32_t upper_bytes = 0;
    int64_t since_ns = -1;
    int32_t post_bsr_empty_ack_cap = 0;
    int32_t retry_debt_bytes = 0;
    int32_t retry_pending_cnt = 0;
    int32_t acked_since_empty = 0;
    double vq_starvation = 0.0;
    int32_t pub_comp_periods = 0;
    int32_t pub_miss_periods = 0;
    int32_t settled_period_idx = -1;
    int64_t last_cut_ns = 0;

    struct InflightEntry {
        int32_t serial;
        int32_t cap_b;
        bool is_retx;
    };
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
        if (spec.is_periodic && phase_anchor_ns >= 0 && bsr_sample_ns >= 0 && (last_cut_ns - bsr_sample_ns >= spec.nom_dl_ns)) {
            eff_up = 0;
        }
        int32_t gross = eff_up + active_unrep_tscai();
        int32_t booked = post_bsr_empty_ack_cap;
        for (const auto &tb : inflight) {
            if (tb.serial > bsr_serial && !tb.is_retx) booked += tb.cap_b;
        }
        return std::max(0, gross - booked);
    }

    int32_t estimate(int32_t &src_code) const {
        /* src_code: 0=none, 1=retry, 2=bsr, 3=sr */
        int32_t rem = uncovered_bsr();
        if (retry_debt_bytes > 0) {
            src_code = 1;
            return retry_debt_bytes + rem;
        }
        if (rem > 0) {
            src_code = 2;
            return rem;
        }
        if (sr_sample_ns > bsr_sample_ns && sr_serial == issued) {
            src_code = 3;
            return spec.nom_ip_b;
        }
        src_code = 0;
        return 0;
    }

    void refresh_since(int64_t now_ns) {
        int32_t sc = 0;
        int32_t eb = estimate(sc);
        if (eb <= 0) {
            since_ns = -1;
            acked_since_empty = 0;
        } else if (since_ns < 0) {
            since_ns = now_ns;
        }
    }

    void sync_vq(int64_t cut_ns) {
        last_cut_ns = cut_ns;
        if (cut_ns >= PERIOD_NS + 500 * US && !spec.is_periodic) {
            int64_t prev_base = ((cut_ns - 500 * US) / PERIOD_NS - 1) * PERIOD_NS;
            int64_t prev_u1_s = prev_base + 4500 * US;
            if (inflight.empty() && last_issue_ns < prev_base && sr_sample_ns < prev_u1_s && bsr_sample_ns < prev_u1_s) {
                if (upper_bytes > 0 || retry_debt_bytes > 0 || since_ns >= 0) {
                    lower_bytes = 0;
                    upper_bytes = 0;
                    retry_debt_bytes = 0;
                    retry_pending_cnt = 0;
                    post_bsr_empty_ack_cap = 0;
                    bsr_sample_ns = prev_u1_s;
                    bsr_serial = issued;
                    since_ns = -1;
                    acked_since_empty = 0;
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
                if (nxt < (int32_t)timely_cyc.size() && timely_cyc[nxt]) pub_comp_periods += 1;
                else pub_miss_periods += 1;
            }
        }
        refresh_since(cut_ns);
    }
};

/* 8. Exported Policy Model Specification */
struct PolicySpec {
    std::string arm;
    int32_t seed = 11;
    std::string kind; /* "oarc_v5_mlp" | "deep_mlp" | "lit_zhang2024_lyapppo" | "lit_jointflow2025_gate_edf" | "cg_type1_pf" */
    bool use_vq = true;
    int32_t r_min = 3;
    int32_t r_stress = 5;
    std::vector<double> theta;
    std::vector<double> hyper; /* optional rule hyperparameters */
};

/* Minimal Self-Contained JSON Parser for `v72_exported_policies_for_cpp_stack.json` */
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
        if (s[i] == '{') {
            ++i;
            PolicySpec ps;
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
                else if (key == "r_min") ps.r_min = (int32_t)parse_json_num(s, i);
                else if (key == "r_stress") ps.r_stress = (int32_t)parse_json_num(s, i);
                else if (key == "theta") ps.theta = parse_json_num_arr(s, i);
                else if (key == "hyper") ps.hyper = parse_json_num_arr(s, i);
                skip_ws(s, i);
                if (i < s.size() && s[i] == ',') ++i;
            }
            out.push_back(std::move(ps));
        }
        skip_ws(s, i);
        if (i < s.size() && s[i] == ',') ++i;
    }
    return out;
}

/* 9. Scheduler Execution State (OARC-v5 / DeepMLP / Published Zhang2024 / Published JointFlow2025 / CG) */
struct PolicyRuntime {
    const PolicySpec *spec = nullptr;
    int32_t num_ues = 16;
    double n_ewma = 0.0;
    double s_ewma = 0.0;
    bool stress_latched = false;
    std::vector<double> q_rc;
    std::vector<int32_t> last_comp;
    std::vector<int32_t> last_miss;
    std::vector<double> eps_buf;
    std::vector<int32_t> allowed_bud;
    std::vector<double> ue_nack_ewma;
    std::vector<int32_t> prev_done;
    std::vector<int32_t> prev_ret;
    std::vector<int32_t> retx_prev;
    double last_excess_bler = 0.0;

    void init(const PolicySpec &ps, int32_t n_u, int64_t ep_dur_ns) {
        spec = &ps;
        num_ues = n_u;
        n_ewma = 0.0;
        s_ewma = 0.0;
        stress_latched = false;
        last_excess_bler = 0.0;
        q_rc.assign(n_u, 0.0);
        last_comp.assign(n_u, 0);
        last_miss.assign(n_u, 0);
        eps_buf.assign(n_u, 0.0);
        allowed_bud.assign(n_u, 0);
        ue_nack_ewma.assign(n_u, 0.0);
        prev_done.assign(n_u, 0);
        prev_ret.assign(n_u, 0);
        retx_prev.assign(n_u, 0);

        for (int32_t u = 0; u < n_u; ++u) {
            UeClassInfo ci = get_ue_class_info(u, n_u);
            if (ci.is_periodic && ci.is_protected) {
                int32_t n_per = std::max(1, (int32_t)(ep_dur_ns / ci.period_ns));
                allowed_bud[u] = (int32_t)std::floor((1.0 - ci.sla_target) * (double)n_per + 1e-9);
                double p_miss = 1.0 - ci.sla_target;
                double se = std::sqrt(std::max(1e-9, p_miss * (1.0 - p_miss) / (double)n_per));
                eps_buf[u] = std::max(0.002, p_miss - 1.28 * se);
            }
        }
    }

    static double softplus_c(double x) {
        x = std::clamp(x, -10.0, 10.0);
        return std::log1p(std::exp(x));
    }

    std::vector<std::pair<int32_t, int32_t>> select_grants(
        int32_t batch,
        int64_t cut_ns,
        const std::vector<GnbUeLedger> &ledgers,
        IndepCppSubbandChannel &ch,
        const SimRegimeSpec &rg
    ) {
        ch.flush_olla(cut_ns);
        const int32_t eff_r_min = rg.force_raw_unshielded ? -1 : spec->r_min;
        const int32_t eff_r_stress = rg.force_raw_unshielded ? -1 : spec->r_stress;

        /* 9.1 Causal Calibrator & VQ Update */
        int32_t d_done_all = 0, d_nack_all = 0;
        for (int32_t u = 0; u < num_ues; ++u) {
            const auto &st = ledgers[u];
            int32_t cd = st.issued - (int32_t)st.inflight.size();
            int32_t dtb = std::max(0, cd - prev_done[u]);
            int32_t exp_r = std::max(0, prev_ret[u] - retx_prev[u]);
            int32_t dn = std::clamp(st.retry_pending_cnt - exp_r, 0, dtb);
            d_done_all += dtb;
            d_nack_all += dn;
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
                    double step_d = (double)dm - eps_buf[u] * (double)(dc + dm);
                    q_rc[u] = std::max(0.0, q_rc[u] + step_d);
                }
            }
        }
        n_ewma = 0.96 * n_ewma + (double)d_done_all;
        s_ewma = 0.96 * s_ewma + (double)d_nack_all;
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
        for (int32_t u = 0; u < num_ues; ++u) {
            if (ledgers[u].spec.is_protected && q_rc[u] > max_q) max_q = q_rc[u];
        }
        double theta_risk = std::clamp(2.2 * last_excess_bler + 0.35 * max_q, 0.0, 4.0);
        double v_t = std::max(1.25, 4.0 * std::exp(-0.55 * std::max(0.0, theta_risk - 0.08)));

        /* OARC-LA v2 causal link-adaptation offset for OARC/DeepMLP arms */
        bool uses_oarc_la = (spec->kind == "oarc_v5_mlp" || spec->kind == "deep_mlp");
        for (int32_t u = 0; u < num_ues; ++u) {
            if (uses_oarc_la && ledgers[u].spec.is_periodic && ledgers[u].spec.is_protected) {
                bool is_cpt = ledgers[u].spec.nom_dl_ns <= 20 * MS;
                double u_exc = std::max(0.0, ue_nack_ewma[u] - 0.10);
                double qu = spec->use_vq ? std::min(2.0, q_rc[u]) : 0.0;
                double dyn_off = 1.35 * (-24.0 * last_excess_bler - 20.0 * u_exc - 2.0 * qu);
                ch.la_off_db[u] = (dyn_off < -0.25) ? std::max(-5.5, dyn_off) : 0.0;
                ch.la_floor_mcs[u] = is_cpt ? 0 : 3;
            } else {
                ch.la_off_db[u] = 0.0;
                ch.la_floor_mcs[u] = rg.min_mcs;
            }
        }

        /* Eligible UEs (rotating start index `batch % num_ues`) */
        std::vector<int32_t> elig;
        std::vector<int32_t> est_b(num_ues, 0);
        for (int32_t k = 0; k < num_ues; ++k) {
            int32_t u = (batch + k) % num_ues;
            int32_t sc = 0;
            int32_t eb = ledgers[u].estimate(sc);
            if (eb > 0) {
                elig.push_back(u);
                est_b[u] = eb;
            }
        }
        std::vector<std::pair<int32_t, int32_t>> chosen;
        if (elig.empty()) {
            commit_obs(chosen, ledgers);
            return chosen;
        }

        /* Dispatch by Policy Kind */
        if (spec->kind == "cg_type1_pf") {
            chosen = run_cg_type1_pf(batch, cut_ns, elig, est_b, ledgers, ch, rg);
        } else if (spec->kind == "lit_jointflow2025_gate_edf") {
            chosen = run_lit_jointflow2025(batch, cut_ns, elig, est_b, ledgers, ch, rg);
        } else if (spec->kind == "lit_zhang2024_lyapppo") {
            chosen = run_lit_zhang2024_lyapppo(batch, cut_ns, elig, est_b, ledgers, ch, rg);
        } else if (spec->kind == "deep_mlp") {
            chosen = run_deep_mlp(batch, cut_ns, elig, est_b, ledgers, ch, rg, eff_r_min, eff_r_stress);
        } else {
            chosen = run_oarc_v5_mlp(batch, cut_ns, elig, est_b, ledgers, ch, rg, v_t, eff_r_min, eff_r_stress);
        }
        commit_obs(chosen, ledgers);
        return chosen;
    }

    void commit_obs(const std::vector<std::pair<int32_t, int32_t>> &plan, const std::vector<GnbUeLedger> &ledgers) {
        std::vector<bool> granted(num_ues, false);
        for (const auto &g : plan) granted[g.first] = true;
        for (int32_t u = 0; u < num_ues; ++u) {
            prev_done[u] = ledgers[u].issued - (int32_t)ledgers[u].inflight.size();
            prev_ret[u] = ledgers[u].retry_pending_cnt;
            retx_prev[u] = (granted[u] && ledgers[u].retry_pending_cnt > 0) ? 1 : 0;
        }
    }

    static double rem_ms_for_ue(const GnbUeLedger &st, int64_t cut_ns) {
        int64_t rem_ns = st.spec.nom_dl_ns;
        if (st.spec.is_periodic && st.phase_anchor_ns >= 0 && cut_ns >= st.phase_anchor_ns) {
            int64_t kc = (cut_ns - st.phase_anchor_ns) / st.spec.period_ns;
            rem_ns = (st.phase_anchor_ns + kc * st.spec.period_ns + st.spec.nom_dl_ns) - cut_ns;
        } else if (st.since_ns >= 0) {
            int64_t el = std::max<int64_t>(0, cut_ns - st.since_ns);
            rem_ns = st.spec.nom_dl_ns - (el + 2500 * US);
        }
        return (double)rem_ns / 1000000.0;
    }

    std::vector<std::pair<int32_t, int32_t>> order_slots(
        const std::vector<std::pair<int32_t, int32_t>> &raw_chosen,
        const std::vector<int32_t> &est_b,
        int32_t batch,
        IndepCppSubbandChannel &ch,
        const SimRegimeSpec &rg
    ) {
        std::vector<std::pair<int32_t, int32_t>> out;
        for (int32_t pos = 0; pos < 2; ++pos) {
            std::vector<int32_t> ues;
            for (const auto &g : raw_chosen) if (g.second == pos) ues.push_back(g.first);
            if (ues.size() == 2) {
                int32_t w0 = ch.min_width(ch.public_mcs(ues[0], batch), est_b[ues[0]], rg.prbs_per_slot);
                int32_t w1 = ch.min_width(ch.public_mcs(ues[1], batch), est_b[ues[1]], rg.prbs_per_slot);
                if (w0 + w1 > rg.prbs_per_slot && w1 <= 22 && w0 > 35) std::swap(ues[0], ues[1]);
            }
            for (int32_t u : ues) out.push_back({u, pos});
        }
        return out;
    }

    /* 9.2 OARC-v5 225p Policy (`VQ`, `SameColl NoVQ`, `Shield`) */
    std::vector<std::pair<int32_t, int32_t>> run_oarc_v5_mlp(
        int32_t batch, int64_t cut_ns, const std::vector<int32_t> &elig, const std::vector<int32_t> &est_b,
        const std::vector<GnbUeLedger> &ledgers, IndepCppSubbandChannel &ch, const SimRegimeSpec &rg,
        double v_t, int32_t eff_r_min, int32_t eff_r_stress
    ) {
        const auto &th = spec->theta;
        double prb_w = 0.08 * softplus_c(th[223]);
        double vq_w = spec->use_vq ? softplus_c(th[224]) : 0.0;
        double max_debt = 0.0;
        if (spec->use_vq) {
            for (int32_t u = 0; u < num_ues; ++u) if (ledgers[u].spec.is_protected) max_debt = std::max(max_debt, q_rc[u]);
        }
        double starv_gate = 1.0 / (1.0 + 3.0 * std::max(0.0, max_debt));
        int32_t next_tscai = 0;
        int64_t cut_next = cut_ns + PERIOD_NS;
        for (int32_t u = 0; u < num_ues; ++u) {
            const auto &st = ledgers[u];
            if (!st.spec.is_periodic || st.phase_anchor_ns < 0 || cut_next < st.phase_anchor_ns + 400 * US) continue;
            int64_t kc = (cut_next - 400 * US - st.phase_anchor_ns) / st.spec.period_ns;
            int64_t rk = st.phase_anchor_ns + kc * st.spec.period_ns;
            if (rk >= 0 && rk < st.ep_dur_ns && rk + 400 * US > cut_ns && rk + 400 * US <= cut_next) next_tscai += 1;
        }
        double g_scale = 4.0 / (double)std::max(1, rg.max_grants_batch);
        int32_t n_el_eff = std::max(1, (int32_t)std::llround((double)elig.size() * g_scale));
        int32_t nx_eff = (int32_t)std::llround((double)next_tscai * g_scale);
        double f17 = 0.5 * ((n_el_eff > 16) ? 2.0 : ((double)n_el_eff / 8.0)) + 0.5 * ((double)nx_eff / 4.0);

        struct Cand {
            int32_t u, eb, m_now, w_full, ct;
            bool needs_u0;
            double base_u0, base_u1, lyap_u0, rem_ms;
        };
        std::vector<Cand> cands;
        for (int32_t u : elig) {
            const auto &st = ledgers[u];
            int32_t eb = est_b[u];
            int32_t m_now = ch.public_mcs(u, batch);
            int32_t m_bar = ch.public_mean_mcs(u);
            int32_t cap_full = ch.wtab[m_now][rg.prbs_per_slot];
            double rem_ms = rem_ms_for_ue(st, cut_ns);
            double comp1 = (cap_full >= eb) ? 1.0 : 0.0;
            double f11 = (st.spec.is_periodic && rem_ms < 4.65) ? 1.0 : 0.0;
            double f12 = (comp1 > 0.5 && rem_ms >= 4.65 && rem_ms < 9.70) ? 1.0 : 0.0;
            double f13 = (st.spec.is_periodic && comp1 < 0.5 && rem_ms < 9.65) ? 1.0 : 0.0;
            double f14 = (comp1 < 0.5 && rem_ms >= 9.65 && rem_ms <= 15.2) ? 1.0 : 0.0;
            double f15 = spec->use_vq ? std::min(2.5, q_rc[u]) : 0.0;
            double f16 = (spec->use_vq && !st.spec.is_periodic) ? (std::tanh(std::max(0.0, st.vq_starvation) / 2.0) * starv_gate) : 0.0;

            std::array<double, 18> f = {
                (st.spec.cls_code == 0) ? 1.0 : 0.0,
                (st.spec.cls_code == 1) ? 1.0 : 0.0,
                (st.spec.cls_code == 2) ? 1.0 : 0.0,
                std::min(1.5, (double)eb / 1000.0),
                std::clamp(rem_ms / 20.0, -0.5, 1.5),
                ((double)m_now - 5.0) / 11.0,
                (double)(m_now - m_bar) / 5.0,
                comp1,
                std::min(1.5, (double)cap_full / (double)eb),
                std::min(0.99, (double)st.acked_since_empty / (double)st.spec.nom_ip_b),
                (st.retry_debt_bytes > 0) ? 1.0 : 0.0,
                f11, f12, f13, f14, f15, f16, f17
            };
            std::array<double, 10> h{};
            for (int32_t r = 0; r < 10; ++r) {
                double s = th[180 + r];
                for (int32_t j = 0; j < 18; ++j) s += th[r * 18 + j] * f[j];
                h[r] = std::tanh(s);
            }
            std::array<double, 3> o = {th[220], th[221], th[222]};
            for (int32_t k = 0; k < 3; ++k) for (int32_t r = 0; r < 10; ++r) o[k] += th[190 + k * 10 + r] * h[r];

            bool uncomp = false, needs_u0 = false;
            if (st.spec.is_periodic) {
                if (cap_full <= 0) uncomp = true;
                else if (cap_full >= eb) {
                    uncomp = rem_ms < 4.30;
                    needs_u0 = (rem_ms >= 4.30 && rem_ms < 9.30);
                } else {
                    int32_t kf = (int32_t)std::floor((rem_ms - 4.30) / 5.0);
                    if (kf <= 0) uncomp = true;
                    else {
                        int32_t cf = 0;
                        double rk = 1.0;
                        for (int32_t z = 0; z < kf; ++z) {
                            rk *= ch.temporal_rho;
                            int32_t mk = std::clamp((int32_t)std::llround(rk * m_now + (1.0 - rk) * m_bar), rg.min_mcs, rg.max_mcs);
                            cf += ch.wtab[mk][rg.prbs_per_slot];
                        }
                        uncomp = (eb - cap_full) > cf;
                    }
                }
            } else {
                uncomp = (f11 > 0.5 || f13 > 0.5);
                needs_u0 = (f12 > 0.5);
            }

            int32_t ct = 0;
            if (st.spec.is_periodic && st.spec.is_protected && !uncomp && eff_r_min >= 0) {
                int32_t b_u = allowed_bud[u];
                int32_t r_nom = std::min(eff_r_min, std::max(1, (int32_t)std::floor(0.60 * b_u)));
                int32_t r_h = (stress_latched && eff_r_stress > r_nom) ? std::min(b_u, std::max(r_nom, eff_r_stress)) : r_nom;
                int32_t rem_b = b_u - st.pub_miss_periods;
                if (rem_b == 0) ct = 3;
                else if (rem_b == 1 && r_h >= 1) ct = 2;
                else if (rem_b <= r_h) ct = 1;
            }
            double dl0 = o[0] - o[2], dl1 = o[1] - o[2];
            double bu0 = (st.spec.is_protected && dl0 >= 0.0) ? (4.0 * std::tanh(dl0 / 4.0)) : (v_t * std::tanh(dl0 / v_t));
            double bu1 = (st.spec.is_protected && dl1 >= 0.0) ? (4.0 * std::tanh(dl1 / 4.0)) : (v_t * std::tanh(dl1 / v_t));
            double lyap = (spec->use_vq && st.spec.is_protected && !uncomp) ? (vq_w * q_rc[u]) : 0.0;
            cands.push_back({u, eb, m_now, ch.min_width(m_now, eb, rg.prbs_per_slot), ct, needs_u0, bu0, bu1, lyap, rem_ms});
        }

        std::vector<bool> used(cands.size(), false);
        int32_t free_p[2] = {rg.prbs_per_slot, rg.prbs_per_slot};
        int32_t cnt_p[2] = {0, 0};
        std::vector<std::pair<int32_t, int32_t>> raw_chosen;

        for (int32_t g = 0; g < rg.max_grants_batch; ++g) {
            std::tuple<int, int, int, int, double, int, double> best_k = {0, 0, 0, 0, 0.0, 0, 0.0};
            int32_t best_i = -1, best_pos = -1, best_w = 0;
            for (int32_t pos = 0; pos < 2; ++pos) {
                if (cnt_p[pos] >= rg.max_grants_slot || free_p[pos] <= 0) continue;
                for (size_t i = 0; i < cands.size(); ++i) {
                    if (used[i]) continue;
                    const auto &c = cands[i];
                    int32_t w = (free_p[pos] >= c.w_full) ? c.w_full : ch.min_width(c.m_now, c.eb, free_p[pos]);
                    int32_t cap = ch.wtab[c.m_now][w];
                    if (cap <= 0) continue;
                    bool fin = cap >= c.eb;
                    double frac = fin ? 1.0 : ((double)cap / (double)c.eb);
                    double g_pos = fin ? ((pos == 0) ? 1.0 : (c.needs_u0 ? 0.0 : 0.35)) : ((pos == 1) ? 1.0 : 0.85);
                    double bu = (pos == 0) ? c.base_u0 : c.base_u1;
                    double sc = bu * (0.35 + 0.65 * frac) - prb_w * ((double)w / (double)rg.prbs_per_slot) + c.lyap_u0 * g_pos;
                    std::tuple<int, int, int, int, double, int, double> key;
                    if (c.ct > 0 && !(pos == 1 && c.needs_u0)) {
                        bool f_sr = stress_latched || c.needs_u0 || c.ct >= 2 || ledgers[c.u].retry_debt_bytes > 0 || ledgers[c.u].pub_miss_periods >= 1;
                        int sp = f_sr ? (((pos == 0 && fin) || (pos == 1 && !fin)) ? 1 : 0) : 0;
                        int tharq = (pos == 0 && fin && (stress_latched || c.ct == 3) && ledgers[c.u].spec.nom_dl_ns <= 20 * MS) ? 1 : 0;
                        key = {1, (pos == 0 && c.needs_u0) ? 1 : 0, (c.ct == 3) ? 1 : 0, tharq, -std::round(c.rem_ms * 100.0) / 100.0, sp, sc + 0.1 * c.ct};
                    } else {
                        key = {0, 0, 0, 0, 0.0, 0, sc};
                    }
                    if (key > best_k) {
                        best_k = key;
                        best_i = (int32_t)i;
                        best_pos = pos;
                        best_w = w;
                    }
                }
            }
            if (best_i < 0) break;
            used[best_i] = true;
            free_p[best_pos] -= best_w;
            cnt_p[best_pos] += 1;
            raw_chosen.push_back({cands[best_i].u, best_pos});
        }
        return order_slots(raw_chosen, est_b, batch, ch, rg);
    }

    /* 9.3 DeepMLP `18 -> 24 -> 16 -> 3` (`909p`) Policy */
    std::vector<std::pair<int32_t, int32_t>> run_deep_mlp(
        int32_t batch, int64_t cut_ns, const std::vector<int32_t> &elig, const std::vector<int32_t> &est_b,
        const std::vector<GnbUeLedger> &ledgers, IndepCppSubbandChannel &ch, const SimRegimeSpec &rg,
        int32_t eff_r_min, int32_t eff_r_stress
    ) {
        const auto &th = spec->theta;
        double max_debt = 0.0;
        if (spec->use_vq) for (int32_t u = 0; u < num_ues; ++u) if (ledgers[u].spec.is_protected) max_debt = std::max(max_debt, q_rc[u]);
        double starv_gate = 1.0 / (1.0 + 3.0 * std::max(0.0, max_debt));
        double g_scale = 4.0 / (double)std::max(1, rg.max_grants_batch);
        int32_t n_el_eff = std::max(1, (int32_t)std::llround((double)elig.size() * g_scale));
        double f17 = 0.5 * ((n_el_eff > 16) ? 2.0 : ((double)n_el_eff / 8.0));

        struct DItem { int32_t u, eb, m_now, ct; bool needs_u0; double l0, l1, ls, rem_ms; };
        std::vector<DItem> items;
        for (int32_t u : elig) {
            const auto &st = ledgers[u];
            int32_t eb = est_b[u];
            int32_t m_now = ch.public_mcs(u, batch);
            int32_t m_bar = ch.public_mean_mcs(u);
            int32_t cap_full = ch.wtab[m_now][rg.prbs_per_slot];
            double rem_ms = rem_ms_for_ue(st, cut_ns);
            double comp1 = (cap_full >= eb) ? 1.0 : 0.0;
            double f11 = (st.spec.is_periodic && rem_ms < 4.65) ? 1.0 : 0.0;
            double f12 = (comp1 > 0.5 && rem_ms >= 4.65 && rem_ms < 9.70) ? 1.0 : 0.0;
            double f13 = (st.spec.is_periodic && comp1 < 0.5 && rem_ms < 9.65) ? 1.0 : 0.0;
            double f14 = (comp1 < 0.5 && rem_ms >= 9.65 && rem_ms <= 15.2) ? 1.0 : 0.0;
            double f15 = spec->use_vq ? std::min(2.5, q_rc[u]) : 0.0;
            double f16 = (spec->use_vq && !st.spec.is_periodic) ? (std::tanh(std::max(0.0, st.vq_starvation) / 2.0) * starv_gate) : 0.0;
            std::array<double, 18> f = {
                (st.spec.cls_code == 0) ? 1.0 : 0.0, (st.spec.cls_code == 1) ? 1.0 : 0.0, (st.spec.cls_code == 2) ? 1.0 : 0.0,
                std::min(1.5, (double)eb / 1000.0), std::clamp(rem_ms / 20.0, -0.5, 1.5), ((double)m_now - 5.0) / 11.0,
                (double)(m_now - m_bar) / 5.0, comp1, std::min(1.5, (double)cap_full / (double)eb),
                std::min(0.99, (double)st.acked_since_empty / (double)st.spec.nom_ip_b), (st.retry_debt_bytes > 0) ? 1.0 : 0.0,
                f11, f12, f13, f14, f15, f16, f17
            };
            /* 18 -> 24 -> 16 -> 3 */
            int32_t idx = 0;
            std::array<double, 24> h1{};
            for (int32_t r = 0; r < 24; ++r) {
                double s = th[18 * 24 + r];
                for (int32_t j = 0; j < 18; ++j) s += th[r * 18 + j] * f[j];
                h1[r] = std::tanh(s);
            }
            idx = 18 * 24 + 24;
            std::array<double, 16> h2{};
            for (int32_t r = 0; r < 16; ++r) {
                double s = th[idx + 24 * 16 + r];
                for (int32_t j = 0; j < 24; ++j) s += th[idx + r * 24 + j] * h1[j];
                h2[r] = std::tanh(s);
            }
            idx += 24 * 16 + 16;
            std::array<double, 3> out_l = {th[idx + 48], th[idx + 49], th[idx + 50]};
            for (int32_t k = 0; k < 3; ++k) for (int32_t j = 0; j < 16; ++j) out_l[k] += th[idx + k * 16 + j] * h2[j];

            bool uncomp = (f11 > 0.5 || f13 > 0.5);
            bool needs_u0 = st.spec.is_periodic ? (cap_full >= eb && rem_ms >= 4.30 && rem_ms < 9.30) : (f12 > 0.5);
            int32_t ct = 0;
            if (st.spec.is_periodic && st.spec.is_protected && !uncomp && eff_r_min >= 0) {
                int32_t b_u = allowed_bud[u];
                int32_t r_nom = std::min(eff_r_min, std::max(1, (int32_t)std::floor(0.60 * b_u)));
                int32_t r_h = (stress_latched && eff_r_stress > r_nom) ? std::min(b_u, std::max(r_nom, eff_r_stress)) : r_nom;
                int32_t rem_b = b_u - st.pub_miss_periods;
                if (rem_b == 0) ct = 3;
                else if (rem_b == 1 && r_h >= 1) ct = 2;
                else if (rem_b <= r_h) ct = 1;
            }
            items.push_back({u, eb, m_now, ct, needs_u0, out_l[0], out_l[1], out_l[2], rem_ms});
        }
        std::vector<bool> used(items.size(), false);
        int32_t free_p[2] = {rg.prbs_per_slot, rg.prbs_per_slot}, cnt_p[2] = {0, 0};
        std::vector<std::pair<int32_t, int32_t>> raw_chosen;
        for (int32_t g = 0; g < rg.max_grants_batch; ++g) {
            std::tuple<int, int, double, double> best_k = {0, 0, 0.0, 0.0};
            int32_t bi = -1, bp = -1, bw = 0;
            for (int32_t pos = 0; pos < 2; ++pos) {
                if (cnt_p[pos] >= rg.max_grants_slot || free_p[pos] <= 0) continue;
                for (size_t i = 0; i < items.size(); ++i) {
                    if (used[i]) continue;
                    const auto &it = items[i];
                    int32_t w = ch.min_width(it.m_now, it.eb, free_p[pos]);
                    int32_t cap = ch.wtab[it.m_now][w];
                    if (cap <= 0) continue;
                    double frac = std::min(1.0, (double)cap / (double)it.eb);
                    double sc = (((pos == 0) ? it.l0 : it.l1) - it.ls) * (0.35 + 0.65 * frac) - 0.06 * ((double)w / (double)rg.prbs_per_slot);
                    bool g_ok = !(pos == 1 && it.needs_u0);
                    std::tuple<int, int, double, double> k = (it.ct > 0 && g_ok)
                        ? std::make_tuple(1, (pos == 0 && it.needs_u0) ? 1 : 0, -it.rem_ms, sc + 0.1 * it.ct)
                        : std::make_tuple(0, 0, 0.0, sc);
                    if (k > best_k) { best_k = k; bi = (int32_t)i; bp = pos; bw = w; }
                }
            }
            if (bi < 0) break;
            used[bi] = true; free_p[bp] -= bw; cnt_p[bp] += 1;
            raw_chosen.push_back({items[bi].u, bp});
        }
        return order_slots(raw_chosen, est_b, batch, ch, rg);
    }

    /* 9.4 Published Baseline 1: Zhang et al. (2024) `arXiv:2411.01766` Lyapunov-Guided PPO (`10 -> 24 -> 12 -> 3`) */
    std::vector<std::pair<int32_t, int32_t>> run_lit_zhang2024_lyapppo(
        int32_t batch, int64_t cut_ns, const std::vector<int32_t> &elig, const std::vector<int32_t> &est_b,
        const std::vector<GnbUeLedger> &ledgers, IndepCppSubbandChannel &ch, const SimRegimeSpec &rg
    ) {
        const auto &th = spec->theta;
        /* 10D Zhang2024 state: [is_plc, is_vis, is_asy, q_bytes_kb, rem_20ms, cqi_norm, retx_flag, vq_lyap, starv_q, load_norm] */
        double load_n = std::min(1.5, (double)elig.size() / (double)std::max(1, 2 * rg.max_grants_batch));
        struct ZItem { int32_t u, eb, m_now; double l0, l1, ls, vq_d; };
        std::vector<ZItem> items;
        for (int32_t u : elig) {
            const auto &st = ledgers[u];
            int32_t m_now = ch.public_mcs(u, batch);
            double rem_ms = rem_ms_for_ue(st, cut_ns);
            std::array<double, 10> x = {
                (st.spec.cls_code == 0) ? 1.0 : 0.0,
                (st.spec.cls_code == 1) ? 1.0 : 0.0,
                (st.spec.cls_code == 2) ? 1.0 : 0.0,
                std::min(1.5, (double)est_b[u] / 1000.0),
                std::clamp(rem_ms / 20.0, -0.5, 1.5),
                ((double)m_now - 5.0) / 11.0,
                (st.retry_debt_bytes > 0) ? 1.0 : 0.0,
                std::min(3.0, q_rc[u]),
                st.spec.is_periodic ? 0.0 : std::min(2.0, st.vq_starvation / 4.0),
                load_n
            };
            std::array<double, 24> h1{};
            for (int32_t r = 0; r < 24; ++r) {
                double s = th[10 * 24 + r];
                for (int32_t j = 0; j < 10; ++j) s += th[r * 10 + j] * x[j];
                h1[r] = std::tanh(s);
            }
            int32_t off = 10 * 24 + 24;
            std::array<double, 12> h2{};
            for (int32_t r = 0; r < 12; ++r) {
                double s = th[off + 24 * 12 + r];
                for (int32_t j = 0; j < 24; ++j) s += th[off + r * 24 + j] * h1[j];
                h2[r] = std::tanh(s);
            }
            off += 24 * 12 + 12;
            std::array<double, 3> out_l = {th[off + 36], th[off + 37], th[off + 38]};
            for (int32_t k = 0; k < 3; ++k) for (int32_t j = 0; j < 12; ++j) out_l[k] += th[off + k * 12 + j] * h2[j];
            double w_dpp = (th.size() > (size_t)(off + 39)) ? softplus_c(th[off + 39]) : 0.35;
            items.push_back({u, est_b[u], m_now, out_l[0], out_l[1], out_l[2], st.spec.is_protected ? (w_dpp * q_rc[u]) : 0.0});
        }
        std::vector<bool> used(items.size(), false);
        int32_t free_p[2] = {rg.prbs_per_slot, rg.prbs_per_slot}, cnt_p[2] = {0, 0};
        std::vector<std::pair<int32_t, int32_t>> raw_chosen;
        for (int32_t g = 0; g < rg.max_grants_batch; ++g) {
            double best_sc = 0.0;
            int32_t bi = -1, bp = -1, bw = 0;
            for (int32_t pos = 0; pos < 2; ++pos) {
                if (cnt_p[pos] >= rg.max_grants_slot || free_p[pos] <= 0) continue;
                for (size_t i = 0; i < items.size(); ++i) {
                    if (used[i]) continue;
                    const auto &it = items[i];
                    int32_t w = ch.min_width(it.m_now, it.eb, free_p[pos]);
                    int32_t cap = ch.wtab[it.m_now][w];
                    if (cap <= 0) continue;
                    double frac = std::min(1.0, (double)cap / (double)it.eb);
                    /* Zhang et al. (2024) standard symmetric slot drift-plus-penalty (no U0/U1 TSN gate discount) */
                    double sc = (((pos == 0) ? it.l0 : it.l1) - it.ls) + it.vq_d * frac - 0.05 * ((double)w / (double)rg.prbs_per_slot);
                    if (sc > best_sc) { best_sc = sc; bi = (int32_t)i; bp = pos; bw = w; }
                }
            }
            if (bi < 0) break;
            used[bi] = true; free_p[bp] -= bw; cnt_p[bp] += 1;
            raw_chosen.push_back({items[bi].u, bp});
        }
        return order_slots(raw_chosen, est_b, batch, ch, rg);
    }

    /* 9.5 Published Baseline 2: JointFlow (IEEE 2025) / Becker et al. Gate-Window-Aware Wireless-TSN Scheduler */
    std::vector<std::pair<int32_t, int32_t>> run_lit_jointflow2025(
        int32_t batch, int64_t cut_ns, const std::vector<int32_t> &elig, const std::vector<int32_t> &est_b,
        const std::vector<GnbUeLedger> &ledgers, IndepCppSubbandChannel &ch, const SimRegimeSpec &rg
    ) {
        double w_prot = (spec->hyper.size() > 0) ? spec->hyper[0] : 5.5;
        double w_gate = (spec->hyper.size() > 1) ? spec->hyper[1] : 2.2;
        double w_se   = (spec->hyper.size() > 2) ? spec->hyper[2] : 0.85;
        double w_def  = (spec->hyper.size() > 3) ? spec->hyper[3] : 8.0;

        std::vector<bool> used(elig.size(), false);
        int32_t free_p[2] = {rg.prbs_per_slot, rg.prbs_per_slot}, cnt_p[2] = {0, 0};
        std::vector<std::pair<int32_t, int32_t>> raw_chosen;

        for (int32_t g = 0; g < rg.max_grants_batch; ++g) {
            double best_sc = -1e18;
            int32_t bi = -1, bp = -1, bw = 0;
            for (int32_t pos = 0; pos < 2; ++pos) {
                if (cnt_p[pos] >= rg.max_grants_slot || free_p[pos] <= 0) continue;
                /* Exact egress arrival to IEEE 802.1Qbv gate: U0 (+4.0+0.5+0.5=+5.0ms -> +0.10ms wait), U1 (+5.5ms -> +4.60ms wait!) */
                double gate_eff_ms = (pos == 0) ? 4.65 : 9.65;
                for (size_t i = 0; i < elig.size(); ++i) {
                    if (used[i]) continue;
                    int32_t u = elig[i];
                    const auto &st = ledgers[u];
                    int32_t m_now = ch.public_mcs(u, batch);
                    int32_t w = ch.min_width(m_now, est_b[u], free_p[pos]);
                    int32_t cap = ch.wtab[m_now][w];
                    if (cap <= 0) continue;
                    bool fin = cap >= est_b[u];
                    double rem_ms = rem_ms_for_ue(st, cut_ns);
                    if (fin && rem_ms < 4.30) continue;
                    double post_gate_slack = rem_ms - (fin ? gate_eff_ms : (gate_eff_ms + 5.0));
                    double gate_miss_pen = (post_gate_slack < 0.0) ? -15.0 : 0.0;
                    double urg = 1.0 / std::max(0.6, rem_ms);
                    double se = ((double)std::min(cap, est_b[u]) / (double)std::max(1, w)) / 40.0;
                    int32_t tot_p = st.pub_comp_periods + st.pub_miss_periods;
                    double sla_def = (st.spec.is_protected && tot_p > 0)
                        ? std::max(0.0, (double)st.pub_miss_periods / (double)tot_p - (1.0 - st.spec.sla_target))
                        : 0.0;
                    double cls_b = st.spec.is_protected ? w_prot : 1.0;
                    double gate_b = (pos == 0 && fin && rem_ms <= 16.0)
                        ? (w_gate * (st.spec.is_protected ? 1.5 : 0.75))
                        : ((pos == 1 && !fin) ? (0.4 * w_gate) : 0.0);
                    double sc = cls_b * (4.0 * urg + w_def * sla_def) + gate_b + gate_miss_pen + w_se * se - 0.18 * ((double)w / (double)rg.prbs_per_slot);
                    if (sc > best_sc) { best_sc = sc; bi = (int32_t)i; bp = pos; bw = w; }
                }
            }
            if (bi < 0) break;
            used[bi] = true; free_p[bp] -= bw; cnt_p[bp] += 1;
            raw_chosen.push_back({elig[bi], bp});
        }
        return order_slots(raw_chosen, est_b, batch, ch, rg);
    }

    /* 9.6 3GPP Configured Grant Type-1 Periodic Reservation + Proportional Fair Residual */
    std::vector<std::pair<int32_t, int32_t>> run_cg_type1_pf(
        int32_t batch, int64_t cut_ns, const std::vector<int32_t> &elig, const std::vector<int32_t> &est_b,
        const std::vector<GnbUeLedger> &ledgers, IndepCppSubbandChannel &ch, const SimRegimeSpec &rg
    ) {
        (void)cut_ns;
        std::vector<bool> used(num_ues, false);
        int32_t free_p[2] = {rg.prbs_per_slot, rg.prbs_per_slot}, cnt_p[2] = {0, 0};
        std::vector<std::pair<int32_t, int32_t>> raw_chosen;
        /* Fixed periodic CG Type-1 slots for PLC + Vision */
        for (int32_t u : elig) {
            if ((int32_t)raw_chosen.size() >= rg.max_grants_batch) break;
            if (!ledgers[u].spec.is_periodic) continue;
            int32_t pos = (ledgers[u].spec.cls_code == 0) ? 0 : 1;
            if (cnt_p[pos] >= rg.max_grants_slot) pos = 1 - pos;
            if (cnt_p[pos] >= rg.max_grants_slot || free_p[pos] <= 0) continue;
            int32_t m = ch.public_mcs(u, batch);
            int32_t w = ch.min_width(m, est_b[u], free_p[pos]);
            if (w > 0 && ch.wtab[m][w] > 0) {
                used[u] = true; free_p[pos] -= w; cnt_p[pos] += 1;
                raw_chosen.push_back({u, pos});
            }
        }
        /* PF residual for remaining UEs */
        while ((int32_t)raw_chosen.size() < rg.max_grants_batch) {
            double best = -1e18;
            int32_t bu = -1, bp = -1, bw = 0;
            for (int32_t pos = 0; pos < 2; ++pos) {
                if (cnt_p[pos] >= rg.max_grants_slot || free_p[pos] <= 0) continue;
                for (int32_t u : elig) {
                    if (used[u]) continue;
                    int32_t m = ch.public_mcs(u, batch);
                    int32_t w = ch.min_width(m, est_b[u], free_p[pos]);
                    int32_t cap = ch.wtab[m][w];
                    if (cap <= 0) continue;
                    double pf = ((double)cap / (double)std::max(1, w)) * (1.0 + 0.35 * ledgers[u].vq_starvation);
                    if (pf > best) { best = pf; bu = u; bp = pos; bw = w; }
                }
            }
            if (bu < 0) break;
            used[bu] = true; free_p[bp] -= bw; cnt_p[bp] += 1;
            raw_chosen.push_back({bu, bp});
        }
        return order_slots(raw_chosen, est_b, batch, ch, rg);
    }
};

/* 10. Full Episode Discrete-Event Simulator (8-HARQ + Short-BSR + IEEE 802.1Qbv TAS) */
struct EpMetrics {
    double met = 0.0;
    double sf = 0.0;
    double plc = 0.0;
    double vis = 0.0;
    double async_aet = 0.0;
    double async_wue = 0.0;
    double prb_util = 0.0;
    double emp_bler = 0.0;
};

static EpMetrics simulate_one_episode(int32_t ep, const SimRegimeSpec &rg, const PolicySpec &ps) {
    const int64_t ep_dur_ns = 5000 * MS;
    const int64_t drain_ns = 100 * MS;
    const int32_t src_batches = (int32_t)(ep_dur_ns / PERIOD_NS);
    const int32_t tot_batches = (int32_t)((ep_dur_ns + drain_ns) / PERIOD_NS);
    const int32_t n_u = rg.num_ues;

    /* 10.1 Generate Exogenous Industrial Mixed-Uplink Workload */
    std::vector<AppMsg> msgs;
    struct RawMsg { int64_t born; int32_t u, cls, seq, app_b; int64_t due; };
    std::vector<RawMsg> raw;
    int32_t n_plc = n_u / 4, n_vis = n_u / 4;
    for (int32_t u = 0; u < n_u; ++u) {
        UeClassInfo ci = get_ue_class_info(u, n_u);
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
        if (a.born != b.born) return a.born < b.born;
        if (a.u != b.u) return a.u < b.u;
        return a.seq < b.seq;
    });
    msgs.reserve(raw.size());
    for (int32_t id = 0; id < (int32_t)raw.size(); ++id) {
        const auto &r = raw[id];
        int32_t np = (r.app_b + MTU_PAYLOAD_BYTES - 1) / MTU_PAYLOAD_BYTES;
        int32_t rb = r.app_b + UDP_IPV4_BYTES * np;
        msgs.push_back({id, r.u, r.cls, r.seq, r.born, r.due, r.app_b, rb, np, rb, 0, 0, -1});
    }

    /* 10.2 Initialize Private UE Queues + 8-Process UL HARQ + Public gNB Ledgers + Channel */
    std::vector<std::vector<int32_t>> ue_active_q(n_u);
    std::vector<std::array<HarqProc, MAX_HARQ_PROCS>> ue_harq(n_u);
    std::vector<bool> sr_triggered(n_u, false);

    std::vector<GnbUeLedger> ledgers(n_u);
    for (int32_t u = 0; u < n_u; ++u) {
        ledgers[u].spec = get_ue_class_info(u, n_u);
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
    ch.init(ep, rg, tot_batches);
    PolicyRuntime prt;
    prt.init(ps, n_u, ep_dur_ns);

    std::vector<PendingCtrlEvent> ctrl_q;
    std::vector<TasFrame> tas_q;
    int64_t tas_cursor_ns = 0;
    size_t msg_cursor = 0;
    int64_t total_prb_used = 0;

    auto ue_buffer_bytes = [&](int32_t u, int64_t now_ns) {
        /* Drop expired unsent messages at UE (PDCP discardTimer) */
        std::vector<int32_t> kept;
        for (int32_t mid : ue_active_q[u]) {
            if (msgs[mid].due_ns <= now_ns && msgs[mid].rem_to_pull > 0) {
                msgs[mid].rem_to_pull = 0;
            }
            if (msgs[mid].rem_to_pull > 0) kept.push_back(mid);
        }
        ue_active_q[u].swap(kept);
        int32_t tot = 0;
        for (int32_t mid : ue_active_q[u]) tot += msgs[mid].rem_to_pull;
        for (int32_t hp = 0; hp < MAX_HARQ_PROCS; ++hp) {
            if (ue_harq[u][hp].awaiting_retx) tot += ue_harq[u][hp].payload_bytes();
        }
        return tot;
    };

    auto advance_tas_port = [&](int64_t up_to_ns) {
        /* IEEE 802.1Qbv 100 Mbps cyclic TAS port: 5ms cycle, open [c*5ms + 100us, c*5ms + 420us) */
        size_t head = 0;
        while (head < tas_q.size()) {
            const TasFrame &fr = tas_q[head];
            int64_t t_earliest = std::max(tas_cursor_ns, fr.ready_ns);
            if (t_earliest > up_to_ns) break;
            int64_t tx_dur_ns = (int64_t)fr.wire_bytes * 80LL; /* 100 Mbps = 80 ns / byte */
            int64_t cyc = t_earliest / PERIOD_NS;
            int64_t tx_start = -1;
            for (int32_t step = 0; step < 8; ++step) {
                int64_t open_ns = (cyc + step) * PERIOD_NS + 100 * US;
                int64_t close_ns = open_ns + 320 * US;
                int64_t cand_s = std::max(t_earliest, open_ns);
                if (cand_s + tx_dur_ns <= close_ns) {
                    tx_start = cand_s;
                    break;
                }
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

        /* Enqueue arrivals <= cut_ns & advance 802.1Qbv TAS before cut_ns */
        while (msg_cursor < msgs.size() && msgs[msg_cursor].born_ns <= cut_ns) {
            int32_t u = msgs[msg_cursor].ue;
            if (ue_active_q[u].empty()) sr_triggered[u] = true;
            ue_active_q[u].push_back((int32_t)msg_cursor);
            msg_cursor += 1;
        }
        advance_tas_port(cut_ns - 1);

        /* Publish strictly causal (`pub_ns < cut_ns`) radio & NW-TT events to gNB ledger */
        std::vector<PendingCtrlEvent> future_ctrl;
        for (const auto &ev : ctrl_q) {
            if (ev.pub_ns < cut_ns) {
                auto &st = ledgers[ev.ue];
                if (ev.kind == 0) { /* PUCCH SR */
                    if (ev.sample_ns > st.sr_sample_ns) {
                        st.sr_sample_ns = ev.sample_ns;
                        st.sr_serial = ev.serial;
                        st.refresh_since(ev.pub_ns);
                    }
                } else if (ev.kind == 1) { /* PUSCH ACK + 5-bit Short BSR */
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
                        st.bsr_sample_ns = ev.sample_ns;
                        st.bsr_pub_ns = ev.pub_ns;
                        st.bsr_serial = ev.serial;
                        st.lower_bytes = lo_b;
                        st.upper_bytes = hi_b;
                        st.post_bsr_empty_ack_cap = 0;
                        if (hi_b == 0 && st.retry_debt_bytes == 0) st.acked_since_empty = 0;
                        else st.acked_since_empty += ev.bytes_val;
                    }
                    st.refresh_since(ev.pub_ns);
                } else if (ev.kind == 2) { /* PUSCH NACK */
                    bool was_retx = false;
                    for (auto it = st.inflight.begin(); it != st.inflight.end(); ++it) {
                        if (it->serial == ev.serial) {
                            was_retx = it->is_retx;
                            st.inflight.erase(it);
                            break;
                        }
                    }
                    if (!was_retx) {
                        st.retry_debt_bytes += ev.bytes_val;
                        st.retry_pending_cnt += 1;
                    }
                    st.refresh_since(ev.pub_ns);
                } else if (ev.kind == 3) { /* NW-TT Egress Completion */
                    if (ev.sample_ns <= ev.due_ns) {
                        if (st.spec.is_periodic && ev.seq_in_ue < (int32_t)st.timely_cyc.size()) {
                            st.timely_cyc[ev.seq_in_ue] = true;
                        } else if (!st.spec.is_periodic) {
                            st.vq_starvation = std::max(0.0, st.vq_starvation - 0.85);
                        }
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

        /* gNB Scheduler Decision at `cut_ns = base + 0.5 ms` */
        auto grants = prt.select_grants(batch, cut_ns, ledgers, ch, rg);

        /* Execute UL Slots U0 (+4.0 ms) and U1 (+4.5 ms) */
        std::vector<bool> granted_in_batch(n_u, false);
        for (const auto &g : grants) {
            if (g.first >= 0 && g.first < n_u) granted_in_batch[g.first] = true;
        }
        for (int32_t pos = 0; pos < 2; ++pos) {
            int64_t slot_start = base_ns + ((pos == 0) ? SLOT_OFF_U0_NS : SLOT_OFF_U1_NS);
            int64_t slot_end = slot_start + SLOT_NS;
            while (msg_cursor < msgs.size() && msgs[msg_cursor].born_ns <= slot_start) {
                int32_t u = msgs[msg_cursor].ue;
                if (ue_active_q[u].empty()) sr_triggered[u] = true;
                ue_active_q[u].push_back((int32_t)msg_cursor);
                msg_cursor += 1;
            }

            /* 3GPP TS 38.213 1-bit PUCCH Format-0 SR at U1 (+4.5 ms), decoded at slot_end (+5.0 ms < +5.5 ms next cut) */
            if (pos == 1) {
                for (int32_t u = 0; u < n_u; ++u) {
                    int32_t rb = ue_buffer_bytes(u, slot_start);
                    if (!granted_in_batch[u] && rb > 0) {
                        sr_triggered[u] = false;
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

                /* Select 1 of 8 UL HARQ processes: prioritize oldest `awaiting_retx`, else free process */
                int32_t hp_sel = -1;
                int64_t best_t = INT64_MAX;
                for (int32_t hp = 0; hp < MAX_HARQ_PROCS; ++hp) {
                    if (ue_harq[u][hp].awaiting_retx && ue_harq[u][hp].ready_retx_ns <= slot_start && ue_harq[u][hp].ready_retx_ns < best_t) {
                        best_t = ue_harq[u][hp].ready_retx_ns;
                        hp_sel = hp;
                    }
                }
                std::vector<HarqSeg> tx_segs;
                int32_t attempt = 1;
                int32_t used_b = 0;
                (void)ue_buffer_bytes(u, slot_start);

                if (hp_sel >= 0) {
                    auto &hp = ue_harq[u][hp_sel];
                    attempt = hp.attempt + 1;
                    std::vector<HarqSeg> leftover;
                    for (const auto &sg : hp.segs) {
                        if (used_b < cap_b) {
                            int32_t take = std::min(sg.bytes, cap_b - used_b);
                            tx_segs.push_back({sg.msg_idx, take});
                            used_b += take;
                            if (sg.bytes > take) leftover.push_back({sg.msg_idx, sg.bytes - take});
                        } else {
                            leftover.push_back(sg);
                        }
                    }
                    if (leftover.empty()) {
                        hp.awaiting_retx = false;
                        hp.segs.clear();
                    } else {
                        hp.segs.swap(leftover);
                    }
                } else {
                    for (int32_t hp = 0; hp < MAX_HARQ_PROCS; ++hp) {
                        if (!ue_harq[u][hp].awaiting_retx) { hp_sel = hp; break; }
                    }
                    if (hp_sel < 0) hp_sel = batch % MAX_HARQ_PROCS;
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
                sr_triggered[u] = false;

                int32_t serial = ++ledgers[u].issued;
                ledgers[u].last_issue_ns = slot_start;
                ledgers[u].inflight.push_back({serial, cap_b, attempt > 1});
                int64_t fb_pub = slot_end + DECODE_FWD_NS;

                if (used_b <= 0) {
                    /* Padding BSR-only MAC PDU */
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
                        hp.awaiting_retx = true;
                        hp.attempt = attempt;
                        hp.ready_retx_ns = fb_pub;
                        hp.segs = std::move(tx_segs);
                        ctrl_q.push_back({fb_pub, 2, u, slot_start, serial, 0, used_b, 0, 0, 0});
                    } else {
                        /* Max HARQ retransmissions exhausted -> RLC unacknowledged drop */
                        ctrl_q.push_back({fb_pub, 1, u, slot_start, serial, bsr_idx, 0, 0, 0, 0});
                    }
                }
            }

            /* End of slot `pos` */
        }
    }
    advance_tas_port(ep_dur_ns + drain_ns + 50 * MS);

    /* 10.3 Settle End-of-Episode Per-UE & Per-Class SLA Metrics */
    std::vector<int32_t> ue_tot(n_u, 0), ue_ok(n_u, 0);
    int32_t cls_tot[3] = {0, 0, 0}, cls_ok[3] = {0, 0, 0};
    for (const auto &m : msgs) {
        ue_tot[m.ue] += 1;
        cls_tot[m.cls_code] += 1;
        if (m.egress_done_ns >= 0 && m.egress_done_ns <= m.due_ns) {
            ue_ok[m.ue] += 1;
            cls_ok[m.cls_code] += 1;
        }
    }

    double sf_sum = 0.0;
    bool all_met = true;
    double async_wue = 1.0;
    for (int32_t u = 0; u < n_u; ++u) {
        UeClassInfo ci = get_ue_class_info(u, n_u);
        double rate = (ue_tot[u] > 0) ? ((double)ue_ok[u] / (double)ue_tot[u]) : 1.0;
        if (ci.is_protected) {
            if (rate + 1e-12 < ci.sla_target) {
                all_met = false;
                sf_sum += (ci.sla_target - rate);
            }
        } else {
            async_wue = std::min(async_wue, rate);
        }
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
    return em;
}

} /* namespace nr_tsn_sim */

int main(int argc, char **argv) {
    using namespace nr_tsn_sim;
    std::string pol_path;
    std::string out_path;
    int32_t ep_start = 1300;
    int32_t ep_count = 64;
    std::string only_regime = "all";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--policies" && i + 1 < argc) pol_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--ep-start" && i + 1 < argc) ep_start = std::atoi(argv[++i]);
        else if (a == "--ep-count" && i + 1 < argc) ep_count = std::atoi(argv[++i]);
        else if (a == "--regime" && i + 1 < argc) only_regime = argv[++i];
    }

    if (pol_path.empty() || out_path.empty()) {
        std::cerr << "Usage: indep_nr_tsn_stack_sim --policies <json> --out <json> [--ep-start 1300] [--ep-count 64] [--regime all]\n";
        return 2;
    }

    auto policies = load_exported_policies(pol_path);
    if (policies.empty()) {
        std::cerr << "Error: no policies loaded from " << pol_path << "\n";
        return 3;
    }

    std::vector<SimRegimeSpec> regimes = {
        {"cpp_16ue_nom",       16, 51,  2, 4, 0, 16,  0.0, 0.10, 0.45, 0.0, false},
        {"cpp_16ue_nom_raw",   16, 51,  2, 4, 0, 16,  0.0, 0.10, 0.45, 0.0, true},
        {"cpp_16ue_olla_shk",  16, 51,  2, 4, 0, 16, -1.0, 0.10, 0.18, 2.5, false},
        {"cpp_16ue_bler20",    16, 51,  2, 4, 0, 16, -2.6, 0.20, 0.35, 1.0, false},
        {"cpp_32ue_congested", 32, 106, 4, 8, 0, 16,  0.0, 0.10, 0.45, 0.0, false}
    };

    std::ofstream ofs(out_path);
    ofs << std::fixed << std::setprecision(6);
    ofs << "{\n  \"ep_start\": " << ep_start << ",\n  \"ep_count\": " << ep_count << ",\n  \"results\": [\n";
    bool first_rec = true;
    for (const auto &rg : regimes) {
        if (only_regime != "all" && rg.name != only_regime) continue;
        for (const auto &ps : policies) {
            if (!first_rec) ofs << ",\n";
            first_rec = false;
            double s_met = 0, s_sf = 0, s_plc = 0, s_vis = 0, s_aet = 0, s_wue = 0, s_prb = 0, s_bler = 0;
            ofs << "    {\"regime\": \"" << rg.name << "\", \"arm\": \"" << ps.arm << "\", \"seed\": " << ps.seed << ", \"ep_met\": [";
            std::vector<double> ep_aet_vec;
            ep_aet_vec.reserve(ep_count);
            for (int32_t k = 0; k < ep_count; ++k) {
                EpMetrics m = simulate_one_episode(ep_start + k, rg, ps);
                if (k > 0) ofs << ",";
                ofs << (m.met > 0.5 ? 1 : 0);
                ep_aet_vec.push_back(m.async_aet);
                s_met += m.met; s_sf += m.sf; s_plc += m.plc; s_vis += m.vis;
                s_aet += m.async_aet; s_wue += m.async_wue; s_prb += m.prb_util; s_bler += m.emp_bler;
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
                << ", \"emp_init_bler\": " << (s_bler * inv_n) << "}}";
        }
        std::cout << "[C++17 Stack] Completed regime=" << rg.name << " (" << policies.size() << " policy instances x " << ep_count << " eps)" << std::endl;
    }
    ofs << "\n  ]\n}\n";
    return 0;
}
