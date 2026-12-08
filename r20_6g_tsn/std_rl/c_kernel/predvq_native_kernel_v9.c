/*
 * Portable ISO C99 gNB Inference Kernel (`v9`) for Train-Deploy Consistent Risk-Conditioned
 * & Contract-Weighted Predictive VQ (`PredVQ-RL v9`, 256 Params).
 * Zero dynamic heap allocations; 100.000% IEEE-754 `decision_trace_sha256` bit-identity with Python.
 */
#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif
#include "predvq_native_kernel_v9.h"
#include <math.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static uint64_t pv9_qpc_freq = 0;
static inline uint64_t pv9_now_ns(void) {
    LARGE_INTEGER c;
    if (pv9_qpc_freq == 0) {
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        pv9_qpc_freq = (uint64_t)f.QuadPart;
    }
    QueryPerformanceCounter(&c);
    uint64_t ticks = (uint64_t)c.QuadPart;
    uint64_t sec = ticks / pv9_qpc_freq;
    uint64_t rem = ticks % pv9_qpc_freq;
    return sec * 1000000000ULL + (rem * 1000000000ULL) / pv9_qpc_freq;
}
#else
#include <time.h>
static inline uint64_t pv9_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}
#endif

static inline double pv9_min(double a, double b) { return (a < b) ? a : b; }
static inline double pv9_max(double a, double b) { return (a > b) ? a : b; }

static double pv9_softplus(double x) {
    if (x < -10.0) x = -10.0;
    if (x > 10.0) x = 10.0;
    return log1p(exp(x));
}

static inline double pv9_contract_weight(const PredVqV9Ctx *ctx, double sla_target) {
    if (!ctx->use_contract_weight) return 1.0;
    double eps_u = pv9_max(0.004, 1.0 - sla_target);
    return pv9_max(0.45, pv9_min(2.20, pow(0.02 / eps_u, ctx->contract_weight_exp)));
}

static inline double pv9_backlog_weight(const PredVqV9Ctx *ctx, double sla_target) {
    double om = pv9_contract_weight(ctx, sla_target);
    return ctx->split_backlog_pert_weight ? pv9_max(1.0, om) : om;
}

static inline int32_t pv9_min_width(const int32_t *wt, int32_t target_b, int32_t max_w) {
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

static double pv9_rem_surv(int32_t m_rem, int32_t s_allow, double e_init, double e_retx) {
    double q0 = 1.0 - e_init;
    double p0 = 1.0;
    for (int32_t z = 0; z < m_rem; ++z) p0 *= q0;
    if (s_allow <= 0) return p0;
    double p_1 = 1.0;
    for (int32_t z = 0; z < m_rem - 1; ++z) p_1 *= q0;
    double p1 = p0 + (double)m_rem * (e_init * (1.0 - e_retx)) * p_1;
    if (s_allow == 1) return pv9_min(1.0, p1);
    double p2;
    if (m_rem >= 2) {
        double p_2 = 1.0;
        for (int32_t z = 0; z < m_rem - 2; ++z) p_2 *= q0;
        double er1 = e_init * (1.0 - e_retx);
        p2 = p1 + 0.5 * (double)(m_rem * (m_rem - 1)) * (er1 * er1) * p_2;
    } else {
        p2 = 1.0 - e_init * (e_retx * e_retx);
    }
    return pv9_min(1.0, p2);
}

static void pv9_slot_attempts_and_miss(
    const PredVqV9Ctx *ctx,
    int32_t est_b,
    double rem_ms,
    int32_t cap_slot,
    int32_t cap_full,
    int32_t cap_bar,
    int32_t is_retx,
    double b_hat,
    int32_t pos,
    int32_t *out_n_att,
    double *out_pi_miss
) {
    if (est_b <= 0 || cap_slot <= 0 || cap_full <= 0) {
        *out_n_att = 0;
        *out_pi_miss = 1.0;
        return;
    }
    double b_cl = pv9_max(0.02, pv9_min(0.48, b_hat));
    int32_t min_ec = (est_b < cap_slot) ? est_b : cap_slot;
    int32_t tbs_bits = (min_ec * 8 + 24 > 64) ? (min_ec * 8 + 24) : 64;
    int32_t n_cb = (tbs_bits + 3839) / 3840;
    if (n_cb < 1) n_cb = 1;
    double e_init = (n_cb > 1) ? (1.0 - pow(1.0 - b_cl, (double)n_cb)) : b_cl;
    double e_retx = pv9_max(0.008, pv9_min(0.35, ctx->retx_factor * e_init));
    double e_first = is_retx ? e_retx : e_init;

    int32_t kappa_p = (pos == 0) ? ctx->kappa_u0 : ctx->kappa_u1;
    double deliv_p = (pos == 0) ? ctx->deliv_u0_ms : ctx->deliv_u1_ms;

    if (cap_slot >= est_b) {
        if (rem_ms < deliv_p) {
            *out_n_att = 0;
            *out_pi_miss = 1.0;
            return;
        }
        int32_t n_att = 1;
        for (int32_t r = 1; r < 4; ++r) {
            double t_r = (double)(kappa_p + (r - 1) * ctx->kappa_u0) * ctx->period_ms + (ctx->deliv_u0_ms + 0.30);
            if (rem_ms >= t_r) n_att = 1 + r;
            else break;
        }
        double pi_m = e_first * pow(e_retx, (double)(n_att - 1));
        *out_n_att = n_att;
        *out_pi_miss = pv9_min(1.0, pi_m);
        return;
    }

    int32_t rem_after = (est_b - cap_slot > 1) ? (est_b - cap_slot) : 1;
    int32_t cap_fut = (cap_full >= cap_bar) ? cap_full : ((cap_full + cap_bar) / 2);
    if (cap_fut < 1) cap_fut = 1;
    int32_t m_after = (int32_t)ceil((double)rem_after / (double)cap_fut);
    if (m_after < 1) m_after = 1;
    int32_t m_total = 1 + m_after;
    int32_t k_avail = (int32_t)floor((rem_ms - (ctx->deliv_u0_ms - 0.15)) / ctx->period_ms) + 1;
    int32_t slack_b = k_avail - m_total;
    if (slack_b < 0) {
        *out_n_att = 0;
        *out_pi_miss = 1.0;
        return;
    }
    int32_t m_rem = (m_after < 6) ? m_after : 6;
    int32_t k_u0 = (ctx->kappa_u0 > 1) ? ctx->kappa_u0 : 1;
    int32_t s_ok = slack_b / k_u0;
    double p_surv = (1.0 - e_first) * pv9_rem_surv(m_rem, s_ok, e_init, e_retx);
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
        p_surv += (e_first - pi_this) * pv9_rem_surv(m_rem, s_nk, e_init, e_retx);
    }
    double pi_tot = 1.0 - p_surv;
    *out_n_att = n_att;
    *out_pi_miss = pv9_min(1.0, pv9_max(0.0, pi_tot));
}

static double pv9_skip_miss(
    const PredVqV9Ctx *ctx,
    int32_t est_b,
    double rem_ms,
    int32_t cap_full,
    int32_t cap_bar,
    int32_t is_retx,
    double b_hat
) {
    double rem_next = rem_ms - ctx->period_ms;
    int32_t n_nx0 = 0;
    double pi_nx0 = 1.0;
    pv9_slot_attempts_and_miss(ctx, est_b, rem_next, cap_full, cap_full, cap_bar, is_retx, b_hat, 0, &n_nx0, &pi_nx0);
    if (is_retx && n_nx0 == 1) {
        int32_t n_nx1 = 0;
        double pi_nx1 = 1.0;
        pv9_slot_attempts_and_miss(ctx, est_b, rem_next, cap_full, cap_full, cap_bar, is_retx, b_hat, 1, &n_nx1, &pi_nx1);
        if (n_nx1 <= 0) {
            double b_cl = pv9_max(0.02, pv9_min(0.48, b_hat));
            pi_nx0 = pv9_min(1.0, pi_nx0 + b_cl);
        }
    }
    return pi_nx0;
}

static void pv9_predvq_terms(
    const PredVqV9Ctx *ctx,
    int32_t is_prot,
    double sla_target,
    double q_settled,
    int32_t n_u0,
    double pi_u0,
    int32_t n_u1,
    double pi_u1,
    double pi_skip,
    int32_t fin_u0,
    int32_t fin_u1,
    double risk_s,
    double *out_q0,
    double *out_q1
) {
    if (!is_prot || n_u0 <= 0) {
        *out_q0 = 0.0;
        *out_q1 = 0.0;
        return;
    }
    double om_p = pv9_contract_weight(ctx, sla_target);
    double om_q = ctx->split_backlog_pert_weight ? pv9_max(1.0, om_p) : om_p;
    double q_w = pv9_max(0.0, q_settled) * om_q;
    double save_u0 = pv9_max(0.0, pi_skip - pi_u0);
    double save_u1 = (n_u1 > 0) ? pv9_max(0.0, pi_skip - pi_u1) : 0.0;
    double g_u0 = fin_u0 ? 1.0 : 0.85;
    double g_u1;
    if (n_u1 <= 0) {
        g_u1 = 0.0;
    } else if (fin_u1) {
        double sr = (1.0 - pi_u1) / pv9_max(1e-4, 1.0 - pi_u0);
        g_u1 = pv9_max(0.0, pv9_min(1.0, sr * ctx->u1_drift_discount));
    } else {
        g_u1 = 1.0;
    }
    double rs = pv9_max(0.0, risk_s);
    double rs_q = pv9_min(1.0, rs);
    double lyap_w = (q_w + 0.5 * om_q) * ctx->eta_pred;
    double p0, p1;
    if (fin_u0) {
        p0 = rs_q * lyap_w * save_u0;
        p1 = (n_u1 > 0 && fin_u1) ? (rs_q * lyap_w * save_u1 * ctx->u1_drift_discount) : 0.0;
    } else {
        double s_frag = (n_u1 > 0) ? save_u1 : save_u0;
        double p_frag = rs_q * lyap_w * s_frag;
        p0 = 0.85 * p_frag;
        p1 = (n_u1 > 0) ? p_frag : 0.0;
    }
    double q_pert = q_w + ctx->pert_coef * om_p * rs;
    *out_q0 = q_pert * g_u0 + p0;
    *out_q1 = q_pert * g_u1 + p1;
}

PREDVQ_V9_API int32_t predvq_v9_sizeof_ctx(void) {
    return (int32_t)sizeof(PredVqV9Ctx);
}

PREDVQ_V9_API int32_t predvq_v9_analytical_wcop(int32_t n_ues, int32_t max_grants_batch) {
    if (n_ues < 0) n_ues = 0;
    if (n_ues > PREDVQ_V9_MAX_UES) n_ues = PREDVQ_V9_MAX_UES;
    if (max_grants_batch < 0) max_grants_batch = 0;
    if (max_grants_batch > PREDVQ_V9_MAX_GRANTS) max_grants_batch = PREDVQ_V9_MAX_GRANTS;
    /* `21 -> 10 -> 3` MLP (493 ops/UE) + parametric HARQ survival (62 ops/UE) + greedy selection */
    return n_ues * 555 + max_grants_batch * 2 * n_ues * 30 + 32;
}

PREDVQ_V9_API void predvq_v9_init_ctx(
    const double theta[PREDVQ_V9_NUM_PARAMS],
    int32_t mode_code,
    int32_t mask_class_identity,
    int32_t use_contract_weight,
    int32_t split_backlog_pert_weight,
    int32_t use_log_f1,
    int32_t use_risk_input_feat,
    double v_max,
    double eta_pred,
    double pert_coef,
    double contract_weight_exp,
    double u1_drift_discount,
    double period_ms,
    double deliv_u0_ms,
    double deliv_u1_ms,
    double retx_factor,
    int32_t kappa_u0,
    int32_t kappa_u1,
    int32_t prbs_per_slot,
    int32_t max_grants_slot,
    int32_t max_grants_batch,
    PredVqV9Ctx *out_ctx
) {
    int32_t idx = 0;
    for (int32_t h = 0; h < PREDVQ_V9_HIDDEN_DIM; ++h) {
        for (int32_t i = 0; i < PREDVQ_V9_INPUT_DIM; ++i) out_ctx->w1[h][i] = theta[idx++];
    }
    for (int32_t h = 0; h < PREDVQ_V9_HIDDEN_DIM; ++h) out_ctx->b1[h] = theta[idx++];
    for (int32_t o = 0; o < PREDVQ_V9_OUTPUT_DIM; ++o) {
        for (int32_t h = 0; h < PREDVQ_V9_HIDDEN_DIM; ++h) out_ctx->w2[o][h] = theta[idx++];
    }
    for (int32_t o = 0; o < PREDVQ_V9_OUTPUT_DIM; ++o) out_ctx->b2[o] = theta[idx++];
    idx++; /* V9_IDX_V0 */
    out_ctx->prb_weight = 0.08 * pv9_softplus(theta[idx++]);
    out_ctx->vq_drift_weight = (mode_code != 2) ? pv9_softplus(theta[idx]) : 0.0;
    out_ctx->v_max = v_max;
    out_ctx->eta_pred = eta_pred;
    out_ctx->pert_coef = pert_coef;
    out_ctx->contract_weight_exp = contract_weight_exp;
    out_ctx->u1_drift_discount = u1_drift_discount;
    out_ctx->period_ms = period_ms;
    out_ctx->deliv_u0_ms = deliv_u0_ms;
    out_ctx->deliv_u1_ms = deliv_u1_ms;
    out_ctx->retx_factor = retx_factor;
    out_ctx->kappa_u0 = kappa_u0;
    out_ctx->kappa_u1 = kappa_u1;
    out_ctx->prbs_per_slot = prbs_per_slot;
    out_ctx->max_grants_slot = max_grants_slot;
    out_ctx->max_grants_batch = max_grants_batch;
    out_ctx->mode_code = mode_code;
    out_ctx->mask_class_identity = mask_class_identity;
    out_ctx->use_contract_weight = use_contract_weight;
    out_ctx->split_backlog_pert_weight = split_backlog_pert_weight;
    out_ctx->use_log_f1 = use_log_f1;
    out_ctx->use_risk_input_feat = use_risk_input_feat;
    out_ctx->_pad0 = 0;
}

PREDVQ_V9_API int32_t predvq_v9_step_256(
    const PredVqV9Ctx *ctx,
    const int32_t width_table[PREDVQ_V9_MAX_MCS][PREDVQ_V9_MAX_PRBS],
    const PredVqV9UeIn *elig,
    int32_t n_elig,
    int32_t next_tscai,
    double v_t,
    double b_hat,
    double max_prot_debt,
    PredVqV9GrantOut *out_grants,
    uint64_t *out_kernel_ns
) {
    uint64_t t_start = pv9_now_ns();
    if (n_elig <= 0) {
        if (out_kernel_ns) *out_kernel_ns = pv9_now_ns() - t_start;
        return 0;
    }
    if (n_elig > PREDVQ_V9_MAX_UES) n_elig = PREDVQ_V9_MAX_UES;

    int32_t use_vq = (ctx->mode_code != 2) ? 1 : 0;
    double l_u0[PREDVQ_V9_MAX_UES], l_u1[PREDVQ_V9_MAX_UES], l_skip[PREDVQ_V9_MAX_UES];
    double rem_ms_arr[PREDVQ_V9_MAX_UES], pi_u0_arr[PREDVQ_V9_MAX_UES], pi_u1_arr[PREDVQ_V9_MAX_UES], pi_skip_arr[PREDVQ_V9_MAX_UES];
    int32_t n_u0_arr[PREDVQ_V9_MAX_UES], n_u1_arr[PREDVQ_V9_MAX_UES];
    uint8_t used[PREDVQ_V9_MAX_UES];

    double g_batch = (double)(ctx->max_grants_batch > 1 ? ctx->max_grants_batch : 1);
    double cong_feat = 0.5 * pv9_min(2.0, (double)n_elig / (2.0 * g_batch)) + 0.5 * pv9_min(2.0, (double)next_tscai / g_batch);
    double ref_hor_ms = pv9_max(5.0, 4.0 * ctx->period_ms);
    const double ln5 = log(5.0);

    for (int32_t idx = 0; idx < n_elig; ++idx) {
        used[idx] = 0;
        const PredVqV9UeIn *e = &elig[idx];
        double rem_ms = (double)e->rem_ns / 1000000.0;
        rem_ms_arr[idx] = rem_ms;
        int32_t m_now = (e->m_now < 0) ? 0 : ((e->m_now > 20) ? 20 : e->m_now);
        int32_t m_bar = (e->m_bar < 0) ? 0 : ((e->m_bar > 20) ? 20 : e->m_bar);
        int32_t cap_full = width_table[m_now][ctx->prbs_per_slot];
        int32_t cap_bar = width_table[m_bar][ctx->prbs_per_slot];
        int32_t is_retx = (e->retry_debt_bytes > 0) ? 1 : 0;

        int32_t n_u0 = 0, n_u1 = 0;
        double pi_u0 = 1.0, pi_u1 = 1.0;
        pv9_slot_attempts_and_miss(ctx, e->est_b, rem_ms, cap_full, cap_full, cap_bar, is_retx, b_hat, 0, &n_u0, &pi_u0);
        pv9_slot_attempts_and_miss(ctx, e->est_b, rem_ms, cap_full, cap_full, cap_bar, is_retx, b_hat, 1, &n_u1, &pi_u1);
        double pi_skip = pv9_skip_miss(ctx, e->est_b, rem_ms, cap_full, cap_bar, is_retx, b_hat);

        n_u0_arr[idx] = n_u0;
        n_u1_arr[idx] = n_u1;
        pi_u0_arr[idx] = pi_u0;
        pi_u1_arr[idx] = pi_u1;
        pi_skip_arr[idx] = pi_skip;

        double is_prot = (e->is_per && e->is_prot) ? 1.0 : 0.0;
        double is_asy = e->is_per ? 0.0 : 1.0;
        double f0, f1;
        if (ctx->mask_class_identity) {
            f0 = is_prot;
            double eps_c = (is_prot > 0.5) ? pv9_max(0.004, 1.0 - e->sla_target) : 1.0;
            if (ctx->use_log_f1) {
                f1 = (is_prot > 0.5) ? pv9_max(0.0, pv9_min(2.0, log(0.10 / eps_c) / ln5)) : 0.0;
            } else {
                f1 = (is_prot > 0.5) ? pv9_min(1.5, 0.02 / eps_c) : 0.0;
            }
        } else {
            f0 = (e->cls_code == 0) ? 1.0 : 0.0;
            f1 = (e->cls_code == 1) ? 1.0 : 0.0;
        }

        double comp_1s = (cap_full >= e->est_b) ? 1.0 : 0.0;
        double rel_fade = (double)(e->m_now - e->m_bar) / 5.0;
        double gate_u0_ms = ctx->deliv_u0_ms + 0.35;
        double uncomp = (e->is_per && rem_ms < gate_u0_ms) ? 1.0 : 0.0;
        double needs_u0 = (comp_1s > 0.5 && rem_ms >= gate_u0_ms && rem_ms < (ctx->period_ms + gate_u0_ms + 0.05)) ? 1.0 : 0.0;
        double sunk_trap = (e->is_per && comp_1s < 0.5 && rem_ms < (ctx->period_ms + gate_u0_ms)) ? 1.0 : 0.0;
        double mtb_lo = ctx->period_ms + gate_u0_ms;
        double mtb_hi = 2.0 * ctx->period_ms + gate_u0_ms + 0.55;
        double retry_cliff = (comp_1s < 0.5 && rem_ms >= mtb_lo && rem_ms <= mtb_hi) ? 1.0 : 0.0;
        double eps_u = (is_prot > 0.5) ? pv9_max(0.005, 1.0 - e->sla_target) : 0.20;
        double om_q = (is_prot > 0.5) ? pv9_backlog_weight(ctx, e->sla_target) : 1.0;
        double q_in = use_vq ? e->q_rc : 0.0;
        double save_sk = pv9_max(0.0, pi_skip - pi_u0);
        double slot_ex = (use_vq && is_prot > 0.5) ? pv9_min(1.0, pv9_max(0.0, pi_u1 - pi_u0) / pv9_max(0.05, 5.0 * eps_u)) : 0.0;
        double skip_urg = (use_vq && is_prot > 0.5) ? pv9_min(1.0, save_sk) : 0.0;
        double vq_lvl = use_vq ? pv9_min(2.5, q_in * om_q) : 0.0;
        double vq_fair = (!use_vq || e->is_per) ? 0.0 : (tanh(pv9_max(0.0, e->vq_starvation) / 2.0) / (1.0 + 3.0 * pv9_max(0.0, max_prot_debt)));
        double comp_ratio = pv9_min(0.99, (double)e->acked_since_empty / (double)(e->nom_ip_b > 1 ? e->nom_ip_b : 1));
        double f20_risk = (ctx->use_risk_input_feat && use_vq) ? pv9_max(0.0, pv9_min(1.0, e->risk_s / 1.50)) : 0.0;

        double feat[PREDVQ_V9_INPUT_DIM];
        feat[0] = f0;
        feat[1] = f1;
        feat[2] = is_asy;
        feat[3] = pv9_min(1.5, (double)e->est_b / 1000.0);
        feat[4] = pv9_max(-0.5, pv9_min(1.5, rem_ms / ref_hor_ms));
        feat[5] = (double)(e->m_now - 5) / 11.0;
        feat[6] = rel_fade;
        feat[7] = comp_1s;
        feat[8] = pv9_min(1.5, (double)cap_full / (double)(e->est_b > 1 ? e->est_b : 1));
        feat[9] = comp_ratio;
        feat[10] = is_retx ? 1.0 : 0.0;
        feat[11] = uncomp;
        feat[12] = needs_u0;
        feat[13] = sunk_trap;
        feat[14] = retry_cliff;
        feat[15] = vq_lvl;
        feat[16] = vq_fair;
        feat[17] = cong_feat;
        feat[18] = slot_ex;
        feat[19] = skip_urg;
        feat[20] = f20_risk;

        double hid[PREDVQ_V9_HIDDEN_DIM];
        for (int32_t h = 0; h < PREDVQ_V9_HIDDEN_DIM; ++h) {
            double s = ctx->b1[h];
            for (int32_t i = 0; i < PREDVQ_V9_INPUT_DIM; ++i) s += ctx->w1[h][i] * feat[i];
            hid[h] = tanh(s);
        }
        double out[PREDVQ_V9_OUTPUT_DIM];
        for (int32_t o = 0; o < PREDVQ_V9_OUTPUT_DIM; ++o) {
            double s2 = ctx->b2[o];
            for (int32_t h = 0; h < PREDVQ_V9_HIDDEN_DIM; ++h) s2 += ctx->w2[o][h] * hid[h];
            out[o] = s2;
        }
        l_u0[idx] = out[0];
        l_u1[idx] = out[1];
        l_skip[idx] = out[2];
    }

    int32_t free_prb[2] = {ctx->prbs_per_slot, ctx->prbs_per_slot};
    int32_t cnt[2] = {0, 0};
    int32_t slot_picks[2][PREDVQ_V9_MAX_GRANTS];
    int32_t slot_pick_cnt[2] = {0, 0};
    int32_t raw_ues[PREDVQ_V9_MAX_GRANTS], raw_pos[PREDVQ_V9_MAX_GRANTS], raw_caps[PREDVQ_V9_MAX_GRANTS];
    int32_t raw_n = 0;
    double inv_vt = 1.0 / v_t;
    double inv_prb = 1.0 / (double)ctx->prbs_per_slot;

    for (int32_t step = 0; step < ctx->max_grants_batch; ++step) {
        double best_sc = 0.0;
        int32_t best_idx = -1, best_pos = -1, best_w = 0;
        for (int32_t pos = 0; pos <= 1; ++pos) {
            if (cnt[pos] >= ctx->max_grants_slot || free_prb[pos] <= 0) continue;
            for (int32_t idx = 0; idx < n_elig; ++idx) {
                if (used[idx]) continue;
                const PredVqV9UeIn *e = &elig[idx];
                if (e->drift_act == 2 || (e->drift_act == 1 && pos == 0)) continue;
                int32_t n_u0 = n_u0_arr[idx], n_u1 = n_u1_arr[idx];

                int32_t m_now = (e->m_now < 0) ? 0 : ((e->m_now > 20) ? 20 : e->m_now);
                int32_t w = pv9_min_width(width_table[m_now], e->est_b, free_prb[pos]);
                int32_t cap_b = width_table[m_now][w];
                if (cap_b <= 0) continue;
                double frac = pv9_min(1.0, (double)cap_b / (double)(e->est_b > 1 ? e->est_b : 1));
                int32_t fin = (cap_b >= e->est_b) ? 1 : 0;
                int32_t is_prim = (pos == 0 || (e->drift_act == 1 && pos == 1)) ? 1 : 0;
                double dl_raw = (e->drift_act == 1 && pos == 1) ? pv9_max(l_u0[idx], l_u1[idx]) : ((pos == 0) ? l_u0[idx] : l_u1[idx]);
                double dl_u = dl_raw - l_skip[idx];
                double base_u = (e->is_prot && dl_u >= 0.0) ? (ctx->v_max * tanh(dl_u / ctx->v_max)) : (v_t * tanh(dl_u * inv_vt));

                double q_term = 0.0;
                if (use_vq && e->is_per && e->is_prot && n_u0 > 0) {
                    if (ctx->mode_code == 0) {
                        int32_t cap_full = width_table[m_now][ctx->prbs_per_slot];
                        int32_t n_p = is_prim ? n_u0 : n_u1;
                        double pi_p = is_prim ? pi_u0_arr[idx] : pi_u1_arr[idx];
                        if (cap_b < e->est_b && cap_full >= e->est_b) {
                            int32_t m_bar_p = (e->m_bar < 0) ? 0 : ((e->m_bar > 20) ? 20 : e->m_bar);
                            int32_t cap_bar_p = width_table[m_bar_p][ctx->prbs_per_slot];
                            pv9_slot_attempts_and_miss(
                                ctx, e->est_b, rem_ms_arr[idx], cap_b, cap_full, cap_bar_p,
                                (e->retry_debt_bytes > 0) ? 1 : 0, b_hat, is_prim ? 0 : 1, &n_p, &pi_p
                            );
                        }
                        double q0_eff = 0.0, q1_eff = 0.0;
                        pv9_predvq_terms(
                            ctx, 1, e->sla_target, e->q_rc,
                            is_prim ? n_p : n_u0,
                            is_prim ? pi_p : pi_u0_arr[idx],
                            is_prim ? n_u1 : n_p,
                            is_prim ? pi_u1_arr[idx] : pi_p,
                            pi_skip_arr[idx],
                            is_prim ? fin : ((cap_full >= e->est_b) ? 1 : 0),
                            fin,
                            e->risk_s, &q0_eff, &q1_eff
                        );
                        q_term = ctx->vq_drift_weight * (is_prim ? q0_eff : q1_eff);
                    } else {
                        int32_t needs_u0 = (n_u0 >= 1 && n_u1 <= 0) ? 1 : 0;
                        double g_pos = fin ? (is_prim ? 1.0 : (needs_u0 ? 0.0 : ctx->u1_drift_discount)) : ((pos == 1) ? 1.0 : 0.85);
                        q_term = ctx->vq_drift_weight * e->q_rc * g_pos;
                    }
                }
                double sc = base_u * (0.35 + 0.65 * frac) - ctx->prb_weight * ((double)w * inv_prb) + q_term;
                if (sc > best_sc) {
                    best_sc = sc;
                    best_idx = idx;
                    best_pos = pos;
                    best_w = w;
                }
            }
        }
        if (best_idx < 0) break;
        int32_t m_best = (elig[best_idx].m_now < 0) ? 0 : ((elig[best_idx].m_now > 20) ? 20 : elig[best_idx].m_now);
        int32_t best_cap = width_table[m_best][best_w];
        used[best_idx] = 1;
        cnt[best_pos] += 1;
        free_prb[best_pos] -= best_w;
        raw_ues[raw_n] = elig[best_idx].ue_id;
        raw_pos[raw_n] = best_pos;
        raw_caps[raw_n] = best_cap;
        ++raw_n;
        slot_picks[best_pos][slot_pick_cnt[best_pos]++] = best_idx;
    }

    int32_t out_n = 0;
    for (int32_t p = 0; p <= 1; ++p) {
        int32_t sp_n = slot_pick_cnt[p];
        if (sp_n == 2) {
            const PredVqV9UeIn *e0 = &elig[slot_picks[p][0]];
            const PredVqV9UeIn *e1 = &elig[slot_picks[p][1]];
            int32_t m0 = (e0->m_now < 0) ? 0 : ((e0->m_now > 20) ? 20 : e0->m_now);
            int32_t m1 = (e1->m_now < 0) ? 0 : ((e1->m_now > 20) ? 20 : e1->m_now);
            int32_t w0 = pv9_min_width(width_table[m0], e0->est_b, ctx->prbs_per_slot);
            int32_t w1 = pv9_min_width(width_table[m1], e1->est_b, ctx->prbs_per_slot);
            if (w0 + w1 > ctx->prbs_per_slot && w1 <= 22 && w0 > 35) {
                int32_t tmp = slot_picks[p][0];
                slot_picks[p][0] = slot_picks[p][1];
                slot_picks[p][1] = tmp;
            }
        } else if (sp_n > 2) {
            int32_t ws[PREDVQ_V9_MAX_GRANTS], orig_ord[PREDVQ_V9_MAX_GRANTS];
            int32_t w_sum = 0;
            for (int32_t i = 0; i < sp_n; ++i) {
                const PredVqV9UeIn *ei = &elig[slot_picks[p][i]];
                int32_t mi = (ei->m_now < 0) ? 0 : ((ei->m_now > 20) ? 20 : ei->m_now);
                ws[i] = pv9_min_width(width_table[mi], ei->est_b, ctx->prbs_per_slot);
                orig_ord[i] = i;
                w_sum += ws[i];
            }
            if (w_sum > ctx->prbs_per_slot) {
                for (int32_t i = 1; i < sp_n; ++i) {
                    int32_t pk_i = slot_picks[p][i], w_i = ws[i], o_i = orig_ord[i];
                    int32_t c_i = (w_i <= 22) ? 0 : 1;
                    int32_t j = i - 1;
                    while (j >= 0) {
                        int32_t c_j = (ws[j] <= 22) ? 0 : 1;
                        int32_t sw = (c_i < c_j) || (c_i == c_j && (w_i < ws[j] || (w_i == ws[j] && o_i < orig_ord[j])));
                        if (!sw) break;
                        slot_picks[p][j + 1] = slot_picks[p][j];
                        ws[j + 1] = ws[j];
                        orig_ord[j + 1] = orig_ord[j];
                        --j;
                    }
                    slot_picks[p][j + 1] = pk_i;
                    ws[j + 1] = w_i;
                    orig_ord[j + 1] = o_i;
                }
            }
        }
        for (int32_t i = 0; i < sp_n; ++i) {
            out_grants[out_n].ordered_ue_id = elig[slot_picks[p][i]].ue_id;
            out_grants[out_n].ordered_slot_pos = p;
            out_grants[out_n].raw_ue_id = raw_ues[out_n];
            out_grants[out_n].raw_slot_pos = raw_pos[out_n];
            out_grants[out_n].raw_cap_bytes = raw_caps[out_n];
            ++out_n;
        }
    }
    if (out_kernel_ns) *out_kernel_ns = pv9_now_ns() - t_start;
    return out_n;
}
