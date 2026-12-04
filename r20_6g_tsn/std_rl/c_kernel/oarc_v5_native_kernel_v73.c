/*
 * Portable ISO C99 gNB Inference Kernel (`v7.3`) for BOTH `225p OARC-v5` and `909p DeepMLP`.
 * Zero dynamic heap allocations; 100.000% IEEE-754 `decision_trace_sha256` bit-identity with Python.
 */
#ifndef _WIN32
#define _POSIX_C_SOURCE 200809L
#endif
#include "oarc_v5_native_kernel_v73.h"
#include <math.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static uint64_t oarc_v73_qpc_freq = 0;
static inline uint64_t oarc_v73_now_ns(void) {
    LARGE_INTEGER c;
    if (oarc_v73_qpc_freq == 0) {
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        oarc_v73_qpc_freq = (uint64_t)f.QuadPart;
    }
    QueryPerformanceCounter(&c);
    uint64_t ticks = (uint64_t)c.QuadPart;
    uint64_t sec = ticks / oarc_v73_qpc_freq;
    uint64_t rem = ticks % oarc_v73_qpc_freq;
    return sec * 1000000000ULL + (rem * 1000000000ULL) / oarc_v73_qpc_freq;
}
#else
#include <time.h>
static inline uint64_t oarc_v73_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}
#endif

static double oarc_v73_softplus_225(double x) {
    if (x < -10.0) x = -10.0;
    if (x > 10.0) x = 10.0;
    return log1p(exp(x));
}

static double oarc_v73_softplus_909(double x) {
    /* Exact match to `ExternalDeepMLPLagPPOPolicy.__init__` (`v7_oarc_v5_core.py:991-992`) */
    if (x < 20.0) {
        return log1p(exp(x));
    }
    return x;
}

OARC_V73_API int32_t oarc_v73_sizeof_ctx225(void) {
    return (int32_t)sizeof(OarcV73Ctx225);
}

OARC_V73_API int32_t oarc_v73_sizeof_ctx909(void) {
    return (int32_t)sizeof(OarcV73Ctx909);
}

OARC_V73_API int32_t oarc_v73_sizeof_ue_in(void) {
    return (int32_t)sizeof(OarcV73EligUeIn);
}

OARC_V73_API int32_t oarc_v73_analytical_wcop_225(int32_t n_ues, int32_t max_grants_batch) {
    if (n_ues < 0) n_ues = 0;
    if (n_ues > OARC_V73_MAX_UES) n_ues = OARC_V73_MAX_UES;
    if (max_grants_batch < 0) max_grants_batch = 0;
    if (max_grants_batch > OARC_V73_MAX_GRANTS) max_grants_batch = OARC_V73_MAX_GRANTS;
    return n_ues * 485 + max_grants_batch * 2 * n_ues * 32 + 24;
}

OARC_V73_API int32_t oarc_v73_analytical_wcop_909(int32_t n_ues, int32_t max_grants_batch) {
    if (n_ues < 0) n_ues = 0;
    if (n_ues > OARC_V73_MAX_UES) n_ues = OARC_V73_MAX_UES;
    if (max_grants_batch < 0) max_grants_batch = 0;
    if (max_grants_batch > OARC_V73_MAX_GRANTS) max_grants_batch = OARC_V73_MAX_GRANTS;
    /* `18->24->16->3` MLP: 24*(36+1) + 16*(48+1) + 3*(32) = 1768 ops + 55 feat/feas = 1823 ops/UE */
    return n_ues * 1823 + max_grants_batch * 2 * n_ues * 32 + 24;
}

OARC_V73_API void oarc_v73_init_ctx225(
    const double theta[OARC_V73_PARAMS_225],
    int32_t use_vq,
    int32_t enable_deploy_score_vq,
    double v_max,
    double u1_drift_discount,
    double starv_scale,
    double prot_gate_k,
    double temporal_rho,
    int32_t min_mcs,
    int32_t max_mcs,
    int32_t prbs_per_slot,
    int32_t max_grants_slot,
    int32_t max_grants_batch,
    int32_t no_vq_mode,
    int32_t no_starv_eff,
    int32_t no_fade,
    int32_t no_tsn,
    int32_t en_cliff,
    int32_t en_harq_u0,
    int32_t min_ovr_mode,
    OarcV73Ctx225 *out_ctx
) {
    int32_t idx = 0;
    for (int32_t h = 0; h < OARC_V73_H_COMPACT; ++h) {
        for (int32_t i = 0; i < OARC_V73_INPUT_DIM; ++i) {
            out_ctx->w1[h][i] = theta[idx++];
        }
    }
    for (int32_t h = 0; h < OARC_V73_H_COMPACT; ++h) {
        out_ctx->b1[h] = theta[idx++];
    }
    for (int32_t o = 0; o < OARC_V73_OUTPUT_DIM; ++o) {
        for (int32_t h = 0; h < OARC_V73_H_COMPACT; ++h) {
            out_ctx->w2[o][h] = theta[idx++];
        }
    }
    for (int32_t o = 0; o < OARC_V73_OUTPUT_DIM; ++o) {
        out_ctx->b2[o] = theta[idx++];
    }
    out_ctx->prb_weight = 0.08 * oarc_v73_softplus_225(theta[idx++]);
    double raw_vq_w = (use_vq && !no_vq_mode) ? oarc_v73_softplus_225(theta[idx]) : 0.0;
    out_ctx->vq_drift_weight = enable_deploy_score_vq ? raw_vq_w : 0.0;
    out_ctx->v_max = v_max;
    out_ctx->u1_drift_discount = u1_drift_discount;
    out_ctx->starv_scale = starv_scale;
    out_ctx->prot_gate_k = prot_gate_k;
    out_ctx->temporal_rho = temporal_rho;
    out_ctx->min_mcs = min_mcs;
    out_ctx->max_mcs = max_mcs;
    out_ctx->prbs_per_slot = prbs_per_slot;
    out_ctx->max_grants_slot = max_grants_slot;
    out_ctx->max_grants_batch = max_grants_batch;
    out_ctx->no_vq_mode = no_vq_mode;
    out_ctx->no_starv_eff = no_starv_eff;
    out_ctx->no_fade = no_fade;
    out_ctx->no_tsn = no_tsn;
    out_ctx->en_cliff = en_cliff;
    out_ctx->en_harq_u0 = en_harq_u0;
    out_ctx->min_ovr_mode = min_ovr_mode;
}

OARC_V73_API void oarc_v73_init_ctx909(
    const double theta[OARC_V73_PARAMS_909],
    int32_t use_vq,
    int32_t enable_deploy_score_vq,
    double v_max,
    double u1_drift_discount,
    double starv_scale,
    double prot_gate_k,
    double temporal_rho,
    int32_t min_mcs,
    int32_t max_mcs,
    int32_t prbs_per_slot,
    int32_t max_grants_slot,
    int32_t max_grants_batch,
    int32_t no_vq_mode,
    int32_t no_starv_eff,
    int32_t no_fade,
    int32_t no_tsn,
    int32_t en_cliff,
    int32_t en_harq_u0,
    int32_t min_ovr_mode,
    OarcV73Ctx909 *out_ctx
) {
    for (int32_t i = 0; i < OARC_V73_PARAMS_909; ++i) {
        out_ctx->deep_theta[i] = theta[i];
    }
    out_ctx->prb_weight = 0.08 * oarc_v73_softplus_909(theta[OARC_V73_PARAMS_909 - 2]);
    double raw_vq_w = (use_vq && !no_vq_mode) ? oarc_v73_softplus_909(theta[OARC_V73_PARAMS_909 - 1]) : 0.0;
    out_ctx->vq_drift_weight = enable_deploy_score_vq ? raw_vq_w : 0.0;
    out_ctx->v_max = v_max;
    out_ctx->u1_drift_discount = u1_drift_discount;
    out_ctx->starv_scale = starv_scale;
    out_ctx->prot_gate_k = prot_gate_k;
    out_ctx->temporal_rho = temporal_rho;
    out_ctx->min_mcs = min_mcs;
    out_ctx->max_mcs = max_mcs;
    out_ctx->prbs_per_slot = prbs_per_slot;
    out_ctx->max_grants_slot = max_grants_slot;
    out_ctx->max_grants_batch = max_grants_batch;
    out_ctx->no_vq_mode = no_vq_mode;
    out_ctx->no_starv_eff = no_starv_eff;
    out_ctx->no_fade = no_fade;
    out_ctx->no_tsn = no_tsn;
    out_ctx->en_cliff = en_cliff;
    out_ctx->en_harq_u0 = en_harq_u0;
    out_ctx->min_ovr_mode = min_ovr_mode;
}

static inline int32_t oarc_v73_lex_tier(int32_t allowed_bud, int32_t public_missed, int32_t r_hard) {
    if (r_hard < 0) return 0;
    int32_t rem_b = allowed_bud - public_missed;
    if (rem_b > r_hard) return 0;
    if (rem_b == 0) return 3;
    if (rem_b == 1) return 2;
    return 1;
}

static inline int32_t oarc_v73_min_width(const int32_t *wtab, int32_t target_bytes, int32_t max_w) {
    if (max_w <= 0) return 0;
    if (target_bytes <= 0) return 1;
    int32_t lo = 1;
    int32_t hi = max_w;
    while (lo < hi) {
        int32_t mid = (lo + hi) >> 1;
        if (wtab[mid] >= target_bytes) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    int32_t cap = wtab[lo];
    while (lo > 1 && wtab[lo - 1] == cap) {
        --lo;
    }
    return lo;
}

static inline double oarc_v73_py_round2_from_ns(int64_t rem_ns) {
    int64_t q = rem_ns / 10000LL;
    int64_t r = rem_ns % 10000LL;
    if (r > 5000LL || (r == 5000LL && (q & 1LL) != 0LL)) {
        q += 1LL;
    } else if (r < -5000LL || (r == -5000LL && (q & 1LL) != 0LL)) {
        q -= 1LL;
    }
    return (double)q / 100.0;
}

typedef struct {
    int32_t valid;
    int32_t k0_crit;
    int32_t k1_u0_em;
    int32_t k2_cliff;
    int32_t k3_harq;
    double  k4_edf;
    int32_t k5_sp;
    double  k6_sc;
} OarcV73Key7;

static inline int32_t oarc_v73_key7_gt(const OarcV73Key7 *a, const OarcV73Key7 *b) {
    if (a->k0_crit != b->k0_crit) return a->k0_crit > b->k0_crit;
    if (a->k1_u0_em != b->k1_u0_em) return a->k1_u0_em > b->k1_u0_em;
    if (a->k2_cliff != b->k2_cliff) return a->k2_cliff > b->k2_cliff;
    if (a->k3_harq != b->k3_harq) return a->k3_harq > b->k3_harq;
    if (a->k4_edf != b->k4_edf) return a->k4_edf > b->k4_edf;
    if (a->k5_sp != b->k5_sp) return a->k5_sp > b->k5_sp;
    return a->k6_sc > b->k6_sc;
}

static inline void oarc_v73_forward_225(
    const OarcV73Ctx225 *ctx,
    const double f[OARC_V73_INPUT_DIM],
    double *o0,
    double *o1,
    double *o2
) {
    double h[OARC_V73_H_COMPACT];
    for (int32_t r = 0; r < OARC_V73_H_COMPACT; ++r) {
        const double *w = ctx->w1[r];
        double s = ctx->b1[r];
        for (int32_t i = 0; i < OARC_V73_INPUT_DIM; ++i) {
            s = s + w[i] * f[i];
        }
        h[r] = tanh(s);
    }
    const double *w20 = ctx->w2[0];
    const double *w21 = ctx->w2[1];
    const double *w22 = ctx->w2[2];
    double s0 = ctx->b2[0];
    double s1 = ctx->b2[1];
    double s2 = ctx->b2[2];
    for (int32_t r = 0; r < OARC_V73_H_COMPACT; ++r) {
        s0 = s0 + w20[r] * h[r];
        s1 = s1 + w21[r] * h[r];
        s2 = s2 + w22[r] * h[r];
    }
    *o0 = s0;
    *o1 = s1;
    *o2 = s2;
}

/* Exact interleaved stride `(18+1=19, 24+1=25, 16+1=17)` matching `deep_mlp_forward` (`v7_oarc_v5_core.py:876`) */
static inline void oarc_v73_forward_909(
    const OarcV73Ctx909 *ctx,
    const double f[OARC_V73_INPUT_DIM],
    double *o0,
    double *o1,
    double *o2
) {
    const double *th = ctx->deep_theta;
    int32_t idx = 0;
    double h1[OARC_V73_DMLP_H1];
    for (int32_t j = 0; j < OARC_V73_DMLP_H1; ++j) {
        double s = th[idx + OARC_V73_INPUT_DIM];
        for (int32_t i = 0; i < OARC_V73_INPUT_DIM; ++i) {
            s = s + th[idx + i] * f[i];
        }
        idx += OARC_V73_INPUT_DIM + 1;
        h1[j] = tanh(s);
    }
    double h2[OARC_V73_DMLP_H2];
    for (int32_t k = 0; k < OARC_V73_DMLP_H2; ++k) {
        double s = th[idx + OARC_V73_DMLP_H1];
        for (int32_t j = 0; j < OARC_V73_DMLP_H1; ++j) {
            s = s + th[idx + j] * h1[j];
        }
        idx += OARC_V73_DMLP_H1 + 1;
        h2[k] = tanh(s);
    }
    double out[OARC_V73_OUTPUT_DIM];
    for (int32_t m = 0; m < OARC_V73_OUTPUT_DIM; ++m) {
        double s = th[idx + OARC_V73_DMLP_H2];
        for (int32_t k = 0; k < OARC_V73_DMLP_H2; ++k) {
            s = s + th[idx + k] * h2[k];
        }
        idx += OARC_V73_DMLP_H2 + 1;
        out[m] = s;
    }
    *o0 = out[0];
    *o1 = out[1];
    *o2 = out[2];
}

typedef struct {
    int32_t ue_id;
    int32_t est_b;
    int32_t m_now;
    int32_t w_full;
    int32_t cap_wfull;
    double base_u0;
    double base_u1;
    double lyap_u0;
    int32_t needs_u0;
    int32_t ct;
    int32_t drift_act;
    double edf_urg;
    int32_t cliff_em;
    double ct_bonus;
    int32_t tight_harq_ok;
    int32_t force_slot_sr;
    OarcV73Key7 key0_f;
    OarcV73Key7 key1_f;
} OarcV73Item;

static void oarc_v73_order_slot(
    const int32_t *ues,
    const int32_t *widths,
    int32_t n,
    int32_t pos,
    int32_t prbs_per_slot,
    OarcV73ChosenOut *out_arr,
    int32_t *out_cursor
) {
    if (n <= 0) return;
    if (n == 1) {
        out_arr[*out_cursor].ordered_ue_id = ues[0];
        out_arr[*out_cursor].ordered_slot_pos = pos;
        *out_cursor += 1;
        return;
    }
    if (n == 2) {
        int32_t u0 = ues[0], u1 = ues[1];
        int32_t w0 = widths[0], w1 = widths[1];
        if (w0 + w1 > prbs_per_slot && w1 <= 22 && w0 > 35) {
            out_arr[*out_cursor].ordered_ue_id = u1;
            out_arr[*out_cursor].ordered_slot_pos = pos;
            *out_cursor += 1;
            out_arr[*out_cursor].ordered_ue_id = u0;
            out_arr[*out_cursor].ordered_slot_pos = pos;
            *out_cursor += 1;
        } else {
            out_arr[*out_cursor].ordered_ue_id = u0;
            out_arr[*out_cursor].ordered_slot_pos = pos;
            *out_cursor += 1;
            out_arr[*out_cursor].ordered_ue_id = u1;
            out_arr[*out_cursor].ordered_slot_pos = pos;
            *out_cursor += 1;
        }
        return;
    }
    int32_t sum_w = 0;
    for (int32_t i = 0; i < n; ++i) sum_w += widths[i];
    if (sum_w <= prbs_per_slot) {
        for (int32_t i = 0; i < n; ++i) {
            out_arr[*out_cursor].ordered_ue_id = ues[i];
            out_arr[*out_cursor].ordered_slot_pos = pos;
            *out_cursor += 1;
        }
        return;
    }
    int32_t order[OARC_V73_MAX_GRANTS];
    for (int32_t i = 0; i < n; ++i) order[i] = i;
    for (int32_t i = 1; i < n; ++i) {
        int32_t cur = order[i];
        int32_t cw = widths[cur];
        int32_t cg = (cw <= 22) ? 0 : 1;
        int32_t j = i - 1;
        while (j >= 0) {
            int32_t pj = order[j];
            int32_t pw = widths[pj];
            int32_t pg = (pw <= 22) ? 0 : 1;
            int32_t gt = (pg > cg) || (pg == cg && pw > cw) || (pg == cg && pw == cw && pj > cur);
            if (!gt) break;
            order[j + 1] = pj;
            --j;
        }
        order[j + 1] = cur;
    }
    for (int32_t i = 0; i < n; ++i) {
        out_arr[*out_cursor].ordered_ue_id = ues[order[i]];
        out_arr[*out_cursor].ordered_slot_pos = pos;
        *out_cursor += 1;
    }
}

static int32_t oarc_v73_select_core(
    const OarcV73Ctx225 *ctx225,
    const OarcV73Ctx909 *ctx909,
    const int32_t width_tables[OARC_V73_MAX_MCS][OARC_V73_MAX_PRBS + 1],
    const OarcV73EligUeIn *elig,
    int32_t n_elig,
    int32_t next_tscai,
    double v_t,
    double max_prot_debt,
    int32_t link_stress,
    OarcV73ChosenOut *out_chosen,
    uint64_t *out_kernel_ns
) {
    uint64_t t_start = oarc_v73_now_ns();
    if (n_elig <= 0) {
        if (out_kernel_ns) *out_kernel_ns = oarc_v73_now_ns() - t_start;
        return 0;
    }
    if (n_elig > OARC_V73_MAX_UES) n_elig = OARC_V73_MAX_UES;

    const int32_t is_909 = (ctx909 != 0) ? 1 : 0;
    const int32_t prbs_per_slot = is_909 ? ctx909->prbs_per_slot : ctx225->prbs_per_slot;
    const int32_t raw_mgb = is_909 ? ctx909->max_grants_batch : ctx225->max_grants_batch;
    const int32_t max_grants_batch = (raw_mgb <= OARC_V73_MAX_GRANTS) ? raw_mgb : OARC_V73_MAX_GRANTS;
    const int32_t max_grants_slot = is_909 ? ctx909->max_grants_slot : ctx225->max_grants_slot;
    const double inv_prb = 1.0 / (double)prbs_per_slot;
    const double inv_vt = 1.0 / v_t;
    const double v_max = is_909 ? ctx909->v_max : ctx225->v_max;
    const double prb_w = is_909 ? ctx909->prb_weight : ctx225->prb_weight;
    const double u1_disc = is_909 ? ctx909->u1_drift_discount : ctx225->u1_drift_discount;
    const double vq_w = is_909 ? ctx909->vq_drift_weight : ctx225->vq_drift_weight;
    const double starv_scale = is_909 ? ctx909->starv_scale : ctx225->starv_scale;
    const double prot_gate_k = is_909 ? ctx909->prot_gate_k : ctx225->prot_gate_k;
    const double temporal_rho = is_909 ? ctx909->temporal_rho : ctx225->temporal_rho;
    const int32_t min_mcs = is_909 ? ctx909->min_mcs : ctx225->min_mcs;
    const int32_t max_mcs = is_909 ? ctx909->max_mcs : ctx225->max_mcs;
    const int32_t no_vq_mode = is_909 ? ctx909->no_vq_mode : ctx225->no_vq_mode;
    const int32_t no_starv_eff = is_909 ? ctx909->no_starv_eff : ctx225->no_starv_eff;
    const int32_t no_fade = is_909 ? ctx909->no_fade : ctx225->no_fade;
    const int32_t no_tsn = is_909 ? ctx909->no_tsn : ctx225->no_tsn;
    const int32_t en_cliff = is_909 ? ctx909->en_cliff : ctx225->en_cliff;
    const int32_t en_harq_u0 = is_909 ? ctx909->en_harq_u0 : ctx225->en_harq_u0;
    const int32_t min_ovr_mode = is_909 ? ctx909->min_ovr_mode : ctx225->min_ovr_mode;

    const double g_scale = 4.0 / (double)(max_grants_batch > 0 ? max_grants_batch : 1);
    int32_t n_elig_eff = (int32_t)llrint((double)n_elig * g_scale);
    if (n_elig_eff < 1) n_elig_eff = 1;
    int32_t next_tscai_eff = (int32_t)llrint((double)next_tscai * g_scale);
    const double f17 = 0.5 * ((n_elig_eff > 16) ? 2.0 : ((double)n_elig_eff / 8.0)) + 0.5 * ((double)next_tscai_eff / 4.0);

    const double pos_debt = (max_prot_debt > 0.0) ? max_prot_debt : 0.0;
    const double starv_gate = 1.0 / (1.0 + prot_gate_k * pos_debt);

    OarcV73Item items[OARC_V73_MAX_UES];

    for (int32_t idx = 0; idx < n_elig; ++idx) {
        const OarcV73EligUeIn *e = &elig[idx];
        const int32_t est_b = e->est_b;
        const int32_t is_per = e->is_per;
        const int32_t is_prot = e->is_prot;
        const int32_t m_now = e->m_now;
        const int32_t m_bar = e->m_bar;
        const int32_t *wtab = width_tables[m_now];
        const int32_t cap_full = wtab[prbs_per_slot];
        const double rem_ms = (double)e->rem_ns / 1000000.0;

        const double completable_1slot = (cap_full >= est_b) ? 1.0 : 0.0;
        const double rel_fade = no_fade ? 0.0 : ((double)(m_now - m_bar) / 5.0);

        double f11 = 0.0, f12 = 0.0, f13 = 0.0, f14 = 0.0;
        if (!no_tsn) {
            f11 = (is_per && rem_ms < 4.65) ? 1.0 : 0.0;
            f12 = (completable_1slot > 0.5 && rem_ms >= 4.65 && rem_ms < 9.70) ? 1.0 : 0.0;
            f13 = (is_per && completable_1slot < 0.5 && rem_ms < 9.65) ? 1.0 : 0.0;
            f14 = (completable_1slot < 0.5 && rem_ms >= 9.65 && rem_ms <= 15.2) ? 1.0 : 0.0;
        }
        const double f15 = no_vq_mode ? 0.0 : ((e->q_rc > 2.5) ? 2.5 : e->q_rc);
        double f16 = 0.0;
        if (!no_starv_eff && !is_per) {
            const double sv = (e->vq_starvation > 0.0) ? e->vq_starvation : 0.0;
            f16 = tanh(sv / starv_scale) * starv_gate;
        }

        double f3 = (double)est_b / 1000.0;
        if (f3 > 1.5) f3 = 1.5;
        double f4 = rem_ms / 20.0;
        if (f4 < -0.5) f4 = -0.5;
        else if (f4 > 1.5) f4 = 1.5;
        const double f5 = ((double)m_now - 5.0) / 11.0;
        double f8 = (double)cap_full / (double)est_b;
        if (f8 > 1.5) f8 = 1.5;
        double f9 = (double)e->acked_since_empty / (double)e->nom_ip_b;
        if (f9 > 0.99) f9 = 0.99;
        const double f10 = (e->retry_debt_bytes > 0) ? 1.0 : 0.0;

        double feat[OARC_V73_INPUT_DIM];
        feat[0] = (e->cls_code == 0) ? 1.0 : 0.0;
        feat[1] = (e->cls_code == 1) ? 1.0 : 0.0;
        feat[2] = (e->cls_code == 2) ? 1.0 : 0.0;
        feat[3] = f3;
        feat[4] = f4;
        feat[5] = f5;
        feat[6] = rel_fade;
        feat[7] = completable_1slot;
        feat[8] = f8;
        feat[9] = f9;
        feat[10] = f10;
        feat[11] = f11;
        feat[12] = f12;
        feat[13] = f13;
        feat[14] = f14;
        feat[15] = f15;
        feat[16] = f16;
        feat[17] = f17;

        double l_u0 = 0.0, l_u1 = 0.0, l_skip = 0.0;
        if (is_909) {
            oarc_v73_forward_909(ctx909, feat, &l_u0, &l_u1, &l_skip);
        } else {
            oarc_v73_forward_225(ctx225, feat, &l_u0, &l_u1, &l_skip);
        }

        int32_t uncomp = 0;
        int32_t needs_u0 = 0;
        if (is_per) {
            if (cap_full <= 0) {
                uncomp = 1;
                needs_u0 = 0;
            } else if (cap_full >= est_b) {
                uncomp = (rem_ms < 4.30) ? 1 : 0;
                needs_u0 = (rem_ms >= 4.30 && rem_ms < 9.30) ? 1 : 0;
            } else {
                int32_t k_future = (int32_t)floor((rem_ms - 4.30) / 5.0);
                if (k_future <= 0) {
                    uncomp = 1;
                    needs_u0 = 0;
                } else {
                    int32_t rem_after = est_b - cap_full;
                    int32_t cap_f_sum = 0;
                    double rho_k = 1.0;
                    for (int32_t k = 0; k < k_future; ++k) {
                        rho_k = rho_k * temporal_rho;
                        int32_t mk = (int32_t)llrint(rho_k * (double)m_now + (1.0 - rho_k) * (double)m_bar);
                        if (mk < min_mcs) mk = min_mcs;
                        else if (mk > max_mcs) mk = max_mcs;
                        cap_f_sum += width_tables[mk][prbs_per_slot];
                    }
                    uncomp = (rem_after > cap_f_sum) ? 1 : 0;
                    needs_u0 = 0;
                }
            }
        } else {
            uncomp = (f11 > 0.5 || f13 > 0.5) ? 1 : 0;
            needs_u0 = (f12 > 0.5) ? 1 : 0;
        }

        const int32_t drift_act = e->drift_act;
        const int32_t raw_tier = (is_per && is_prot) ? oarc_v73_lex_tier(e->allowed_bud, e->public_missed, e->r_hard) : 0;
        const double lyap_u0 = (no_vq_mode || vq_w <= 0.0 || uncomp || !is_prot) ? 0.0 : (vq_w * e->q_rc);
        const int32_t ct = (uncomp || !is_prot) ? 0 : raw_tier;

        const double dl0 = l_u0 - l_skip;
        const double base_u0 = (is_prot && dl0 >= 0.0) ? (v_max * tanh(dl0 / v_max)) : (v_t * tanh(dl0 * inv_vt));
        const double dl1_eff = (drift_act == 1) ? (((l_u0 >= l_u1) ? l_u0 : l_u1) - l_skip) : (l_u1 - l_skip);
        const double base_u1 = (is_prot && dl1_eff >= 0.0) ? (v_max * tanh(dl1_eff / v_max)) : (v_t * tanh(dl1_eff * inv_vt));

        const int32_t w_full = oarc_v73_min_width(wtab, est_b, prbs_per_slot);
        const int32_t cap_wfull = wtab[w_full];

        const double edf_urg = (ct > 0) ? (-oarc_v73_py_round2_from_ns(e->rem_ns)) : 0.0;
        const int32_t cliff_em = (ct == 3) ? 1 : 0;
        const double ct_bonus = 0.1 * (double)ct;
        const int32_t harq_trig = (link_stress || (en_cliff && ct == 3)) ? 1 : 0;
        const int32_t tight_harq_ok = (ct > 0 && en_harq_u0 && harq_trig && e->nom_dl_ns <= 20000000) ? 1 : 0;
        int32_t force_slot_sr = 1;
        if (ct > 0 && min_ovr_mode == OARC_V73_MINOVR_SLACK_RETRY) {
            force_slot_sr = (link_stress || needs_u0 || (ct >= 2) || (e->retry_debt_bytes > 0) || (e->public_missed >= 1)) ? 1 : 0;
        }

        OarcV73Item *it = &items[idx];
        it->ue_id = e->ue_id;
        it->est_b = est_b;
        it->m_now = m_now;
        it->w_full = w_full;
        it->cap_wfull = cap_wfull;
        it->base_u0 = base_u0;
        it->base_u1 = base_u1;
        it->lyap_u0 = lyap_u0;
        it->needs_u0 = needs_u0;
        it->ct = ct;
        it->drift_act = drift_act;
        it->edf_urg = edf_urg;
        it->cliff_em = cliff_em;
        it->ct_bonus = ct_bonus;
        it->tight_harq_ok = tight_harq_ok;
        it->force_slot_sr = force_slot_sr;
        it->key0_f.valid = 0;
        it->key1_f.valid = 0;

        if (cap_wfull > 0 && drift_act != 2) {
            const int32_t fin_f = (cap_wfull >= est_b) ? 1 : 0;
            const double frac_f = fin_f ? 1.0 : ((double)cap_wfull / (double)est_b);
            const double scale_f = 0.35 + 0.65 * frac_f;
            const double prb_pen_f = prb_w * ((double)w_full * inv_prb);

            if (drift_act != 1) {
                const double g0_f = fin_f ? 1.0 : 0.85;
                const double sc0_f = base_u0 * scale_f - prb_pen_f + lyap_u0 * g0_f;
                it->key0_f.valid = 1;
                if (ct > 0) {
                    int32_t sp0 = 0;
                    if (min_ovr_mode == OARC_V73_MINOVR_SLACK_RETRY) sp0 = force_slot_sr ? (fin_f ? 1 : 0) : 0;
                    else if (min_ovr_mode == OARC_V73_MINOVR_NO_SLOT_LOCK) sp0 = 0;
                    else sp0 = fin_f ? 1 : 0;
                    it->key0_f.k0_crit = 1;
                    it->key0_f.k1_u0_em = needs_u0 ? 1 : 0;
                    it->key0_f.k2_cliff = cliff_em;
                    it->key0_f.k3_harq = (tight_harq_ok && fin_f) ? 1 : 0;
                    it->key0_f.k4_edf = edf_urg;
                    it->key0_f.k5_sp = sp0;
                    it->key0_f.k6_sc = sc0_f + ct_bonus;
                } else {
                    it->key0_f.k0_crit = 0;
                    it->key0_f.k1_u0_em = 0;
                    it->key0_f.k2_cliff = 0;
                    it->key0_f.k3_harq = 0;
                    it->key0_f.k4_edf = 0.0;
                    it->key0_f.k5_sp = 0;
                    it->key0_f.k6_sc = sc0_f;
                }
            }

            const int32_t is_lp1 = (drift_act == 1) ? 1 : 0;
            const double g1_f = fin_f ? (is_lp1 ? 1.0 : (needs_u0 ? 0.0 : u1_disc)) : 1.0;
            const double sc1_f = base_u1 * scale_f - prb_pen_f + lyap_u0 * g1_f;
            it->key1_f.valid = 1;
            if (ct > 0 && !needs_u0) {
                int32_t sp1 = 0;
                const int32_t raw_sp1 = ((is_lp1 && fin_f) || (!fin_f)) ? 1 : 0;
                if (min_ovr_mode == OARC_V73_MINOVR_SLACK_RETRY) sp1 = force_slot_sr ? raw_sp1 : 0;
                else if (min_ovr_mode == OARC_V73_MINOVR_NO_SLOT_LOCK) sp1 = 0;
                else sp1 = raw_sp1;
                it->key1_f.k0_crit = 1;
                it->key1_f.k1_u0_em = 0;
                it->key1_f.k2_cliff = cliff_em;
                it->key1_f.k3_harq = 0;
                it->key1_f.k4_edf = edf_urg;
                it->key1_f.k5_sp = sp1;
                it->key1_f.k6_sc = sc1_f + ct_bonus;
            } else {
                it->key1_f.k0_crit = 0;
                it->key1_f.k1_u0_em = 0;
                it->key1_f.k2_cliff = 0;
                it->key1_f.k3_harq = 0;
                it->key1_f.k4_edf = 0.0;
                it->key1_f.k5_sp = 0;
                it->key1_f.k6_sc = sc1_f;
            }
        }
    }

    int32_t used_mask[OARC_V73_MAX_UES] = { 0 };
    int32_t free0 = prbs_per_slot;
    int32_t free1 = prbs_per_slot;
    int32_t cnt0 = 0;
    int32_t cnt1 = 0;
    int32_t n_chosen = 0;
    int32_t slot0_ues[OARC_V73_MAX_GRANTS];
    int32_t slot0_wfull[OARC_V73_MAX_GRANTS];
    int32_t slot1_ues[OARC_V73_MAX_GRANTS];
    int32_t slot1_wfull[OARC_V73_MAX_GRANTS];

    for (int32_t step = 0; step < max_grants_batch; ++step) {
        OarcV73Key7 best_key = { 1, 0, 0, 0, 0, 0.0, 0, 0.0 };
        int32_t best_idx = -1;
        int32_t best_pos = -1;
        int32_t best_w = 0;
        int32_t best_cap = 0;

        if (cnt0 < max_grants_slot && free0 > 0) {
            for (int32_t idx = 0; idx < n_elig; ++idx) {
                if (used_mask[idx]) continue;
                const OarcV73Item *it = &items[idx];
                if (it->drift_act == 2 || it->drift_act == 1) continue;
                if (free0 >= it->w_full) {
                    if (it->key0_f.valid && oarc_v73_key7_gt(&it->key0_f, &best_key)) {
                        best_key = it->key0_f;
                        best_idx = idx;
                        best_pos = 0;
                        best_w = it->w_full;
                        best_cap = it->cap_wfull;
                    }
                } else {
                    const int32_t *wtab = width_tables[it->m_now];
                    const int32_t w = oarc_v73_min_width(wtab, it->est_b, free0);
                    const int32_t cap_b = wtab[w];
                    if (cap_b <= 0) continue;
                    const int32_t fin = (cap_b >= it->est_b) ? 1 : 0;
                    const double frac = fin ? 1.0 : ((double)cap_b / (double)it->est_b);
                    const double g0 = fin ? 1.0 : 0.85;
                    const double sc = it->base_u0 * (0.35 + 0.65 * frac) - prb_w * ((double)w * inv_prb) + it->lyap_u0 * g0;
                    OarcV73Key7 key;
                    key.valid = 1;
                    if (it->ct > 0) {
                        int32_t sp0 = 0;
                        if (min_ovr_mode == OARC_V73_MINOVR_SLACK_RETRY) sp0 = it->force_slot_sr ? (fin ? 1 : 0) : 0;
                        else if (min_ovr_mode == OARC_V73_MINOVR_NO_SLOT_LOCK) sp0 = 0;
                        else sp0 = fin ? 1 : 0;
                        key.k0_crit = 1;
                        key.k1_u0_em = it->needs_u0 ? 1 : 0;
                        key.k2_cliff = it->cliff_em;
                        key.k3_harq = (it->tight_harq_ok && fin) ? 1 : 0;
                        key.k4_edf = it->edf_urg;
                        key.k5_sp = sp0;
                        key.k6_sc = sc + it->ct_bonus;
                    } else {
                        key.k0_crit = 0; key.k1_u0_em = 0; key.k2_cliff = 0; key.k3_harq = 0;
                        key.k4_edf = 0.0; key.k5_sp = 0; key.k6_sc = sc;
                    }
                    if (oarc_v73_key7_gt(&key, &best_key)) {
                        best_key = key; best_idx = idx; best_pos = 0; best_w = w; best_cap = cap_b;
                    }
                }
            }
        }

        if (cnt1 < max_grants_slot && free1 > 0) {
            for (int32_t idx = 0; idx < n_elig; ++idx) {
                if (used_mask[idx]) continue;
                const OarcV73Item *it = &items[idx];
                if (it->drift_act == 2) continue;
                if (free1 >= it->w_full) {
                    if (it->key1_f.valid && oarc_v73_key7_gt(&it->key1_f, &best_key)) {
                        best_key = it->key1_f;
                        best_idx = idx;
                        best_pos = 1;
                        best_w = it->w_full;
                        best_cap = it->cap_wfull;
                    }
                } else {
                    const int32_t *wtab = width_tables[it->m_now];
                    const int32_t w = oarc_v73_min_width(wtab, it->est_b, free1);
                    const int32_t cap_b = wtab[w];
                    if (cap_b <= 0) continue;
                    const int32_t fin = (cap_b >= it->est_b) ? 1 : 0;
                    const double frac = fin ? 1.0 : ((double)cap_b / (double)it->est_b);
                    const int32_t is_lp1 = (it->drift_act == 1) ? 1 : 0;
                    const double g1 = fin ? (is_lp1 ? 1.0 : (it->needs_u0 ? 0.0 : u1_disc)) : 1.0;
                    const double sc = it->base_u1 * (0.35 + 0.65 * frac) - prb_w * ((double)w * inv_prb) + it->lyap_u0 * g1;
                    OarcV73Key7 key;
                    key.valid = 1;
                    if (it->ct > 0 && !it->needs_u0) {
                        int32_t sp1 = 0;
                        const int32_t raw_sp1 = ((is_lp1 && fin) || (!fin)) ? 1 : 0;
                        if (min_ovr_mode == OARC_V73_MINOVR_SLACK_RETRY) sp1 = it->force_slot_sr ? raw_sp1 : 0;
                        else if (min_ovr_mode == OARC_V73_MINOVR_NO_SLOT_LOCK) sp1 = 0;
                        else sp1 = raw_sp1;
                        key.k0_crit = 1;
                        key.k1_u0_em = 0;
                        key.k2_cliff = it->cliff_em;
                        key.k3_harq = 0;
                        key.k4_edf = it->edf_urg;
                        key.k5_sp = sp1;
                        key.k6_sc = sc + it->ct_bonus;
                    } else {
                        key.k0_crit = 0; key.k1_u0_em = 0; key.k2_cliff = 0; key.k3_harq = 0;
                        key.k4_edf = 0.0; key.k5_sp = 0; key.k6_sc = sc;
                    }
                    if (oarc_v73_key7_gt(&key, &best_key)) {
                        best_key = key; best_idx = idx; best_pos = 1; best_w = w; best_cap = cap_b;
                    }
                }
            }
        }

        if (best_idx < 0) break;
        used_mask[best_idx] = 1;
        const int32_t u_pick = items[best_idx].ue_id;
        out_chosen[n_chosen].ue_id = u_pick;
        out_chosen[n_chosen].slot_pos = best_pos;
        out_chosen[n_chosen].cap_bytes = best_cap;
        n_chosen += 1;
        if (best_pos == 0) {
            slot0_ues[cnt0] = u_pick;
            slot0_wfull[cnt0] = items[best_idx].w_full;
            cnt0 += 1;
            free0 -= best_w;
        } else {
            slot1_ues[cnt1] = u_pick;
            slot1_wfull[cnt1] = items[best_idx].w_full;
            cnt1 += 1;
            free1 -= best_w;
        }
    }

    int32_t ord_cursor = 0;
    oarc_v73_order_slot(slot0_ues, slot0_wfull, cnt0, 0, prbs_per_slot, out_chosen, &ord_cursor);
    oarc_v73_order_slot(slot1_ues, slot1_wfull, cnt1, 1, prbs_per_slot, out_chosen, &ord_cursor);

    if (out_kernel_ns) {
        *out_kernel_ns = oarc_v73_now_ns() - t_start;
    }
    return n_chosen;
}

OARC_V73_API int32_t oarc_v73_select_batch_225(
    const OarcV73Ctx225 *ctx,
    const int32_t width_tables[OARC_V73_MAX_MCS][OARC_V73_MAX_PRBS + 1],
    const OarcV73EligUeIn *elig,
    int32_t n_elig,
    int32_t next_tscai,
    double v_t,
    double max_prot_debt,
    int32_t link_stress,
    OarcV73ChosenOut *out_chosen,
    uint64_t *out_kernel_ns
) {
    return oarc_v73_select_core(ctx, 0, width_tables, elig, n_elig, next_tscai, v_t, max_prot_debt, link_stress, out_chosen, out_kernel_ns);
}

OARC_V73_API int32_t oarc_v73_select_batch_909(
    const OarcV73Ctx909 *ctx,
    const int32_t width_tables[OARC_V73_MAX_MCS][OARC_V73_MAX_PRBS + 1],
    const OarcV73EligUeIn *elig,
    int32_t n_elig,
    int32_t next_tscai,
    double v_t,
    double max_prot_debt,
    int32_t link_stress,
    OarcV73ChosenOut *out_chosen,
    uint64_t *out_kernel_ns
) {
    return oarc_v73_select_core(0, ctx, width_tables, elig, n_elig, next_tscai, v_t, max_prot_debt, link_stress, out_chosen, out_kernel_ns);
}

OARC_V73_API void oarc_v73_benchmark_batches_225(
    const OarcV73Ctx225 *ctx,
    const int32_t width_tables[OARC_V73_MAX_MCS][OARC_V73_MAX_PRBS + 1],
    const OarcV73EligUeIn *batch_elig_flat,
    const int32_t *batch_n_elig,
    const int32_t *batch_next_tscai,
    const double *batch_vt,
    const double *batch_max_debt,
    const int32_t *batch_link_stress,
    int32_t n_batches,
    int32_t stride_ues,
    uint64_t *out_latencies_ns,
    int32_t *out_total_grants
) {
    OarcV73ChosenOut chosen_buf[OARC_V73_MAX_GRANTS];
    int32_t tot_g = 0;
    if (n_batches > 0) {
        uint64_t dummy_ns = 0;
        (void)oarc_v73_select_batch_225(ctx, width_tables, batch_elig_flat, batch_n_elig[0], batch_next_tscai[0], batch_vt[0], batch_max_debt[0], batch_link_stress[0], chosen_buf, &dummy_ns);
    }
    for (int32_t b = 0; b < n_batches; ++b) {
        uint64_t k_ns = 0;
        int32_t ng = oarc_v73_select_batch_225(ctx, width_tables, &batch_elig_flat[(int64_t)b * (int64_t)stride_ues], batch_n_elig[b], batch_next_tscai[b], batch_vt[b], batch_max_debt[b], batch_link_stress[b], chosen_buf, &k_ns);
        out_latencies_ns[b] = k_ns;
        tot_g += ng;
    }
    if (out_total_grants) *out_total_grants = tot_g;
}

OARC_V73_API void oarc_v73_benchmark_batches_909(
    const OarcV73Ctx909 *ctx,
    const int32_t width_tables[OARC_V73_MAX_MCS][OARC_V73_MAX_PRBS + 1],
    const OarcV73EligUeIn *batch_elig_flat,
    const int32_t *batch_n_elig,
    const int32_t *batch_next_tscai,
    const double *batch_vt,
    const double *batch_max_debt,
    const int32_t *batch_link_stress,
    int32_t n_batches,
    int32_t stride_ues,
    uint64_t *out_latencies_ns,
    int32_t *out_total_grants
) {
    OarcV73ChosenOut chosen_buf[OARC_V73_MAX_GRANTS];
    int32_t tot_g = 0;
    if (n_batches > 0) {
        uint64_t dummy_ns = 0;
        (void)oarc_v73_select_batch_909(ctx, width_tables, batch_elig_flat, batch_n_elig[0], batch_next_tscai[0], batch_vt[0], batch_max_debt[0], batch_link_stress[0], chosen_buf, &dummy_ns);
    }
    for (int32_t b = 0; b < n_batches; ++b) {
        uint64_t k_ns = 0;
        int32_t ng = oarc_v73_select_batch_909(ctx, width_tables, &batch_elig_flat[(int64_t)b * (int64_t)stride_ues], batch_n_elig[b], batch_next_tscai[b], batch_vt[b], batch_max_debt[b], batch_link_stress[b], chosen_buf, &k_ns);
        out_latencies_ns[b] = k_ns;
        tot_g += ng;
    }
    if (out_total_grants) *out_total_grants = tot_g;
}
