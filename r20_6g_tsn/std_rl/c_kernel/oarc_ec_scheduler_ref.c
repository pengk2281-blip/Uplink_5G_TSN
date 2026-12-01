/*
 * Portable ISO C99 Reference Implementation for EC-CPPO-PID + OARC-DynV Scheduler Kernel.
 * Bit-for-bit algebraic match to `FastOARCv3Scheduler` (`fast_oarc_kernel.py`).
 * Zero heap allocations (`malloc`/`free` never called); strict bounded stack footprint.
 */
#include "oarc_ec_scheduler_ref.h"
#include <math.h>

static double oarc_softplus_clamped(double x) {
    if (x < -10.0) x = -10.0;
    if (x > 10.0) x = 10.0;
    return log1p(exp(x));
}

void oarc_unpack_weights(const double theta[OARC_NUM_PARAMS], int32_t use_vq, OarcActorWeights *out) {
    int32_t idx = 0;
    for (int32_t h = 0; h < OARC_HIDDEN_DIM; ++h) {
        for (int32_t i = 0; i < OARC_INPUT_DIM; ++i) {
            out->w1[h][i] = theta[idx++];
        }
    }
    for (int32_t h = 0; h < OARC_HIDDEN_DIM; ++h) {
        out->b1[h] = theta[idx++];
    }
    for (int32_t o = 0; o < OARC_OUTPUT_DIM; ++o) {
        for (int32_t h = 0; h < OARC_HIDDEN_DIM; ++h) {
            out->w2[o][h] = theta[idx++];
        }
    }
    for (int32_t o = 0; o < OARC_OUTPUT_DIM; ++o) {
        out->b2[o] = theta[idx++];
    }
    out->prb_weight = 0.08 * oarc_softplus_clamped(theta[idx++]);
    out->vq_drift_weight = use_vq ? oarc_softplus_clamped(theta[idx]) : 0.0;
}

double oarc_exact_freedman_root(double nu, double bound_m, double log_inv_delta) {
    double nu_pos = (nu > 0.0) ? nu : 0.0;
    double m_pos = (bound_m > 0.0) ? bound_m : 0.0;
    double l_pos = (log_inv_delta > 0.0) ? log_inv_delta : 0.0;
    double half_b = (m_pos * l_pos) / 3.0;
    return half_b + sqrt(half_b * half_b + 2.0 * nu_pos * l_pos);
}

int32_t oarc_lex_bbf_tier(int32_t allowed_budget, int32_t public_missed, int32_t r_min) {
    if (r_min < 0) return 0;
    int32_t rem_b = allowed_budget - public_missed;
    if (rem_b > r_min) return 0;
    if (rem_b == 0) return 3;
    if (rem_b == 1) return 2;
    return 1;
}

static int32_t oarc_min_width(const int32_t *wtab, int32_t target_bytes, int32_t max_w) {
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

typedef struct {
    int32_t is_crit;
    int32_t crit_u0_emerg;
    int32_t cliff_emerg;
    double edf_urg;
    int32_t slot_pref;
    double score;
} OarcLexKey;

static int32_t oarc_key_gt(const OarcLexKey *a, const OarcLexKey *b) {
    if (a->is_crit != b->is_crit) return a->is_crit > b->is_crit;
    if (a->crit_u0_emerg != b->crit_u0_emerg) return a->crit_u0_emerg > b->crit_u0_emerg;
    if (a->cliff_emerg != b->cliff_emerg) return a->cliff_emerg > b->cliff_emerg;
    if (a->edf_urg != b->edf_urg) return a->edf_urg > b->edf_urg;
    if (a->slot_pref != b->slot_pref) return a->slot_pref > b->slot_pref;
    return a->score > b->score;
}

static void oarc_forward_ue(
    const OarcActorWeights *w,
    const double feat[OARC_INPUT_DIM],
    double *l_u0,
    double *l_u1,
    double *l_skip
) {
    double hid[OARC_HIDDEN_DIM];
    for (int32_t h = 0; h < OARC_HIDDEN_DIM; ++h) {
        double s = w->b1[h];
        for (int32_t i = 0; i < OARC_INPUT_DIM; ++i) {
            s += w->w1[h][i] * feat[i];
        }
        hid[h] = tanh(s);
    }
    double out[OARC_OUTPUT_DIM];
    for (int32_t o = 0; o < OARC_OUTPUT_DIM; ++o) {
        double s = w->b2[o];
        for (int32_t h = 0; h < OARC_HIDDEN_DIM; ++h) {
            s += w->w2[o][h] * hid[h];
        }
        out[o] = s;
    }
    *l_u0 = out[0];
    *l_u1 = out[1];
    *l_skip = out[2];
}

int32_t oarc_select_grants_c99(
    const OarcActorWeights *weights,
    const OarcRuntimeConfig *rcfg,
    const OarcEligibleUeInput *elig,
    int32_t n_elig,
    const int32_t width_tables[][OARC_MAX_PRBS + 1],
    int32_t prbs_per_slot,
    int32_t max_grants_slot,
    int32_t max_grants_batch,
    double v_t,
    OarcGrantOut *out_grants
) {
    if (n_elig <= 0) return 0;
    if (n_elig > OARC_MAX_UES) n_elig = OARC_MAX_UES;
    if (max_grants_batch > OARC_MAX_GRANTS) max_grants_batch = OARC_MAX_GRANTS;

    double base_u0[OARC_MAX_UES];
    double base_u1[OARC_MAX_UES];
    double lyap_u0[OARC_MAX_UES];
    int32_t ct_arr[OARC_MAX_UES];
    int32_t w_full[OARC_MAX_UES];
    int32_t used[OARC_MAX_UES];

    double inv_vt = 1.0 / v_t;
    double inv_vmax = 1.0 / rcfg->v_max;
    double inv_prb = 1.0 / (double)prbs_per_slot;

    for (int32_t i = 0; i < n_elig; ++i) {
        const OarcEligibleUeInput *e = &elig[i];
        double l0 = 0.0, l1 = 0.0, ls = 0.0;
        oarc_forward_ue(weights, e->feat, &l0, &l1, &ls);
        double dl0 = l0 - ls;
        double dl1 = l1 - ls;
        base_u0[i] = (e->is_protected && dl0 >= 0.0)
            ? (rcfg->v_max * tanh(dl0 * inv_vmax))
            : (v_t * tanh(dl0 * inv_vt));
        base_u1[i] = (e->is_protected && dl1 >= 0.0)
            ? (rcfg->v_max * tanh(dl1 * inv_vmax))
            : (v_t * tanh(dl1 * inv_vt));
        lyap_u0[i] = (weights->vq_drift_weight > 0.0 && e->is_protected && !e->uncompletable)
            ? (weights->vq_drift_weight * e->q_buf)
            : 0.0;
        ct_arr[i] = (e->is_periodic && e->is_protected && !e->uncompletable)
            ? oarc_lex_bbf_tier(e->allowed_budget, e->public_missed, rcfg->r_min)
            : 0;
        w_full[i] = oarc_min_width(width_tables[e->mcs_now], e->est_bytes, prbs_per_slot);
        used[i] = 0;
    }

    int32_t free_prb[2] = { prbs_per_slot, prbs_per_slot };
    int32_t slot_cnt[2] = { 0, 0 };
    int32_t n_out = 0;

    for (int32_t g = 0; g < max_grants_batch; ++g) {
        OarcLexKey best_key = { 0, 0, 0, 0.0, 0, 0.0 };
        int32_t best_idx = -1;
        int32_t best_pos = -1;
        int32_t best_w = 0;

        for (int32_t pos = 0; pos < 2; ++pos) {
            if (slot_cnt[pos] >= max_grants_slot || free_prb[pos] <= 0) continue;
            for (int32_t i = 0; i < n_elig; ++i) {
                if (used[i]) continue;
                const OarcEligibleUeInput *e = &elig[i];
                const int32_t *wtab = width_tables[e->mcs_now];
                int32_t w = (free_prb[pos] >= w_full[i])
                    ? w_full[i]
                    : oarc_min_width(wtab, e->est_bytes, free_prb[pos]);
                int32_t cap_b = wtab[w];
                if (cap_b <= 0) continue;

                int32_t fin = (cap_b >= e->est_bytes) ? 1 : 0;
                double frac = fin ? 1.0 : ((double)cap_b / (double)(e->est_bytes > 0 ? e->est_bytes : 1));
                double bu = (pos == 0) ? base_u0[i] : base_u1[i];
                double g_pos = fin
                    ? ((pos == 0) ? 1.0 : (e->needs_u0 ? 0.0 : rcfg->u1_drift_discount))
                    : ((pos == 1) ? 1.0 : 0.85);
                double sc = bu * (0.35 + 0.65 * frac) - weights->prb_weight * ((double)w * inv_prb) + lyap_u0[i] * g_pos;
                int32_t ct = ct_arr[i];
                int32_t gate_ok = !(pos == 1 && e->needs_u0);

                OarcLexKey key;
                if (ct > 0 && gate_ok) {
                    key.is_crit = 1;
                    key.crit_u0_emerg = (pos == 0 && e->needs_u0) ? 1 : 0;
                    key.cliff_emerg = (ct == 3) ? 1 : 0;
                    key.edf_urg = -floor(e->rem_ms * 100.0 + 0.5) / 100.0;
                    key.slot_pref = ((pos == 0 && fin) || (pos == 1 && !fin)) ? 1 : 0;
                    key.score = sc + 0.1 * (double)ct;
                } else {
                    key.is_crit = 0;
                    key.crit_u0_emerg = 0;
                    key.cliff_emerg = 0;
                    key.edf_urg = 0.0;
                    key.slot_pref = 0;
                    key.score = sc;
                }
                if (oarc_key_gt(&key, &best_key)) {
                    best_key = key;
                    best_idx = i;
                    best_pos = pos;
                    best_w = w;
                }
            }
        }
        if (best_idx < 0) break;
        used[best_idx] = 1;
        free_prb[best_pos] -= best_w;
        slot_cnt[best_pos] += 1;
        out_grants[n_out].ue_id = elig[best_idx].ue_id;
        out_grants[n_out].slot_pos = best_pos;
        out_grants[n_out].prb_width = best_w;
        n_out += 1;
    }
    return n_out;
}
