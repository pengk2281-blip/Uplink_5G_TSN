/*
 * Portable ISO C99 Reference Inference Kernel for EC-CPPO-PID + OARC-DynV
 * (Zero dynamic allocation, static footprint <= 3.26 KB, O(N_elig) MLP + O(G * N_elig) greedy).
 *
 * Exact mathematical specification matching `FastOARCv3Scheduler` / `OARCv3CleanPolicy`:
 *   - Equivariant actor MLP: 18 -> 10 (tanh) -> 3 (logit_U0, logit_U1, skip_threshold) = 223 weights
 *   - 2 learnable softplus scalars: prb_weight = 0.08 * softplus(theta[223]),
 *                                   vq_drift_weight = softplus(theta[224])
 *   - Exact quadratic-root Freedman-Bernstein link-hazard null test (Prop. 2)
 *   - Finite-horizon excess-miss risk integrator (Prop. 3)
 *   - Bounded-utility asymmetric dynamic-V(t) scoring (Prop. 1)
 *   - Discrete-time Lexicographic Budget-Barrier Filter `Lex-BBF` (Prop. 4)
 *
 * FLOPs per 5 ms TDD batch:
 *   - 16 UEs (G=4):  ~7,040 FLOPs  (< 5 us on a 2 GHz gNB ARM/x86 DSP core)
 *   - 32 UEs (G=8): ~14,080 FLOPs  (< 10 us on a 2 GHz gNB ARM/x86 DSP core)
 */
#ifndef OARC_EC_SCHEDULER_REF_H
#define OARC_EC_SCHEDULER_REF_H

#include <stdint.h>

#define OARC_MAX_UES        64
#define OARC_INPUT_DIM      18
#define OARC_HIDDEN_DIM     10
#define OARC_OUTPUT_DIM     3
#define OARC_NUM_PARAMS     225
#define OARC_MAX_PRBS       128
#define OARC_MAX_GRANTS     16

typedef struct {
    double w1[OARC_HIDDEN_DIM][OARC_INPUT_DIM];
    double b1[OARC_HIDDEN_DIM];
    double w2[OARC_OUTPUT_DIM][OARC_HIDDEN_DIM];
    double b2[OARC_OUTPUT_DIM];
    double prb_weight;
    double vq_drift_weight;
} OarcActorWeights;

typedef struct {
    double lambda_b;
    double prior_b0;
    double prior_weight;
    double delta_eb;
    double fb_rtt_thresh_ms;
    double eta_crc;
    double theta_max;
    double theta_deadband;
    double c_crc;
    double c_bler;
    double c_fb;
    double gamma_v;
    double v_max;
    double v_min;
    double u1_drift_discount;
    int32_t r_min;
    int32_t enable_dyn_v;
} OarcRuntimeConfig;

typedef struct {
    int32_t ue_id;
    int32_t est_bytes;
    int32_t mcs_now;
    int32_t is_periodic;
    int32_t is_protected;
    int32_t uncompletable;
    int32_t needs_u0;
    int32_t allowed_budget;
    int32_t public_missed;
    double rem_ms;
    double q_buf;
    double feat[OARC_INPUT_DIM];
} OarcEligibleUeInput;

typedef struct {
    int32_t ue_id;
    int32_t slot_pos; /* 0 = U0 (+4.0 ms), 1 = U1 (+4.5 ms) */
    int32_t prb_width;
} OarcGrantOut;

void oarc_unpack_weights(const double theta[OARC_NUM_PARAMS], int32_t use_vq, OarcActorWeights *out);

double oarc_exact_freedman_root(double nu, double bound_m, double log_inv_delta);

int32_t oarc_lex_bbf_tier(int32_t allowed_budget, int32_t public_missed, int32_t r_min);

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
);

#endif /* OARC_EC_SCHEDULER_REF_H */
