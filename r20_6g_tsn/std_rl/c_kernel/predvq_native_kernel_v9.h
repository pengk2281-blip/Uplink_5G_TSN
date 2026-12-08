/*
 * Portable ISO C99 gNB Inference Kernel (`v9`) for Train-Deploy Consistent Risk-Conditioned
 * & Contract-Weighted Predictive VQ (`PredVQ-RL v9`, 256 Params, 21 -> 10 -> 3 + 3 Scalars).
 *
 * Guarantees:
 *   1. Zero dynamic heap allocation (`malloc`/`calloc`/`realloc`/`free` NEVER called).
 *   2. Compact static context (`sizeof(PredVqV9Ctx) <= 2.25 KB`).
 *   3. Compiled with `-std=c99 -O3 -fno-fast-math -ffp-contract=off`: 100.000% IEEE-754
 *      `decision_trace_sha256` bit-identity with Python `PredVQv9CausalPolicy`.
 */
#ifndef PREDVQ_NATIVE_KERNEL_V9_H
#define PREDVQ_NATIVE_KERNEL_V9_H

#include <stdint.h>

#ifdef _WIN32
#define PREDVQ_V9_API __declspec(dllexport)
#else
#define PREDVQ_V9_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define PREDVQ_V9_MAX_UES      64
#define PREDVQ_V9_MAX_MCS      21
#define PREDVQ_V9_MAX_PRBS     129
#define PREDVQ_V9_MAX_GRANTS   16
#define PREDVQ_V9_INPUT_DIM    21
#define PREDVQ_V9_HIDDEN_DIM   10
#define PREDVQ_V9_OUTPUT_DIM   3
#define PREDVQ_V9_NUM_PARAMS   256

typedef struct {
    double w1[PREDVQ_V9_HIDDEN_DIM][PREDVQ_V9_INPUT_DIM];
    double b1[PREDVQ_V9_HIDDEN_DIM];
    double w2[PREDVQ_V9_OUTPUT_DIM][PREDVQ_V9_HIDDEN_DIM];
    double b2[PREDVQ_V9_OUTPUT_DIM];
    double prb_weight;
    double vq_drift_weight;
    double v_max;
    double eta_pred;
    double pert_coef;
    double contract_weight_exp;
    double u1_drift_discount;
    double period_ms;
    double deliv_u0_ms;
    double deliv_u1_ms;
    double retx_factor;
    int32_t kappa_u0;
    int32_t kappa_u1;
    int32_t prbs_per_slot;
    int32_t max_grants_slot;
    int32_t max_grants_batch;
    int32_t mode_code;                  /* 0 = pred_vq, 1 = settled_vq, 2 = no_vq */
    int32_t mask_class_identity;
    int32_t use_contract_weight;
    int32_t split_backlog_pert_weight;
    int32_t use_log_f1;
    int32_t use_risk_input_feat;
    int32_t _pad0;
} PredVqV9Ctx;

typedef struct {
    int32_t ue_id;
    int32_t est_b;
    int32_t is_per;
    int32_t is_prot;
    int32_t cls_code;       /* 0 = motion_plc, 1 = vision_sensor, 2 = async_event */
    int32_t m_now;
    int32_t m_bar;
    int32_t retry_debt_bytes;
    int32_t drift_act;
    int32_t allowed_bud;
    int32_t public_missed;
    int32_t nom_ip_b;
    int32_t acked_since_empty;
    int32_t _pad0;
    int64_t rem_ns;
    int64_t nom_dl_ns;
    double sla_target;
    double q_rc;
    double vq_starvation;
    double risk_s;
} PredVqV9UeIn;

typedef struct {
    int32_t ordered_ue_id;
    int32_t ordered_slot_pos;
    int32_t raw_ue_id;
    int32_t raw_slot_pos;
    int32_t raw_cap_bytes;
} PredVqV9GrantOut;

PREDVQ_V9_API int32_t predvq_v9_sizeof_ctx(void);
PREDVQ_V9_API int32_t predvq_v9_analytical_wcop(int32_t n_ues, int32_t max_grants_batch);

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
);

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
);

#ifdef __cplusplus
}
#endif

#endif /* PREDVQ_NATIVE_KERNEL_V9_H */
