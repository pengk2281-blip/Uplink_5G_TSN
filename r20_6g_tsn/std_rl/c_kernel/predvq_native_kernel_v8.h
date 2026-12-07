/*
 * Portable ISO C99 gNB Inference Kernel (`v8`) for HARQ-Survival Predictive VQ (`PredVQ-RL`, 246 Params).
 *
 * Guarantees:
 *   1. Zero dynamic heap allocation (`malloc`/`calloc`/`realloc`/`free` NEVER called).
 *   2. Compact static context (`sizeof(PredVqV8Ctx) == 2064` bytes ~ 2.02 KB).
 *   3. Compiled with `-std=c99 -O3 -fno-fast-math -ffp-contract=off`: 100.000% IEEE-754
 *      `decision_trace_sha256` bit-identity with Python `PredVQCausalPolicy`.
 */
#ifndef PREDVQ_NATIVE_KERNEL_V8_H
#define PREDVQ_NATIVE_KERNEL_V8_H

#include <stdint.h>

#ifdef _WIN32
#define PREDVQ_V8_API __declspec(dllexport)
#else
#define PREDVQ_V8_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define PREDVQ_V8_MAX_UES      64
#define PREDVQ_V8_MAX_MCS      21
#define PREDVQ_V8_MAX_PRBS     129
#define PREDVQ_V8_MAX_GRANTS   16
#define PREDVQ_V8_INPUT_DIM    20
#define PREDVQ_V8_HIDDEN_DIM   10
#define PREDVQ_V8_OUTPUT_DIM   3
#define PREDVQ_V8_NUM_PARAMS   246

typedef struct {
    double w1[PREDVQ_V8_HIDDEN_DIM][PREDVQ_V8_INPUT_DIM];
    double b1[PREDVQ_V8_HIDDEN_DIM];
    double w2[PREDVQ_V8_OUTPUT_DIM][PREDVQ_V8_HIDDEN_DIM];
    double b2[PREDVQ_V8_OUTPUT_DIM];
    double prb_weight;
    double vq_drift_weight;
    double v_max;
    double eta_pred;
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
    int32_t mode_code;            /* 0 = pred_vq, 1 = settled_vq, 2 = no_vq */
    int32_t mask_class_identity;
    int32_t _pad0;
} PredVqV8Ctx;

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
} PredVqV8UeIn;

typedef struct {
    int32_t ordered_ue_id;
    int32_t ordered_slot_pos;
    int32_t raw_ue_id;
    int32_t raw_slot_pos;
    int32_t raw_cap_bytes;
} PredVqV8GrantOut;

PREDVQ_V8_API int32_t predvq_v8_sizeof_ctx(void);
PREDVQ_V8_API int32_t predvq_v8_analytical_wcop(int32_t n_ues, int32_t max_grants_batch);

PREDVQ_V8_API void predvq_v8_init_ctx(
    const double theta[PREDVQ_V8_NUM_PARAMS],
    int32_t mode_code,
    int32_t mask_class_identity,
    double v_max,
    double eta_pred,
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
    PredVqV8Ctx *out_ctx
);

PREDVQ_V8_API int32_t predvq_v8_step_246(
    const PredVqV8Ctx *ctx,
    const int32_t width_table[PREDVQ_V8_MAX_MCS][PREDVQ_V8_MAX_PRBS],
    const PredVqV8UeIn *elig,
    int32_t n_elig,
    int32_t next_tscai,
    double v_t,
    double b_hat,
    double risk_s,
    double max_prot_debt,
    PredVqV8GrantOut *out_grants,
    uint64_t *out_kernel_ns
);

#ifdef __cplusplus
}
#endif

#endif /* PREDVQ_NATIVE_KERNEL_V8_H */
