/*
 * Portable ISO C99 gNB Inference Kernel (`v7.3`) supporting BOTH:
 *   - Compact `225p` `OARC-v5` (`18 -> 10 -> 3` planar weights, `sizeof(OarcV5KernelCtx225) == 1888` B)
 *   - High-Capacity `909p` `DeepMLP` (`18 -> 24 -> 16 -> 3` interleaved stride weights)
 *
 * Guarantees:
 *   1. Zero dynamic heap allocation (`malloc`/`calloc`/`realloc`/`free` NEVER called).
 *   2. Deterministic loop bounds (`WCOP_225p(32 UE, G=8) == 31,928` scalar ops;
 *      `WCOP_909p(32 UE, G=8) == 76,536` scalar ops).
 *   3. Compiled with `-std=c99 -O3 -fno-fast-math -ffp-contract=off`: preserves IEEE-754 double
 *      rounding for 100.000% `decision_trace_sha256` bit-identity with BOTH Python
 *      `OARCv5CrossLayerPolicy` (`225p`) AND `ExternalDeepMLPLagPPOPolicy` (`909p`).
 */
#ifndef OARC_V5_NATIVE_KERNEL_V73_H
#define OARC_V5_NATIVE_KERNEL_V73_H

#include <stdint.h>

#ifdef _WIN32
#define OARC_V73_API __declspec(dllexport)
#else
#define OARC_V73_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define OARC_V73_MAX_UES        64
#define OARC_V73_MAX_MCS        21
#define OARC_V73_MAX_PRBS       128
#define OARC_V73_MAX_GRANTS     16
#define OARC_V73_INPUT_DIM      18
#define OARC_V73_H_COMPACT      10
#define OARC_V73_DMLP_H1        24
#define OARC_V73_DMLP_H2        16
#define OARC_V73_OUTPUT_DIM     3
#define OARC_V73_PARAMS_225     225
#define OARC_V73_PARAMS_909     909

#define OARC_V73_MINOVR_SLACK_RETRY   0
#define OARC_V73_MINOVR_NO_SLOT_LOCK  1
#define OARC_V73_MINOVR_FULL          2

/* Exact 1,888-byte static context for 225p embedded deployment */
typedef struct {
    double w1[OARC_V73_H_COMPACT][OARC_V73_INPUT_DIM];
    double b1[OARC_V73_H_COMPACT];
    double w2[OARC_V73_OUTPUT_DIM][OARC_V73_H_COMPACT];
    double b2[OARC_V73_OUTPUT_DIM];
    double prb_weight;
    double vq_drift_weight;
    double v_max;
    double u1_drift_discount;
    double starv_scale;
    double prot_gate_k;
    double temporal_rho;
    int32_t min_mcs;
    int32_t max_mcs;
    int32_t prbs_per_slot;
    int32_t max_grants_slot;
    int32_t max_grants_batch;
    int32_t no_vq_mode;
    int32_t no_starv_eff;
    int32_t no_fade;
    int32_t no_tsn;
    int32_t en_cliff;
    int32_t en_harq_u0;
    int32_t min_ovr_mode;
} OarcV73Ctx225;

/* Static context for 909p DeepMLP (`18 -> 24 -> 16 -> 3`, interleaved per-neuron weights+bias) */
typedef struct {
    double deep_theta[OARC_V73_PARAMS_909];
    double prb_weight;
    double vq_drift_weight;
    double v_max;
    double u1_drift_discount;
    double starv_scale;
    double prot_gate_k;
    double temporal_rho;
    int32_t min_mcs;
    int32_t max_mcs;
    int32_t prbs_per_slot;
    int32_t max_grants_slot;
    int32_t max_grants_batch;
    int32_t no_vq_mode;
    int32_t no_starv_eff;
    int32_t no_fade;
    int32_t no_tsn;
    int32_t en_cliff;
    int32_t en_harq_u0;
    int32_t min_ovr_mode;
} OarcV73Ctx909;

typedef struct {
    int32_t ue_id;
    int32_t est_b;
    int32_t is_per;
    int32_t is_prot;
    int32_t cls_code;
    int32_t nom_dl_ns;
    int32_t nom_ip_b;
    int32_t m_now;
    int32_t m_bar;
    int32_t acked_since_empty;
    int32_t retry_debt_bytes;
    int32_t drift_act;
    int32_t allowed_bud;
    int32_t public_missed;
    int32_t r_hard;
    int32_t _pad0;
    int64_t rem_ns;
    double q_rc;
    double vq_starvation;
} OarcV73EligUeIn;

typedef struct {
    int32_t ue_id;
    int32_t slot_pos;
    int32_t cap_bytes;
    int32_t ordered_ue_id;
    int32_t ordered_slot_pos;
} OarcV73ChosenOut;

OARC_V73_API int32_t oarc_v73_sizeof_ctx225(void);
OARC_V73_API int32_t oarc_v73_sizeof_ctx909(void);
OARC_V73_API int32_t oarc_v73_sizeof_ue_in(void);
OARC_V73_API int32_t oarc_v73_analytical_wcop_225(int32_t n_ues, int32_t max_grants_batch);
OARC_V73_API int32_t oarc_v73_analytical_wcop_909(int32_t n_ues, int32_t max_grants_batch);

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
);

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
);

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
);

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
);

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
);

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
);

#ifdef __cplusplus
}
#endif

#endif /* OARC_V5_NATIVE_KERNEL_V73_H */
