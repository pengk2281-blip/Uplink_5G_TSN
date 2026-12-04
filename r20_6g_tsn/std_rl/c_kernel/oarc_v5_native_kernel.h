/*
 * Portable ISO C99 Real-Time gNB Inference Kernel for `OARC-v5` (`v7` / `v7.2`).
 *
 * Scientific & Hard-Real-Time Guarantees:
 *   1. Zero dynamic memory allocation (`malloc`/`calloc`/`realloc`/`free` NEVER called).
 *   2. Static context footprint: `sizeof(OarcV5KernelCtx) == 1888` bytes (`< 2 KB` L1 data cache).
 *   3. Exact analytical worst-case operation bound (`WCOP`):
 *        - Per-UE feature + feasibility (`k_future <= 6`) + `18 -> 10 -> 3` MLP: `<= 485` scalar ops/UE
 *        - Dual-slot greedy `Lex-BBF` allocation (`G` grants x `2` slots x `N` UEs): `<= 32` ops/(step, slot, UE)
 *        - Total `16 UE (G=4)`: `<= 11,856` scalar ops (`< 5 us` on 2 GHz core)
 *        - Total `32 UE (G=8)`: `<= 31,904` scalar ops (`< 15 us` on 2 GHz core)
 *   4. Compiled with `-O3 -fno-fast-math -ffp-contract=off`: preserves strict IEEE-754 double rounding
 *      for 100.000% bit-exact `decision_trace_sha256` match to Python `OARCv5CrossLayerPolicy`.
 */
#ifndef OARC_V5_NATIVE_KERNEL_H
#define OARC_V5_NATIVE_KERNEL_H

#include <stdint.h>

#ifdef _WIN32
#define OARC_V5_API __declspec(dllexport)
#else
#define OARC_V5_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define OARC_V5_MAX_UES      64
#define OARC_V5_MAX_MCS      21
#define OARC_V5_MAX_PRBS     128
#define OARC_V5_MAX_GRANTS   16
#define OARC_V5_INPUT_DIM    18
#define OARC_V5_HIDDEN_DIM   10
#define OARC_V5_OUTPUT_DIM   3
#define OARC_V5_NUM_PARAMS   225

/* Minimal override mode codes matching `OARCv5CrossLayerPolicy.minimal_override_mode` */
#define OARC_V5_MINOVR_SLACK_RETRY   0
#define OARC_V5_MINOVR_NO_SLOT_LOCK  1
#define OARC_V5_MINOVR_FULL          2

typedef struct {
    double w1[OARC_V5_HIDDEN_DIM][OARC_V5_INPUT_DIM];
    double b1[OARC_V5_HIDDEN_DIM];
    double w2[OARC_V5_OUTPUT_DIM][OARC_V5_HIDDEN_DIM];
    double b2[OARC_V5_OUTPUT_DIM];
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
} OarcV5KernelCtx;

typedef struct {
    int32_t ue_id;
    int32_t est_b;
    int32_t is_per;
    int32_t is_prot;
    int32_t cls_code;          /* 0 = motion_plc, 1 = vision_sensor, 2 = async_event */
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
} OarcV5EligUeIn;

typedef struct {
    int32_t ue_id;
    int32_t slot_pos;
    int32_t cap_bytes;
    int32_t ordered_ue_id;
    int32_t ordered_slot_pos;
} OarcV5ChosenOut;

OARC_V5_API int32_t oarc_v5_sizeof_ctx(void);
OARC_V5_API int32_t oarc_v5_sizeof_ue_in(void);
OARC_V5_API int32_t oarc_v5_analytical_wcop(int32_t n_ues, int32_t max_grants_batch);

OARC_V5_API void oarc_v5_init_ctx(
    const double theta[OARC_V5_NUM_PARAMS],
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
    OarcV5KernelCtx *out_ctx
);

OARC_V5_API int32_t oarc_v5_select_batch_c99(
    const OarcV5KernelCtx *ctx,
    const int32_t width_tables[OARC_V5_MAX_MCS][OARC_V5_MAX_PRBS + 1],
    const OarcV5EligUeIn *elig,
    int32_t n_elig,
    int32_t next_tscai,
    double v_t,
    double max_prot_debt,
    int32_t link_stress,
    OarcV5ChosenOut *out_chosen,
    uint64_t *out_kernel_ns
);

/* Pure C-side deterministic batch replay benchmark (eliminates Python FFI overhead to measure true gNB DSP WCET) */
OARC_V5_API void oarc_v5_benchmark_pure_c99_batches(
    const OarcV5KernelCtx *ctx,
    const int32_t width_tables[OARC_V5_MAX_MCS][OARC_V5_MAX_PRBS + 1],
    const OarcV5EligUeIn *batch_elig_flat,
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

#endif /* OARC_V5_NATIVE_KERNEL_H */
