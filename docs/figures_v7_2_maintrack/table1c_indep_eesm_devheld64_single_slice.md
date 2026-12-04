# Table 1C — Independent Parameterized Subband-EESM / CB-Segmented Model-Shift Validation (`DEV_HELD64 [1200..1263]`)

> **Honest Model Scope (`Red-Team Severe #4`)**: Parameterized 6-subband EESM + 3GPP TS 38.212 LDPC BG2 code-block segmentation (`K_cb=3840`) model-shift abstraction (`Holm m=3: 2/3`, `H3 = False`). Non-Causal Protected-Only Oracle Ceiling on `eesm_bler20` = **`96.88%`** (`2/64` exogenous deep-fade outage episodes).

| Arm (`DEV_HELD64 [1200..1263]`) | EESM Nom Met | EESM Raw Met | EESM Nom AET | OLLA-Shock | BLER20 (Oracle Ceil 96.9%) | `m5` Nom | MultiCell ICI |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `SlotAligned_v7_Adapt` | 99.84% | 99.38% | 64.65% | 97.66% | 69.06% | 83.59% | 79.69% |
| `NoVQ_v71_lam6.0_FullNoVQ` | 88.59% | 59.38% | 60.31% | 70.78% | 15.94% | 83.59% | 37.34% |
| `NoVQ_v71_lam8.0_FullNoVQ` | 88.75% | 58.28% | 58.66% | 72.34% | 14.69% | 85.16% | 36.09% |
| `Shield_RawSel_v7_Adapt` | 99.53% | 99.22% | 66.26% | 97.50% | 63.28% | 77.81% | 72.50% |
| `External_DeepMLP_10s_VQ` | 100.00% | 100.00% | 62.78% | 98.28% | 74.69% | 91.41% | 79.69% |
| `External_DeepMLP_10s_NoVQ60` | 94.69% | 88.28% | 55.26% | 74.38% | 19.69% | 93.44% | 44.06% |
| `FixedPLCPrio_LearnedRes` | 100.00% | — | 62.77% | 98.44% | 63.44% | 89.22% | 75.31% |
| `LinearIdx_v7_Adapt` | 99.06% | 98.59% | 62.91% | 97.81% | 61.41% | 77.34% | 73.28% |
| `Ext_RHC_LP_3Step` | 100.00% | — | 43.27% | 54.69% | 25.00% | 95.31% | 67.19% |
| `Ext_RawState_LagPPO` | 94.38% | 94.38% | 57.48% | 24.69% | 9.22% | 87.81% | 45.31% |
