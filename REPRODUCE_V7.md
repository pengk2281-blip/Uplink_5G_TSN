# `v7.5 CERT17` 处女盲测确认与 `v7..v7.4` 完整证据链：跨平台独立复现与只读审计指南

> **历史存档说明**：本文件仅适用于历史冻结代次 `v7..v7.5`（下文 `cert[2896..2999]` 未触碰等表述仅对应当时 2026-12-05 快照；该切片已用于 `v8 CERT18` 冻结存档）。当前正式投稿主线为 `v9.1 PredVQ-RL`（`CERT19` + `REP20`，`397/397` 锁），请查 [`REVIEWER_GUIDE.md`](REVIEWER_GUIDE.md) 与 [`ACTIVE_RESEARCH_STATE.md`](ACTIVE_RESEARCH_STATE.md)。

## 1. 数据集物理隔离与不可变锁链（`310/310` SHA-256 锁，严格分离历史集、开发修订集与处女盲测集）

1. **`CERT17 [2832..2895]`（`v7.5`，9 锁 — 新主方法家族 `HARQSlack_225p_VQ` 的唯一独立处女盲测基准）**：执行前全库 `CERT17` 访问记录为 `0`，`v7.4` 全部策略权重与非坍塌 `5s` QMIX 权重 **100% 冻结零重训**；先在 `TRAIN [0..911] -> DEV64 [1016..1079]` 完成 `5` 点 `tau_u0 in {12.0, 13.5, 14.6, 16.0, 19.6} ms` 敏感性，再在 `CERT17` 单次盲测确认（`Op1..Op3 = 3/3 True`，`Global Holm m=5: 5/5 True`）。`cert[2896..2999]` 未触碰且永久封存。
2. **`CONF_CLEAN64 [1400..1463]`（`v7.3` 19 锁 + `v7.3.1` 12 锁 + `v7.4` 10 锁 — 方法开发与修订切片）**：诚实界定为 `out-of-training-sample` 多轮方法修订切片，训练并锁定 `HARQSlack_225p_VQ`、同采集器 `NoVQ (lam=2.2..8.0)` 与全 `5s` 非坍塌 `QMIX_2Tier_5s_Stabilized`。
3. **`CERT16 [2768..2831]`（`v7`，19 锁 — 上一代主臂 `SlotAligned_v7` 历史盲测存档）**：`Global Holm m=12: 10/12 (ALL=False)`，永久冻结且不冒充 `HARQSlack_225p_VQ` 的盲测凭证。
4. **`DEV_HELD64 [1200..1263]`（`v7.1`，14 锁）& `HELD_CONF64 [1300..1363]`（`v7.2`，19 锁）**：旧主臂跨信道模型移位与首轮零回退历史存档。

## 2. 环境依赖与一键跨平台（Windows + Linux）洁净室源码编译 + 仿真复现

- **Python 环境**：纯 Python 3.10+ 标准库（Windows `3.12.10` / Linux `gpu3` `3.12.16`，零第三方 pip 依赖）。
- **原生编译器**：ISO C99 与 C++17 编译器（Windows 自动使用 `winlibs/mingw64/bin/{gcc,g++}.exe`；Linux 自动使用系统 `gcc`/`g++`，参数 `-O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror`）。

```powershell
# 1) 只读校验全部七代锁定包（301 历史锁 + 9 v7.5 CERT17 锁 = 310/310 SHA-256 锁）
python tools/audit_v7_cert16.py
python tools/audit_v7_1_maintrack.py
python tools/audit_v7_2_final.py
python tools/audit_v7_3_final.py
python tools/audit_v7_3_1_final.py
python tools/audit_v7_4_final.py
python tools/audit_v7_5_cert17.py

# 2) 端到端洁净室从源码编译 + CERT17 鲜活回合仿真复现校验
#    （隔离临时目录从源码编译 C99 与 C++17 v7.4，在 CERT17 上鲜活重跑 Python Backstop/Raw 与 10 种子×64 回合 C++17 核验 0 失配与 0.000000000 数值偏差）
python tools/verify_cleanroom_v7_5.py
python tools/verify_cleanroom_v7_4.py

# 3) 运行 v7..v7.5 全部 37 项核心单元测试
python -m unittest discover -s r20_6g_tsn/tests -p "test_v7*.py"

# 4) 重新生成 v7.5 CERT17 6 页 IEEE ICC/GLOBECOM 投稿图表与三表总包
python tools/generate_v7_5_icc_final_figures.py
```

## 3. 从零复现 `v7.5` `DEV64` `tau_u0` 5 点敏感性、协议冻结与 `CERT17` 盲测核验（可选）

```powershell
# 1) 在 TRAIN [0..3] 执行端到端冒烟（零 CERT 访问，验证 13 类策略 C++17 0 失配与全流程接口）
python -m r20_6g_tsn.std_rl.v7_5_cert17_core_and_study --dry-run-smoke --workers 24

# 2) 在 TRAIN [0..911] -> DEV64 [1016..1079] 上复现 5 点 tau_u0 in {12.0, 13.5, 14.6, 16.0, 19.6} ms 敏感性
python -m r20_6g_tsn.std_rl.v7_5_cert17_core_and_study --run-tau-sensitivity --workers 32

# 3) 校验已锁定的 CERT17 单次盲测包（注：--execute-cert17 受防重跑锁保护，防止覆盖冻结盲测原件）
python tools/audit_v7_5_cert17.py
```

## 4. 统一原生 ISO C99 调度推理内核（`225p` & `909p`）经验时延分账（`12,240` 批次 / 规模，`500 µs` 槽位预算）

> **边界声明**：以下数据严格界定为被测通用 OS/CPU 平台上的**纯 C99 调度推理内核（scheduling inference-kernel）经验执行耗时**（不含 OS 网络栈或 PHY 基带处理，亦不冒充形式化 RTOS 静态 WCET 认证），配合零动态堆分配静态内存与解析最坏浮点操作上界（`225p`: `16 UE = 11,880 ops` / `32 UE = 31,928 ops`；`909p`: `16 UE = 33,288 ops` / `32 UE = 74,744 ops`），且与 `HARQSlack_225p_VQ` 决策逐比特一致。

- **`OARCv5_225p_NativeC99_PureKernel`（`1,888 B` 静态上下文、`0` 动态堆分配）**：`16 UE` P99 **`4.76 µs`** / Max **`8.25 µs`**；`32 UE` 拥塞 P99 **`8.29 µs`** / Max **`195.82 µs`** · **`> 500 µs` 超时 = `0 / 12,240`**。
- **`DeepMLP_909p_NativeC99_PureKernel`（`7,376 B` 静态上下文、`0` 动态堆分配）**：`16 UE` P99 **`14.47 µs`** / Max **`188.39 µs`**；`32 UE` 拥塞 P99 **`24.31 µs`** / Max **`37.04 µs`** · **`> 500 µs` 超时 = `0 / 12,240`**。
