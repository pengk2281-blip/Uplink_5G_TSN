# `v7 CERT16` 主盲测基准与 `v7.1..v7.4` 完整证据链：跨平台独立复现与只读审计指南

## 1. 数据集物理隔离与不可变锁链（`301/301` SHA-256 锁，零切片膨胀）

1. **`CERT16 [2768..2831]`（`v7`，19 锁 — 唯一主盲测确认基准）**：单次盲测，永久冻结（`allow_cert=False` 在全部后续模块强制生效）。
2. **`DEV_HELD64 [1200..1263]`（`v7.1`，14 锁）**：独立参数化 6 子带 EESM + LDPC BG2 码块分段模型移位复现切片。
3. **`HELD_CONF64 [1300..1363]`（`v7.2`，19 锁）**：零回退 VQ 首轮历史确认切片。
4. **`CONF_CLEAN64 [1400..1463]`（`v7.3` 19 锁 + `v7.3.1` 12 锁 + `v7.4` 10 锁 — **零新切片打开**）**：`v7.4` 在**不新开任何评估切片、不触碰全部 `291/291` 历史锁、且先通过 `TRAIN [0..3]` 锁前冒烟确保协议冻结后 `0` 代码修改**的前提下（[`PROTOCOL_V7_4_UNIFIED_CLOSURE.md`](file:///c:/Users/KPP/Desktop/复现/Uplink_5G_TSN/r20_6g_tsn/artifacts/v7_4_rl_pareto_and_qmix_closure_20261205/PROTOCOL_V7_4_UNIFIED_CLOSURE.md)），完成解析 HARQ 裕度零屏障纯 RL `HARQSlack_225p_VQ_Raw`（`100.00%` SLA / `75.82%` 异步按时率 / `0.00%` 改写）、真 `0`-RL 参数纯规则 `FixedPLCPrio_PureVQDPP`、全 `5s` 原始对偶耦合非发散 `QMIX_2Tier_5s_Stabilized`、同采集器 `NoVQ (lam=2.2..8.0)` 帕累托曲线及 `13` 类策略 `0 / 624` 失配 C++17 `v7.4` 对账。

## 2. 环境依赖与一键跨平台（Windows + Linux）洁净室源码编译 + 仿真复现

- **Python 环境**：纯 Python 3.10+ 标准库（Windows `3.12.10` / Linux `gpu3` `3.12.16`，零第三方 pip 依赖）。
- **原生编译器**：ISO C99 与 C++17 编译器（Windows 自动使用 `winlibs/mingw64/bin/{gcc,g++}.exe`；Linux 自动使用系统 `gcc`/`g++`，参数 `-O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror`）。

```powershell
# 1) 只读校验全部六代锁定包（291 历史锁 + 10 v7.4 锁 = 301/301 SHA-256 锁）
python tools/audit_v7_cert16.py
python tools/audit_v7_1_maintrack.py
python tools/audit_v7_2_final.py
python tools/audit_v7_3_final.py
python tools/audit_v7_3_1_final.py
python tools/audit_v7_4_final.py

# 2) 端到端洁净室从源码编译 + 鲜活回合仿真复现校验
#    （隔离临时目录从源码编译 C99 与 C++17 v7.4，鲜活重跑 Python 零屏障纯 RL 与 10 种子×64 回合 C++17 nom_raw 核验零偏差）
python tools/verify_cleanroom_v7_4.py

# 3) 运行 v7..v7.4 全部 31 项核心单元测试
python -m unittest discover -s r20_6g_tsn/tests -p "test_v7*.py"

# 4) 重新生成 6 页 IEEE ICC/GLOBECOM 投稿图表与三表总包
python tools/generate_v7_4_icc_final_figures.py
```

## 3. 从零复现 `v7.4` Stage A 全量训练、锁前冒烟、协议冻结与 Stage B 单次评测（可选，零 `CERT16` 访问）

```powershell
# 1) 先在 TRAIN [0..3] 执行端到端锁前冒烟（验证 13 类策略 C++17 0 失配与 SVG 出版质量门禁）
python -m r20_6g_tsn.std_rl.v7_4_trainers_and_study --dry-run-smoke --workers 24

# 2) 在 TRAIN [0..911] 上复现 10 种子 HARQSlack_225p_VQ + 4 档同采集器 NoVQ + 10 种子全 5s 非发散 QMIX
python -m r20_6g_tsn.std_rl.v7_4_trainers_and_study --train-all --workers 32

# 3) 冻结事前协议（校验 291/291 历史锁与输入 SHA-256），随后零修改单次执行 Stage B 全矩阵评测
python -m r20_6g_tsn.std_rl.v7_4_trainers_and_study --freeze-protocol
python -m r20_6g_tsn.std_rl.v7_4_trainers_and_study --execute-all --workers 32
```

## 4. 统一原生 ISO C99 调度推理内核（`225p` & `909p`）经验时延分账（`12,240` 批次 / 规模，`500 µs` 槽位预算）

> **边界声明**：以下数据严格界定为被测通用 OS/CPU 平台上的**纯 C99 调度推理内核（scheduling inference-kernel）经验执行耗时**（不含 OS 网络栈或 PHY 基带处理，亦不冒充形式化 RTOS 静态 WCET 认证），配合零动态堆分配静态内存与解析最坏浮点操作上界（`225p`: `16 UE = 11,880 ops` / `32 UE = 31,928 ops`；`909p`: `16 UE = 33,288 ops` / `32 UE = 74,744 ops`），且与 `v7.4` `HARQSlack_225p_VQ` 决策逐比特一致。

- **`OARCv5_225p_NativeC99_PureKernel`（`1,888 B` 静态上下文、`0` 动态堆分配）**：`16 UE` P99 **`4.76 µs`** / Max **`8.25 µs`**；`32 UE` 拥塞 P99 **`8.29 µs`** / Max **`195.82 µs`** · **`> 500 µs` 超时 = `0 / 12,240`**。
- **`DeepMLP_909p_NativeC99_PureKernel`（`7,376 B` 静态上下文、`0` 动态堆分配）**：`16 UE` P99 **`14.47 µs`** / Max **`188.39 µs`**；`32 UE` 拥塞 P99 **`24.31 µs`** / Max **`37.04 µs`** · **`> 500 µs` 超时 = `0 / 12,240`**。
