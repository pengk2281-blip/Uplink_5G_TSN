# `v7 CERT16` 主盲测基准与 `v7.1..v7.3.1` 完整证据链：跨平台独立复现与只读审计指南

## 1. 数据集物理隔离与不可变锁链（`291/291` SHA-256 锁，零切片膨胀）

1. **`CERT16 [2768..2831]`（`v7`，19 锁 — 唯一主盲测确认基准）**：单次盲测，永久冻结（`allow_cert=False` 在全部后续模块强制生效）。
2. **`DEV_HELD64 [1200..1263]`（`v7.1`，14 锁）**：独立参数化 6 子带 EESM + LDPC BG2 码块分段模型移位复现切片。
3. **`HELD_CONF64 [1300..1363]`（`v7.2`，19 锁）**：零回退 VQ 首轮历史确认切片。
4. **`CONF_CLEAN64 [1400..1463]`（`v7.3` 19 锁 + `v7.3.1` 12 锁 — **零新切片打开**）**：`v7.3` 完成 10 种子双层 `LGQP_QMIX_2Tier`、10 种子 `Becker2025_HybridCG` 与 `225p/909p` C99 内核；`v7.3.1` 在**不新开任何评估切片、不触碰全部 `279/279` 历史锁、且通过 `TRAIN [0..3]` 锁前冒烟确保协议锁定后 `0` 代码修改**的前提下（[`PROTOCOL_V7_3_1_POSTCLOSURE_PATCH.md`](r20_6g_tsn/artifacts/v7_3_1_postclosure_patch_20261205/PROTOCOL_V7_3_1_POSTCLOSURE_PATCH.md)），闭合非空操作 `LGQP_QMIX_2Tier_FullOARCShell`、`2x` 预算（`1,920` 轮/种子）QMIX 收敛曲线以及修复 C++17 `cpp_16ue_bler20_imp`（`79.69%` vs Python `79.84%`）。

## 2. 环境依赖与一键跨平台（Windows + Linux）洁净室源码编译 + 仿真复现

- **Python 环境**：纯 Python 3.10+ 标准库（Windows `3.12.10` / Linux `gpu3` `3.12.16`，零第三方 pip 依赖）。
- **原生编译器**：ISO C99 与 C++17 编译器（Windows 自动使用 `winlibs/mingw64/bin/{gcc,g++}.exe`；Linux 自动使用系统 `gcc`/`g++`，参数 `-O3 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror`）。

```powershell
# 1) 只读校验全部五代锁定包（279 历史锁 + 12 v7.3.1 锁 = 291/291 SHA-256 锁）
python tools/audit_v7_cert16.py
python tools/audit_v7_1_maintrack.py
python tools/audit_v7_2_final.py
python tools/audit_v7_3_final.py
python tools/audit_v7_3_1_final.py

# 2) 端到端洁净室从源码编译 + 鲜活回合仿真复现校验
#    （隔离临时目录剔除全部预编译 .dll/.so/.exe/ELF 与 v4..v6 缓存，从源码编译 C99 与 C++17 v7.3/v7.3.1，
#     核验 11 臂 --verify-parity 0/528 失配，鲜活重跑 Python FullOARCShell + 64 回合 C++17 nom & bler20_imp 断言 0.00000 偏差）
python tools/verify_cleanroom_v7_3_1.py

# 3) 运行 v7..v7.3.1 全部 26 项核心单元测试
python -m unittest r20_6g_tsn/tests/test_v7_audit_closure.py r20_6g_tsn/tests/test_v7_1_maintrack_closure.py r20_6g_tsn/tests/test_v7_2_final_closure.py r20_6g_tsn/tests/test_v7_3_surgical_closure.py r20_6g_tsn/tests/test_v7_3_1_postclosure_patch.py -v

# 4) 重新生成 CERT16 主基准锚定图表与单切片总表
python tools/generate_v7_3_1_final_figures.py
python tools/generate_v7_3_maintrack_figures.py
```

## 3. 从零复现 `v7.3.1` 收敛训练、锁前冒烟与单次评测（可选，零 `CERT16` 访问）

```powershell
# 1) 在 TRAIN [0..911] 上复现 10 种子 2x 预算（1,776 训练 + 144 完整 5s 验证 = 1,920 轮/种子）QMIX 收敛曲线
python -m r20_6g_tsn.std_rl.v7_3_1_qmix_convergence_and_study --train-qmix-2x --workers 10

# 2) 先在 TRAIN [0..3] 执行锁前冒烟，再锁定协议，最后单次执行 Suite J（0 锁后代码修改）
python -m r20_6g_tsn.std_rl.v7_3_1_qmix_convergence_and_study --dry-run-smoke --workers 24
python -m r20_6g_tsn.std_rl.v7_3_1_qmix_convergence_and_study --freeze-protocol
python -m r20_6g_tsn.std_rl.v7_3_1_qmix_convergence_and_study --execute-all --workers 48
```

## 4. 统一原生 ISO C99 内核（`225p` & `909p`）经验时延分账（`12,240` 批次 / 规模，`500 µs` 槽位预算）

> **边界声明**：以下数据为被测通用 OS/CPU 平台上的实测经验执行耗时，配合零堆分配静态内存与解析最坏浮点操作上界（`225p`: `16 UE = 11,880 ops` / `32 UE = 31,928 ops`；`909p`: `16 UE = 28,228 ops` / `32 UE = 74,744 ops`），不冒充形式化 RTOS/硬件静态 WCET 认证。

- **`OARCv5_225p_NativeC99_PureKernel`（`1,888 B` 静态上下文、`0` 动态堆分配）**：`16 UE` P99 **`4.76 µs`** / Max **`8.25 µs`**；`32 UE` 拥塞 P99 **`8.29 µs`** / Max **`195.82 µs`** · **`> 500 µs` 超时 = `0 / 12,240`**。
- **`DeepMLP_909p_NativeC99_PureKernel`（`7,376 B` 静态上下文、`0` 动态堆分配）**：`16 UE` P99 **`14.47 µs`** / Max **`188.39 µs`**；`32 UE` 拥塞 P99 **`24.31 µs`** / Max **`37.04 µs`** · **`> 500 µs` 超时 = `0 / 12,240`**。
