# 依据的正式题录 + 参数化判据的代入示例 · 2026-09-15

> 承接上一轮的两项待办：**① 四条依据的正式题录**；**② 参数化判据的具体示例**。
> 全部按开题口径（拟开展），不引用未完成结论。

---

# 第一部分 · 四条依据的正式题录

## 1.1 升级说明：① 与 ② 已从"会议文件"升到**规范 ASN.1**

上一轮 ① 的依据是 RAN1 会议文件（Feature group 11-9）。本轮在 **TS 38.331 的 ASN.1** 里找到直接锚点：

```
BWP-UplinkDedicated ::= SEQUENCE {
    ...
    configuredGrantConfigToAddModList-r16    ConfiguredGrantConfigToAddModList-r16   OPTIONAL,
    configuredGrantConfigToReleaseList-r16   ConfiguredGrantConfigToReleaseList-r16  OPTIONAL,
    ... }

ConfiguredGrantConfigToAddModList-r16 ::=
    SEQUENCE (SIZE (1..maxNrofConfiguredGrantConfig-r16)) OF ConfiguredGrantConfig
```

→ **"一个 BWP 内最多 12 个配置授权"这件事，在规范里就是列表尺寸 `maxNrofConfiguredGrantConfig-r16`。**
以规范为中心的表述比引会议文件稳得多。

同理，② 的"周期固定"在规范里也有直接对应：

```
ConfiguredGrantConfig ::= SEQUENCE {
    ...
    repK        ENUMERATED {n1, n2, n4, n8},
    periodicity ENUMERATED {sym2, sym7, sym1x14, ..., sym5120x14},
    ...
    rrc-ConfiguredUplinkGrant SEQUENCE {
        timeDomainOffset   INTEGER (0..5119),
        timeDomainAllocation INTEGER (0..15),
        ... } OPTIONAL }
```

→ **周期是配置期从闭集枚举里选定的固定值**；**逐流偏移 `timeDomainOffset` 是 RRC 里的静态量**。
—— 这同时**印证了对立面的质疑**（CG 确实能配 offset），也**说明了它的代价**（静态、配置期选定）。

> ⚠️ **定稿前需再确认一处**：`maxNrofConfiguredGrantConfig-r16 INTEGER ::= 12` 的**赋值那一行**，
> 我在镜像站与会议文件中均见"12"，**但未直接读到规范里该常量赋值为 12 的原文行**。
> **数值 12 由两处独立来源确认**（3GPP RAN1 会议文件 + Qualcomm 专利），**表达式的列表尺寸形式已见原文**。
> 定稿前请从 TS 38.331 正文取一次该行。

## 1.2 正式题录（可直接进参考文献表）

### 【A】架构依据（§2.1 跨域局部性）

1. **3GPP**, "System architecture for the 5G System (5GS)," *3GPP TS 23.501*, Release 16.
   —— 其中规定 5GS 作为 TSN 网桥的系统架构与端到端透明性原则；
   以及网桥端口管理信息与网桥管理信息的范围。
   （与 TSN 之间的管理程序见下两条。）
2. **ETSI**, "5G; 5G System (5GS); Device-Side TSN Translator (DS-TT) to Network-Side TSN Translator (NW-TT) protocol aspects; Stage 3," *ETSI TS 124 535*, V16.1.0, Jul. 2020. （= 3GPP TS 24.535）
   —— 原文："…in order to interface with a TSN network **while achieving transparency**"。
3. **ETSI**, "5G; 5G System (5GS); TSN Application Function (TSN AF) to DS-TT and NW-TT; Stage 3," *ETSI TS 124 519*, V16.9.0. （= 3GPP TS 24.519）
   —— 规定 TSN-AF 与 CNC 交互的**网桥信息只有两类**：端口管理信息（DS-TT/NW-TT 的以太端口）＋ 网桥管理信息（NW-TT）。

### 【B】不可扩展性依据（§2.2 空口局部性）

4. **3GPP**, "NR; Radio Resource Control (RRC); Protocol specification," *3GPP TS 38.331*, Release 16.
   （可引 ETSI 转置版：*ETSI TS 138 331*）
   —— `BWP-UplinkDedicated` 中 `ConfiguredGrantConfigToAddModList-r16 ::= SEQUENCE (SIZE (1..maxNrofConfiguredGrantConfig-r16))`；
   `ConfiguredGrantConfig` 中 `periodicity ENUMERATED {...}`（配置期选定的固定周期）与
   `rrc-ConfiguredUplinkGrant` 中 `timeDomainOffset INTEGER (0..5119)`（静态逐流偏移）。
   → **支撑：逐流配置在标准层面有数量上限，且周期为配置期固定值。**

5. **3GPP TSG RAN WG1 Meeting #100bis-e**, agenda item 7.2.11.5, "Summary on Email discussion
   [100b-e-NR-UEFeatures-URLLC/IIoT-03]," e-Meeting, Apr. 2020.
   —— Feature group **11-9**："Supports up to **12** configured/active configured grant
   configurations in a BWP of a serving cell"；会中 Ericsson 陈述：
   *"RAN1 has agreed that the maximum number of UL CG configurations per BWP of a serving cell is 12."*
6. **M. Gerami and B. Singh**, "Configured Grant for Ultra-Reliable and Low-Latency Communications:
   Standardization and Beyond," ***IEEE Communications Standards Magazine*, vol. 6, no. 4,
   pp. 40–47, Dec. 2022.** DOI: **10.1109/MCOMSTD.0001.2000076** （arXiv:2210.08940）
   —— 原文：*"if the traffic is semi-deterministic, the current standardized configured grant
   allocation **is not equipped to emulate the traffic as the configured grant's period is
   pre-configured and fixed**."* 作者单位：**Ericsson Research**。
   （该期由 Glenn Parsons 等客座主编，主题即 **Time-Sensitive Networking**。）
7. **Qualcomm Inc.**, "Discontinuous Reception by Base Station for Energy Saving,"
   *WO 2023/212511 A1*, 2023.
   —— 原文：*"The maximum number of configured grant configurations for each BWP is currently
   **12**, although this maximum may be subject to change."*（第三方独立佐证）
8. **中国联通研究院 等**, 《中国联通 5G-TSN 技术发展白皮书》, 2024 上海 MWC（2024 年 6 月）。
   —— 原文要点：5G-TSN 产业"尚处于发展初期……**客户侧业务配置导入困难，目前难以齐套规模部署**"。
9. **J. F. Bello and W. Steiner**, "A Perspective on IEEE Time-Sensitive Networking for Industrial
   Communication and Automation Systems," *Proceedings of the IEEE*, vol. 107, no. 6, pp. 1094–1120,
   Jun. 2019. DOI: **10.1109/JPROC.2019.2905693**
   —— TAS/GCL 类方法"计算复杂度高、可扩展性受限"、"大规模调度下 GCL 计算负担日益加重"的原始依据。
   （本轮经第三方综述 *J. Network and Computer Applications*, vol. 251, 2026, DOI
   **10.1016/j.jnca.2026.104488** 转引；**建议引用时以 Bello & Steiner 原文为主**。）

---

# 第二部分 · 参数化判据：一个可代入的示例

## 2.1 判据的形式（拟）

设四个量：

| 符号 | 含义 | 各系统的对应物 |
|---|---|---|
| `n_ctu` | **每帧的竞争单元（可发送时隙）数** | 帧结构的时隙总数 |
| `K` | **相位桶数**（一个周期流在一个帧内可落的位置数） | 配置授权类型数 / 相位可选位置数 |
| `Λ` | **每帧的周期业务到达总数** | 需先把各自的周期与设备数换算成"每帧到达" |
| `K_max` | **重传上限** | 最大重复次数 |
| `thr` | **解码/碰撞判定阈值** | SINR 门限 |

定义**归一化的每槽到达**

```
        Λ            每帧到达总数
μ = ─────────  = ────────────────────────
      K · n_ctu     相位桶数 × 竞争单元数
```

**拟给出的判据**：

```
若  μ > μ*(K_max, thr)   ⟹  该工作点会发生塌陷（且是结构性的，靠调参消不掉）
若  μ ≤ μ*(K_max, thr)   ⟹  不在塌陷域内
```

**等价的安全到达量：**

```
Λ_safe = μ*(K_max, thr) · K · n_ctu
```
（跨系统引用时建议用**每槽形式** `(Λ/K)_safe = μ*(K_max, thr) · n_ctu`，
因为"每槽到达数"与"竞争单元数"在同类系统里都是物理量，而 `Λ`、`K` 带有各自帧约定的痕迹。）

## 2.2 为什么这算"可迁移"

判据里**只出现四个量**：每槽到达数、竞争单元数、重传上限、解码阈值。
**不出现**：帧长度、周期集合、设备总数、类数、具体协议细节。
→ 因此**帧约定不同的系统可以代入自测**，不需要与本课题的参数一致。

**判据的适用前提（必须一并声明）**：
**"对齐时间栅格 + 周期到达 + 共享竞争池 + 有限重传"**——凡是满足这四条的同类系统，判据即可代入。

## 2.3 代入示例（示意，用于说明代入过程；`μ*` 取值待本课题推导）

> 下表中 `μ* = 0.20` 为**示意值**，仅用于演示代入步骤与量纲一致性；
> **`μ*` 与 `(K_max, thr)` 的真实关系由本课题在 R2 中推导。**

| 系统 | `n_ctu`（每帧竞争单元） | `K`（相位桶） | `Λ`（每帧到达） | **μ = Λ/(K·n_ctu)** | 相对示意 `μ*=0.20` |
|---|---|---|---|---|---|
| **S1 本文主场景** | 16 | 4 | 49.7 | **0.776** | **超 3.9 倍 → 预期塌陷** |
| **S2 帧更长、桶更多** | 32 | 8 | 99.4 | **0.388** | 超 1.9 倍 → 预期塌陷 |
| **S3 同到达量，相位桶加倍** | 16 | 8 | 49.7 | **0.388** | 超 1.9 倍 → 预期塌陷 |
| **S4 负载减半** | 16 | 4 | 24.9 | **0.388** | 超 1.9 倍 → 预期塌陷 |
| **S5 负载再降（跨过阈值）** | 16 | 4 | 12.4 | **0.194** | **低于 0.20 → 预期不塌陷** |

**这张表要说明的三件事**：

1. **量纲可比**：S1 与 S2 的帧约定完全不同（16×4 vs 32×8），但都落进同一个 `μ` 里比较；
2. **判据能定位边界**：S5 与 S4 只差负载一倍，一个在塌陷域外、一个在内——
   **边界是 `Λ` 的一个具体值，可以算出来**（S5 的 `Λ_safe = 0.20×4×16 = 12.8`）；
3. **结论可被他人证伪**：任何人在自己的系统里数出 `n_ctu`、`K`、`Λ`，
   代入算一次即可判断本课题的预测对不对——**不需要本课题测过他的系统**。

## 2.4 他人如何使用（三步，拟写进论文）

```
第 1 步  数出你系统的“每帧竞争单元数 n_ctu”与“相位桶数 K”
第 2 步  把周期业务换算成“每帧到达总数 Λ”
         （若你的约定不是按帧，按你的帧长换算即可）
第 3 步  计算 μ = Λ/(K·n_ctu)，与 μ* 比较
         超了 ⟹ 你的塌陷是结构性的；没超 ⟹ 不在塌陷域内
```

**为什么这三步有分量**：它把"本课题的结论"从**只能在本课题的实验里成立**，
变成**在别人手里也能被检验**——**判据可代入，才算真迁移**；
反过来，**别人代入后如果得到相反结果，本课题的判据就是错的**（可证伪）。

## 2.5 需要一并声明的边界（避免把判据说大）

| 边界 | 说明 |
|---|---|
| **判据只判断"是否落入塌陷域"** | 不给出塌陷的**程度**；程度需要另一条刻画 |
| **`μ*` 依赖 `(K_max, thr)`** | 换重传上限或解码阈值，`μ*` 会变——所以 `μ*` 不能被当成普适常数 |
| **前提四条件不满足时不适用** | 例如无对齐时间栅格、或重传无上限的系统，判据不适用 |
| **`μ*` 的推导是本课题的工作** | 开题阶段只承诺**判据的形式**与**代入方法**，不承诺数值 |
