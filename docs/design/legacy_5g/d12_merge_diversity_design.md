# D12/E5 方案 B：跨阶段 chase 合并分集 — 预注册设计（自包含）

> ⚠️ 当前指引（2026-09-10）：本设计的 chase-combining / GB 资格扩展两条修复经
> identity 全 PASS 但判词 **FAIL（结构性负结果）**，最终作为"遮挡鲁棒性负结果"
> 并入 `paper_manuscript_draft.md` v4.0 §VI-E（future work：资格口径/LLR 软合并）。
> 本文件保留预注册设计与判词过程，勿作为正向机制引用。

> 状态：设计稿 v0.2（2026-09-03）——smoke + α 敏感性已执行，判词 FAIL 收口（§8）。
> 登记：R164（实现+smoke）/ R165（α 敏感性+结构性判定），见 reproduction/assumptions.py。
> 关联：骨架 RC4/KQ3/E5（§4.2/§4.3/§5.3）、roadmap §5.2 D12、R154（遮挡悬崖）。
> 原则：**评估侧探针，不修改生产解码/调度代码；不改变任何既有论文语义**（同 R153-R163 纪律）。

## 1. 动机（为什么值得做）

- R154（已登记）：遮挡 3 dB 掉 ~21-23%，12 dB 掉 ~71-72%；关键信号是
  **"GB 增益比例保持但绝对可靠性崩塌"（GB 成功率 40→11%）**——结构（调度、
  重传机制）有效，缺的是**链路级分集**。
- 论文已有两次传输机会（GF 首传 K-repetition + GB 重传），但当前解码把每次
  副本**独立判 SINR**，失败即丢（`mcg_gf_noma_v3._process_gb_retransmission_shared`
  与 GF 侧 `_decode_ctu_assignments` 均为逐次 SINR ≥ γ_th 判定）。
- 机会：把 GF 首传副本与 GB 重传副本做**跨阶段 chase 软合并**，一次 3 dB 级
  分集增益即可把 12 dB 遮挡下的悬崖拉回可用区——不改调度语义（KQ3 的约束）。

## 2. 机制定义（第一阶仿真级原型）

Chase combining（文献标准语义）：同一编码包的多份接收副本按能量/MRC 合并后再
解码。在本仿真的功率域 SINR 阈值模型下，等效为**合并后的解码 SINR 重判**。

只在一个钩子处生效：**GB 重传副本单独判 SINR < γ_th 失败时**，若该 flow 存在
GF 首传副本且缓存功率可用，则计算合并 SINR 再判一次。GF 单次解码失败、且无 GB
资格的 flow 不在本原型范围（保持论文调度语义）。

两个候选合并模型（实现时二选一，选型判据见 §5）：

- **模型 A（相干功率叠加，保守）**：同一 RB 干扰环境近似不变，合并等效
  信号功率 = P_gf + P_gb（相干），干扰/噪声功率同 GB 判定时刻：
  `SINR_chase = (P_gf + P_gb) / (N + I_gb)`，`SINR_chase ≥ γ_th` 即解码成功。
  语义 ≈ 多副本 +3 dB 功率增益（12 dB 遮挡下把命中率拉回 ~6-9 dB 档）。
- **模型 B（非相干 MRC 近似，乐观）**：副本噪声独立，合并后
  `SINR_chase ≈ SINR_gf + SINR_gb`（线性域）；GF 副本 SINR 取该 flow 在 GF
  阶段的记录 SINR（未成功但已记录），失败副本仍贡献能量。

两者都**不改调度、不加重传次数、不动 N_CTU/N_GB 动作空间**；只改变"已有副本
是否被利用"。

## 3. 实现约束（探针边界）

- 单一事实来源仍为 tools/ 探针 + reproduction 模块；本原型为只读评估：
  - 复用 R154 遮挡设置（`archive/legacy_5g/tools/perturb_b_blockage.py` 的参数/注入方式）；
  - 复用 D8 模块的 build_mixed_sim/run_static_cell 或生产纯事件 sim 均可
    （E5 主场景用**纯事件生产场景**，隔离周期机制变量；机制×分集叠加留
    discussion）；
  - 输出列：`GB 成功率 / 总成功流 / GF 成功率` 在 遮挡 dB ∈ {0,3,6,9,12} ×
    带/不带 chase。
- 禁止：改 `reproduction/core/simulation_v4.py` / `reproduction/core/mcg_gf_noma_v3.py` / `reproduction/core/system_model_v3.py` 生产
  路径；禁止改 models；禁止覆盖生产 pkl/JSON。
- 若需在解码深处注入，用 monkey-patch/wrapper（探针内），并做 identity 校验：
  无遮挡 + chase 关闭时输出须与 R154 基线逐位一致。

## 4. 预注册判定（E5 判词）

- H1（有效性）：12 dB 遮挡、heavy 场景下，chase 开 vs 关的 **GB 成功率 ≥ 2×**
  （对齐 R154：40→11% 崩塌，2× 对应至少回到 ~22%+，仍在论文门内不越界）。
- H2（不越界）：0 dB（无遮挡）下 chase 开 vs 关的成功率变化 ≤ ±1pp
  （分集不应对已达标场景引入额外增益/失真——保持 verify 锚点不变）。
- H3（机制正交性）：chase 增益与 D7-B/机制修复可叠加（φ 混合场景下
  gb 增量 = 分集增益 + 机制增益，先只做单变量验证，叠加留给后续）。
- 主判词 = H1 ∧ H2；H3 为延伸观察（不阻塞）。

## 5. 待定项（实现前需敲定，本期只给倾向）

1. 合并模型 A vs B：倾向 A（保守、干扰口径与生产 SIC 判定一致；B 在干扰受限
   下可能高估，若 A 已过 H1 则不上 B）。
2. 副本缓存来源：GF 阶段失败 flow 的接收功率需在 GF→GB 之间携带
   （探针内自建 mapping，flow_id → P_gf）；需确认 GB 资格过滤（collision_only/
   R68e 口径）是否天然携带该信息——若不可得，回退到"仅用 GB 同 RB 内最强副本
   两跳"（明确记录为近似）。
3. 评估轨：先纯事件 static 轨（4 场景 × 5 dB 档 × chase 开关，~10-20 格 ×
   4s ≈ 几分钟）；通过后再考虑 heavy agent 轨（~1h）与 φ 混合叠加（后续）。

## 6. 产出与后续

- 代码：`archive/legacy_5g/tools/perturb_e5_chase_combining.py`（--smoke 先行）；
- 证据：`artifacts/legacy_5g/logs/perturb_E5_chase_combining.json`（identity 校验 + H1-H3 判词）；
- 登记：R164（实现+smoke）、R165（全量判词）——沿用 assumptions.py 风格；
- 论文位：骨架 §4.2 RC4 / 创新点 4 的支撑图 = "遮挡 dB → 成功率（带/不带
  chase）"，与 R154 崩塌图成对（motivation vs 修复）。

## 7. 不做清单（防止范围蔓延）

- 不追 SIC 误差传播/真实 LLR 软合并（两周内不可行，留 future work）；
- 不做每 φ 全矩阵 × 分集（成本高，先单变量）；
- 不改论文"一次 GB 重传"语义、不加重传次数；
- 不把分集并入 CMA-PPO 观测（保持主线干净）。
## 8. 实证结果（R164 smoke + R165 α 敏感性，2026-09-03）

- **基础设施 PASS**：identity 4/4 逐位（0dB + chase off ≡ R154 基线；hooked 实现 chase off
  亦与生产逐位一致——复制无漂移）；α-sweep 的 off 0dB 单元格同样逐位。
- **模型 A（α=1）**：heavy_beta 0dB GB 成功率 40.14%→55.31%（+15.2pp，rescue 782）；12dB
  10.73%→16.21%（ratio 1.51×）→ **H1 FAIL（<2×）/ H2 FAIL（>1pp）**。
- **α 单参数无解**：α=0.25 时 0dB 仍 +6.5pp（守 1pp 限需 α≲0.04，此时 12dB 无增益），
  α 增大单调抬高 12dB ratio（最高 1.51×）但 0dB 越界更严重——两目标冲突，无工作点。
- **结构性根因（R165 判定）**：生产 `gb_failure_filter="collision_only"`（R68e）下全部 GB 候选
  为碰撞失败 flow，"碰撞副本能量合并"是功率域模型外推——0dB 干扰受限区伪增益过大、12dB 下
  P_gf 同受遮挡压缩增益不足；且 12dB 崩塌主体实为 `gf_sinr_failed`（heavy_beta 3829 vs
  collision 9948 候选）无 GB 资格直接掉线，chase 合并不触达。
- **方向降级（同步 roadmap §5.2 / §6.1）**：E5 判词 FAIL 收口；chase 方向需改 GB 资格/合并口径
  （触碰调度语义，超出评估侧探针边界），价值降级。替代候选 = 负载自适应重传门控（SINR 失败入
  GB 资格 + 动态容量）。主线维持 D7-B 周期感知调度不变。
- **资格 A/B 闸门（R166，方向 A 试错）**：`gb_failure_filter` collision_only vs all × {0,12}dB ×
  4 场景。identity 4/4 逐位 PASS，但 12dB 恢复 0/4（light +4.7%/+7.1%，heavy −0.8%/−0.2%），
  0dB overreach 4/4（+2.3~+6.9%）→ **双 FAIL**。诊断：12dB 下 SINR 失败流本身弱（GB 单副本
  成功率 6-7.5%），无脑放行挤占 polling 容量并加重同 RB 干扰（attempted 大增、净成功不增）。
- **E5 系最终收口**：chase（R164/R165）与资格扩展（R166）两条遮挡鲁棒性修复路径均以预注册
  判词 FAIL 收口；margin-aware 选择性资格仅对 light 有效且绝对收益 <5-10%，不构成第二贡献。
  遮挡鲁棒性线转论文 discussion/future work；主线回归 D7-B 周期感知调度（roadmap D13-D14）。
