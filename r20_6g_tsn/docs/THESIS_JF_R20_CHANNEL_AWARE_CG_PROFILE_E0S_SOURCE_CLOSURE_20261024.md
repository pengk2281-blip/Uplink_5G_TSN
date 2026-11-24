# 信道感知CG profile候选：E0-S来源闭合复核

日期：2026-10-24  
判定：`PARTIAL_PASS_E0S_INF_AND_OPEN_EESM_SOURCES_FOUND__BLOCK_SRS_AGING_AND_PROFILE_COMPATIBILITY__NO_SIMULATION_NO_TRAINING`

## 1. 本轮回答的问题

上一轮只确认“动态MCS/TBS与起始时刻”是Rel-20/6GR支持、且不同于已停止时点重排的物理杠杆；数值研究仍被InF信道、链路到系统映射和上行信道观测三项来源缺口阻断。本轮只判断这些缺口是否存在公开、可复核且不依赖事后调参的闭合路径，不构造业务轨迹，也不检验算法收益。

## 2. 已找到且可以登记的来源

### 2.1 InF信道族：来源路径通过，实例参数尚未冻结

ETSI发布的3GPP TR 38.901 V19.1.0包含Indoor Factory（InF）场景及InF-SL、InF-DL、InF-SH、InF-DH和InF-HH等子场景，并给出工厂尺寸、杂波密度/高度、LOS概率、路径损耗和快衰落生成程序。按项目已经冻结的版本递回规则，Rel-20未替换该信道模型时可采用最新Rel-19规范作为6GR研究抽象的信道来源。

这只闭合“从哪里生成信道”，不自动选定某个有利子场景、移动速度、基站高度、UE分布或随机种子。后续必须在看业务终点前登记主InF子场景和有限敏感性集合。

### 2.2 链路到系统映射：公开EESM路径通过，项目兼容性尚未通过

CTTC 5G-LENA公开NR EESM误码模型及源代码。后继预检已把分支`5g-lena-v5.1.y`绑定到提交`cedceadda17392c90587fb9400eb9b1f8c236713`及源文件哈希。该模型依据每RB SINR、MCS、码块大小和HARQ历史计算有效SINR及TBLER，MCS表与TS 38.214关联，SINR—BLER曲线来自NR兼容链路级仿真。它比任意手写S形曲线或复用旧`p_data=0.75`更可审计，也允许固定MCS和目标TBLER链路自适应作为非学习对照。

但它不是Rel-20 InF测量真值，也不是本项目当前20字节小包、30 kHz、短PUSCH profile已经验证过的插件。进入业务E1前必须完成目标盲兼容性预检：

1. 使用Rel-19 TS 38.214 V19.2.0为每个候选`(MCS,n_PRB,n_symbols)`独立计算TBS、码块大小和CRC/分段；5G-LENA自身明确说明`NrAmc::CalculateTbSize`是连续、扣CRC且采用LTE式DMRS的近似，不能作为标准TBS交叉真值；
2. 核对所需MCS、码块大小、RB数、符号数与所选5G-LENA版本曲线的实际覆盖；允许且只允许复现绑定实现自身“最大不超过目标CBS、无下界时取最小曲线”的公开规则，必须报告实际曲线及差值，不允许越界静默外推或任意最近邻；
3. 以源代码级单元测试交叉核对标准TBS、5G-LENA码块分段和CBS映射，不混用两套TBS语义；
4. 预先冻结HARQ-CC/IR、首传目标TBLER及最大重传次数，分别报告固定MCS BLER和自适应吞吐，不能把应用层端到端可靠性当作单TB TBLER。

任一主profile缺少曲线覆盖，或只有一个非支配profile可用，候选停止或缩小主张，不用自拟曲线补洞。后继目标盲预检已得到65个兼容profile和64个结构非支配profile，但0个精确CBS命中；因此兼容性通过，曲线量化误差仍须作为适用边界和预注册敏感性保留。

### 2.3 上行观测语义：从“CQI报告”修正为“SRS导出的UL CSI”

本地Rel-20/6GR RAN1工作稿明确：网络侧UL CSI获取以SRS为基线，并把SRS开销、信道老化、现实信道估计及UL link adaptation列为评价因素；周期和非周期SRS均为基线候选。故本候选不再把下行式“UE即时CQI”作为默认上行观测。

在线控制器只能看到基站由已发生SRS形成的量化UL信道质量估计，以及其采样时刻/年龄；真实当前或未来SINR只供离线生成结果。ACK/NACK、已报告积压、期限、历史动作和可观察VQ保持可用。

Rel-20要求公司报告SRS周期、信道估计和非理想因素，却没有给出本场景唯一数值。Rel-19 TS 38.331允许配置周期/半持续/非周期SRS及离散周期和偏移，但“协议允许”不等于“本项目应选哪个值”。因此SRS周期、观测延迟、量化和老化误差仍是当前主要阻断项，不能用即时完美CSI代替。

## 3. 对原三个阻断项的更新

| 阻断项 | 本轮状态 | 仍缺什么 |
|---|---|---|
| InF信道过程 | 来源路径通过 | 主子场景、几何、速度和有限敏感性需前瞻冻结 |
| MCS—SINR—BLER映射 | 开放实现路径通过 | 小包profile覆盖、TBS/CBS一致性和版本绑定需技术预检 |
| CSI/CQI合同 | 语义修正、部分通过 | 冻结SRS周期、估计误差、量化、年龄和配置生效关系 |

因此不能把本来源复核单独升级为“E1就绪”。后继兼容性预检已证明动作集合存在多个技术可执行项，但具体InF场景与SRS老化观测合同仍未闭合，更没有证明自适应、VQ、学习或RL价值。

## 4. 下一步的最小充分实施

后继已执行一个**目标盲profile兼容性预检**，不生成业务到达、不计算及时率：

1. 固定版本：TR 38.901 V19.1.0、TS 38.214 V19.2.0及一个带精确提交/版本号的5G-LENA EESM Table 1实现；
2. 从现有20字节应用负载、30 kHz、20 MHz和固定总PRB-symbol账本出发生成有限profile，而不是先挑MCS或SINR正结果；
3. 输出每个profile的资源占用、TBS/CBS、EESM覆盖状态、允许的SRS年龄标签和点态支配关系；
4. 不读取Stage 1业务终点，也不选择InF随机种子；
5. 若至少两个非支配profile在来源允许的信道区间分别具有可靠性—容量取舍，再冻结SRS年龄的有限条件包络；否则在E0-S停止。

该步骤解决的是“新动作是否真实可执行且不是伪自由度”，不是寻找RL正结果。结果已通过，详见[兼容性预检v1](THESIS_JF_R20_CHANNEL_AWARE_PROFILE_COMPATIBILITY_PREFLIGHT_V1_20261024.md)。下一步仍须先闭合InF主/敏感性场景及SRS老化观测合同，之后才值得实现无训练E1，并先比较固定profile、目标TBLER/OLLA、同权限规则、VQ-DPP/MaxWeight和短MPC。

## 5. 结论

新候选没有因缺少任何公开链路模型而立即死亡，但也没有获得数值准入。最合理的推进是先完成profile兼容性与SRS老化合同，而不是直接建立完整InF仿真或训练RL。该顺序既保留Joint Flow→Rel-20/6GR→混合流→VQ引导RL主线，也把价值认证放在大规模实现之前。

## 6. 登记来源

- 3GPP TR 38.901 V19.1.0（ETSI发布）：`https://www.etsi.org/deliver/etsi_TR/138900_138999/138901/19.01.00_60/tr_138901v190100p.pdf`
- 3GPP TS 38.214 V19.2.0（ETSI发布）：`https://www.etsi.org/deliver/etsi_ts/138200_138299/138214/19.02.00_60/ts_138214v190200p.pdf`
- 3GPP TS 38.331 V19.1.0（ETSI发布）：`https://www.etsi.org/deliver/etsi_ts/138300_138399/138331/19.01.00_60/ts_138331v190100p.pdf`
- CTTC 5G-LENA NR EESM类与误码模型文档：`https://cttc-lena.gitlab.io/nr/html/classns3_1_1_nr_eesm_error_model.html`、`https://cttc-lena.gitlab.io/nr/html/group__error-models.html`
- CTTC 5G-LENA PHY说明与Table 1曲线源：`https://cttc-lena.gitlab.io/nr/manual/phy-layer.html`、`https://cttc-lena.gitlab.io/nr/html/nr-eesm-t1_8cc_source.html`

