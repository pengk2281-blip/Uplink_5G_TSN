# Joint Flow迁移主线：信道感知CG可靠性—容量配置E0复核

日期：2026-10-24  
判定：`CONDITIONAL_PASS_E0_CHANNEL_AWARE_CG_PROFILE__BLOCK_LINK_ADAPTATION_AND_CSI_CONTRACT__NO_SIMULATION_NO_TRAINING`

## 1. 为什么当前Stage 1停止后不能继续修时点控制器

正式Stage 1已经在两个预注册容量单元中证明：在固定`G/Q`、固定MCS/TBS、固定`p_data=0.75`和固定数据机会总量下，只利用延迟聚合报告成功/失败、ACK/NACK及积压去重排CB和数据时点，两epoch短belief MPC、EWMA、Gamma-Poisson和来源相位静态均没有优于优化常量静态。这个结果关闭当前动作—观测合同；追加期限、次要估计器、条件单元或调参属于结果后找正号。

当前负结果没有检验一个不同且有来源的物理杠杆：在固定总PRB-symbol内，根据信道与服务债务联合选择数据CG的MCS、由资源和MCS推导的TBS，以及起始时刻。该动作可能改变同一资源的成功率与可承载数据量，而不只是重排固定成功概率的机会。

## 2. 来源资格与适用边界

本地冻结的Rel-20/6GR材料给出以下直接依据：

- `R2-2606038.txt`第177—190行和775—798行支持dynamic/configured grant、多CG、dynamic activation/deactivation，以及MCS、TBS和start time的动态资源调整；同时把higher resource efficiency列为研究目标。
- `official_38760-1-050_cl.txt`第1197—1208行要求报告固定MCS在衰落信道下的BLER，以及自适应MCS/rank的吞吐；还要求明确首传目标BLER、最大重传次数和rate-adaptation假设。
- 已登记Rel-19 TS 38.214可提供PUSCH MCS选择与TBS计算程序；它不提供本项目InF场景下的MCS—SINR—BLER曲线。
- Joint Flow原文第830—908、948—1003行确实逐subframe配置固定总CTU下的CG资源、起始时刻、重复和GB恢复，并使用碰撞/单例/空闲及成功/失败历史；但其第1398—1404行的24.02%来自GB增强框架相对未增强框架，不是PPO相对强规则的增益。第1455—1482行的学习比较主要是CMA-PPO对CMA-DDQN，不能替代本项目的强规则与短规划比较。

因此，本候选的资格来自6GR动态CG资源配置与链路自适应，而不是把Joint Flow的24.02%迁移成预期RL收益，也不恢复legacy GF-NOMA/SIC。

## 3. 最小候选合同

保持不变：

- Joint Flow的海量事件人口、Beta/Poisson到达与1/2/5 ms事件期限；
- Rel-20/6GR CB-PUSCH需求发现、失败后重新发起，以及当前完整消息—ACK—CQF终点；
- 2/4 ms周期确定性流、固定总PRB-symbol和一期配置提前量；
- 未报告事件人口、未来到达和未来信道结果不可见；
- 已停止的动态CB总量、当前时点重排Stage 1及legacy NOMA保持关闭。

候选动作不是自由组合参数，而是从来源闭合后得到的有限数据CG profile集合中，为周期池和已报告事件/恢复池选择下一epoch的profile向量。每个profile由`(MCS, PRB数, 符号数, 起始时刻)`决定，TBS必须按同一版本TS 38.214推导；所有动作保持相同总PRB-symbol、相同CB发现合同和相同信令提前量。窗内仍用共同因果EDF/MaxWeight规则，不把RL重新放回逐包排序。

候选公开观测只允许：有明确时序和误差合同的CSI/CQI或其统计、ACK/NACK、已报告积压与期限、周期日历、过去动作，以及逐类及时服务VQ。VQ只能基于可观察的周期到达和已登记/已报告事件需求更新，不能使用真实未报告事件人口。

## 4. 当前三个阻断项

1. **信道过程未闭合。** 来源登记中没有可执行的TR 38.901 InF几何、路径损耗、遮挡、时变相关性与UE异质性组合；不能只给固定`p_data`换名字。
2. **链路到系统映射未闭合。** Rel-19 MCS/TBS表给出调制、编码率和TBS计算，但没有本场景每个profile的BLER曲线。Rel-20工作稿明确要求报告曲线和适配假设，不能用应用层`1-10^-5`目标或旧`p=0.1/0.75`代替。
3. **CSI信息合同未闭合。** 尚未登记CSI/CQI测量对象、量化、报告时延、过时误差和配置生效关系。给策略即时真实SINR会形成特权信息。

在三项闭合前，不得实现环境、构造有利的Markov信道、运行profile相图或训练RL。

## 5. 价值认证顺序

来源合同闭合后，仍先做无训练的最小E1，而不是直接PPO：

1. 对profile做资源合法性、TBS一致性与点态支配筛选；若只剩一个profile，候选停止。
2. 用可达的信道—积压—债务状态证明至少两个profile分别最优，并验证差异传播到完整ACK—CQF端点；若差异只存在于不可观测真值，候选停止。
3. 比较固定鲁棒profile、标准式CQI/BLER目标或OLLA阈值、同信息负载/信道估计规则、VQ-DPP/MaxWeight与短MPC。小实例DP只作上界。
4. 只有联合方法留下预登记的业务性能、模型依赖、在线求解成本、非平稳适应或跨场景泛化位置，才允许VQ引导学习小试。若主要位置不是业务性能领先，必须事前冻结非劣界和成本口径。
5. 学习阶段至少保留无VQ learner、VQ引导learner、最强非学习方法及同权限BC。RL不要求击败全部对照，但不得被同权限、相近完整成本的方法在全部登记维度直接支配。

## 6. 当前决策

该候选相对当前Stage 1有真实且来源支持的不同因果杠杆，满足新E0的方向资格；但数值研究资格尚未通过。当前唯一下一步是闭合“信道—MCS/TBS—BLER—CSI时序”来源合同，并给出有限profile生成规则与停止条件。若无法取得可复核曲线或建立透明、前瞻冻结的模型研究坐标，本候选在E0-S停止，不以任意BLER表继续。

机器可读状态见`r20_6g_tsn/configs/jf_r20_channel_aware_cg_profile_e0_v1.json`。

## 7. 后继E0-S更新

后继来源复核已经找到TR 38.901 V19.1.0 InF信道族和CTTC 5G-LENA NR EESM这一公开链路抽象路径，并把上行观测从含混的“CSI/CQI”修正为基站由既往SRS获得的、带年龄标签的UL CSI。来源缺口因此缩小，但小包profile与EESM曲线的兼容性、SRS周期/估计误差/老化合同仍未闭合，数值E1继续关闭。详见[后继E0-S来源闭合复核](THESIS_JF_R20_CHANNEL_AWARE_CG_PROFILE_E0S_SOURCE_CLOSURE_20261024.md)。
