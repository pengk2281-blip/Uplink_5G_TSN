# C1：静态债务规则与联合机会控制的严格分离

2026-10-04；G1～G7=true、G8=false，无训练。继承`STAGE8C2_MATHEMATICAL_REVIEW.md`，新结论依据是本轮新增反例及独立整数事件回放。原方案与收据未回写。

## 1. 先修正“经典方法遗漏什么”的假设

[Hou/Kumar arXiv0908.0362v1](https://arxiv.org/html/0908.0362v1) §III已经以DATA+ACK组成slot、失败可在frame内继续尝试，并用所有用户子集的idle/resource条件判断可行性。其WT/time-based debt在指定frame/共同deadline/信道假设下有证明。**不是所有debt policy都假设服务立即确定兑现，也不能声称它们忽略反馈重传。**

[Fountoulakis et al. arXiv2109.04784v2](https://arxiv.org/html/2109.04784v2) Eq.(13)、§IV～V已使用债务加权有限frame MDP/DP。把当前deadline、attempt、ready、gate状态纳入转移后，有限时域drift也可以解决下面反例。

[Hamdaoui/Ramanathan DBP](https://minds.wisc.edu/bitstreams/15f52431-4cc7-4aa7-b397-070618182973/download)按距(m,k)-firm失败状态的距离排序，并以deadline处理同优先级。**DBP≠Largest-debt-first**；本文分别给出其规则如何选A，不混为一种算法。本文共同目标是有限窗口债务加权按期服务，而非声称推翻DBP对其原始dynamic-failure目标的结论。

## 2. 状态与区域必须有条件信息

用完整可观测状态`ξ_t`包含当前已生成包、deadline、attempt/ready、已报告反馈、当前CQF状态（仅在合法接口可见时）、剩余固定资源窗口。只对当前已知包推演，无未来arrival/真实TB序列。

\[
\mathcal S_t(\xi_t)=\operatorname{conv}\{\mathbb E_\pi[\mathbf X\mid\xi_t]\},\quad
\xi_{t+1}=G(\xi_t,a_t,o_{t+1}),\quad
\mathcal S_{t+1}=\mathcal S(\xi_{t+1}).
\]

`o`必须已经反馈。**仅有投影后的期望服务集合S不足以恢复队列/ready/报告时间，不能无条件写封闭F(S,a,feedback)**。需要状态化的条件区域/策略树。先服务会消耗一个机会；失败还改变retry ready；成功使包退出；CQF门控把相同radio时刻映射到不同可交付时刻。概率模型不是未来结果oracle。

## 3. 三流严格反例，所有输入可复核

沿用冻结30.72MHz整数时基、p=0.1、max2attempts、容量350bits、CQF3840ticks，无background。三个20B当前包均generation0、ready7124，共享同一资源。研究反例的deadline可以不同；没有改正式1ms profile。

| 项目 | A | B | C |
|---|---:|---:|---:|
| Deadline ticks | 61440 | 56400 | 56400 |
| 当前raw Z | 2.2 | 2 | 2 |
| 共同尺度权重Z/2 | 1.1 | 1 | 1 |
| 单包H_now/H_skip | 2/2 | 2/2 | 2/2 |
| DBP(1,3)最近历史，S按期 | SFF | FSF | FSF |
| 距失败状态 | 1 | 2 | 2 |

完整可实现债务历史：A `FSSSSSFF`，B/C `FSSSSSSFSF`，ε=.1、Z初值0，得到2.2/2/2；不是相互冲突的虚构Z与DBP历史。所有流同除2只缩放共同目标，不改变argmax。

四个UL start：7688、20856、38408、51576；各2192ticks。经decode/forward/CQF交付：19200、30720、49920、61440。

B/C的56400不是性能搜索值：它正好是最后机会的radio+decode+forward完成/入CQF时间，最终CQF交付61440已经失期。因此它们共享的最后有效UL是38408；A仍可用51576。当前跳过任意单包，都还独立保留两attempt，但不能把三包的机会独立兑现。

### 共同目标与精确值

最大化 `E[1.1 X_A+X_B+X_C]`。强制首动作以后，**后续均允许使用最优、反馈因果策略**，不是用差续策略制造反例：

| 首动作 | 最优条件续策略价值 |
|---|---:|
| idle | 2.79000 |
| A（LDF/上述DBP选择） | 2.88900 |
| B或C（exact DP选择） | 3.04119 |

严格首动作差`15219/100000=0.15219`。全程LDF价值2.79900；DP求解725个memo状态。若以raw Z计分，所有表值和差同乘2。

因此**静态LDF、该DBP规则和单包H的局部判断不足以优化这个共同联合窗口目标**。B/C先得到服务或retry，A可以利用后段机会；A优先会削弱两个紧deadline流联合处理随机失败的空间。

## 4. 原因消融，避免过度归因

仅数学诊断，生产配置不改：

| 移除因素 | A/B/C强制首动作最优价值 | 严格差是否保留 |
|---|---|---|
| 无retry（最多1attempt） | 均2.79 | 否 |
| 无随机失败p=0 | 均3.10 | 否 |
| 无CQF，forward完成即交付 | 均3.04290 | 否 |
| feedback delay设0，其余不变 | 原2.889/3.04119/3.04119 | 是 |

**差来自随机retry、共享有限机会和CQF截止切分的联合路径。** 本例已经能在下一决策前收到反馈，故不能说ACK时延本身造成分离；更紧日历需要belief/pending-state DP，本简化solver会拒绝未观察feedback状态，不能偷看。

## 5. 独立内核交叉验证

`research/stage8c_contract/kernel_crosscheck.py`离线枚举三包各2个iid outcome的完整64样本空间，分别强制四种首动作，共**256个确定性G4回放、260项检查**。test-only DP scheduler只读public Context/current candidates/已经反馈的历史，完整outcome序列只在evaluator内部。

四种精确加权期望与独立公式**差均0**；全生成分母3、CQF overflow0。旧G4/G5文件、trace、PPO与checkpoint未改。数学脚本35项检查另计，不能把这些检查数冒充全量单元测试重跑。

## 6. idle：证据不能跨层升级

原Stage8B最新`intervention_review.json`中742次主动idle，固定实际trace+冻结NEW续策略比较：59次actual idle交付更好、137次替代发送更好、546次相同；它明确声明**没有证明全局最优idle必要性**。

`joint_idle_capacity_review.json`有212次名义共同容量损失、530次不损失。交叉表同时有“损失名义容量但实现结果idle较好”的56例；可达容量上界与样本续策略结果不是同一对象。

本轮在上述共同窗口，以A权重0.5/1/1.1/2进行预定有限精确控制检查，均有非idle首动作至少不差于最优idle续策略；主反例idle2.79严格较差。**不据此删除idle、不宣称所有状态idle都被支配**。旧有利idle可以来自冻结续策略和实际随机路径，不能直接当作“等待本身有普遍联合option value”的证明。

## 7. 控制缺口与新颖性分级

已验证：局部debt/risk排序可能漏掉**同H但不同共同机会价值**；本轮补强了以前只有区域存在的证据。

未验证：新的控制理论、优于完整finite-horizon drift的机制、可扩展低复杂度近似、跨业务长期性能、必须使用RL。

机会感知控制的下一合理任务是：以经典frame-drift DP作为**强baseline**，考察是否存在带误差界/复杂度收益的结构化近似；不能把本DP重命名为原创VQ。当前三流725memo状态只是一个小规模实例，不能单凭它认证RL必要性。

**C1最接近后续控制原型，但本轮不准入新的主创新算法/8C-3。** 已满足对静态规则的严格差异；仍未闭合与已有有限MDP控制的新增区别及最邻近全文。保持数学研究优先，不训练。
