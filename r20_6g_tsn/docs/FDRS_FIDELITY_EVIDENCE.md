# FDRS忠实性证据包：矩阵语义与训练时钟

日期：2026-10-01。范围：阶段5语义认证；不进入阶段6，不调整G5门槛。

**结论B：公开定义的部分组件可以验证，作者完整实现不能唯一确定。** 当前标签为 `paper-level reimplementation / conditional unresolved semantics`；不是 verified reproduction。这里的 paper-consistent 只限定于已核对组件及明确列出的解释，不能理解为整套实现同时满足相互冲突的全部原文。G5保持false。

## 1. 核查入口与冻结

先保存当前231个文件的字节副本、大小、SHA256至 `artifacts/stage5/fidelity_semantics/entry/`；其中35个现有算法、adapter、训练文件保持原字节。训练config、初始/best/last权重、日志、dataset、fidelity、G5、来源登记、测试日志均包含在冻结清单中。入口为207项测试通过。

Python副本存储为 `.py.frozen`，避免被既有递归AST检查当作运行代码；存储路径在manifest登记，内容SHA未变。未修改原算法、矩阵解释、reward、训练contract、权重、G1～G4来源/凭证、原10源码。本轮不重训，不用性能选择解释。

证据位置：

- `verification/fdrs_semantics.py`：独立标准库公式计算，不调用G4或神经策略。
- `artifacts/stage5/fidelity_semantics/semantic_calculations.json`：矩阵原始示意重建、五个结算反例、精确有理数回报/TD值、冻结检查。
- `current_reward_counterexample.json`：实际冻结checkpoint的首个训练episode回放，核对当前回填时点。
- `source_ledger.json`：原文定位、检索查询、访问限制及相关材料适用边界。
- `fidelity_review.json`：专门认证结果。数值证据通过与忠实性通过分开。

## 2. 全文局部语义取证

核读FDRS PDF全部6页的文本；关键p2–6逐页图像复核，另放大Fig1矩阵。印刷页为1797–1802；本表页码均是PDF页码。权威原件SHA为 `049c85d087f07897a2acd86d67cae0776a707925ce56e01431f05dd9357b29fc`。扫描文字丢失上下标时以页面图像为准。原 source_manifest 将Algorithm1定位到p4不准确，正确为p5；这里只追加纠正，不改保护来源文件。

### 2.1 两种解释的精确定义

- **FDRS-A：printed-operator interpretation A**。行向量右乘印刷的上移位矩阵T，更新 `[a,b,c,d] → [0,a,b,c]`。
- **FDRS-B：tau-plus-m-window interpretation B**。m代表绝对槽 `τ+m`，推进原点时固定绝对预约时刻，更新 `[a,b,c,d] → [b,c,d,0]`。

如果采用用户建议的“paper-consistent interpretation A/B”名称，必须同时注明：A与**公式片段**相容，B与**文字窗口定义**相容；没有证明任何一套与相互冲突的整篇定义全部相容。不能把二者视为已经严格包围作者真实实现的完整空间；作者还可能采用不同槽原点、转置存储或边界处理。

### 2.2 矩阵证据表

| 证据位置 | 支持A | 支持B | 两者都可 | 无法判断 | 原文依据与范围 |
|---|---|---|---|---|---|
| p3 Eq3印刷 `Q_previous T` 与上移位T | 是 | 否 | 否 | 否 | 对E×M矩阵右乘，直接乘法给出右移；无转置记号 |
| p3 Eq3前 `q(e,m)` 对应 `τ+m` | 否 | 是 | 否 | 否 | 固定绝对预约，原点推进使列索引减1 |
| p3 Eq3后窗口前移描述 | 否，若坚持同一τ+m索引 | 是 | 否 | 否 | 与文字未来窗口同向；不能据此断言作者运行代码已修印刷公式 |
| p3 CQF上一槽接收、当前槽发送 | 否，若列代表未来绝对槽 | 是 | 否 | 槽起点仍未定 | 老预约应变近，不应变远；receiving与sending相差一槽 |
| p2 offset定义及Δ=0立即注入 | 否 | 否 | 是 | 更新方向未给 | 限定注入时刻，不能唯一决定Q列的接收/发送原点 |
| p3 Ω定义sending queue，Q定义receiving queue | 否 | 否 | 否 | 是 | 两个资源定义之间缺明确换算；Δ或Δ+1需区分 |
| p2 Fig1、p4 Fig2数值矩阵 | 否 | 否 | 静态初始化均可 | 动态方向未知 | 同一个4×4快照，没有前后τ标签 |
| p5 Algorithm1 line5 | 否 | 否 | 是 | 是 | 引用Eq3，没有展开元素搬移或槽原点 |
| p4 Eq6 observation/global state | 否 | 否 | 是 | 是 | 使用Q，不提供更新方向 |
| p4 Eq8容量违规奖励 | 否 | 否 | 是 | 是 | Q越界会受罚，没有带时间索引的数值轨迹可反推方向 |
| p5–6实验和Fig3 | 否 | 否 | 是 | 是 | 聚合曲线不是动作/占用日志；不可用表现优劣判作者实现 |

### 2.3 原论文示意重建

Fig1/Fig2的矩阵是：

```
5 1 3 3
1 3 0 2
2 3 4 4
0 2 0 2
```

Fig1另有offset 2、0、1和橙色对角预约格。但没有说明该表各flow的route/size与格子的一一对应，也没有前后快照。因此不能擅自补一个“论文给定的下一时刻”。独立乘法第一行得到A=`[0,5,1,3]`，绝对时刻保留得到B=`[1,3,3,0]`。全部四行的下一状态均不同；未发布的下一快照无法匹配任何一个。

**可闭合的事实：文字τ+m语义在数学上要求左移。不可闭合的事实：作者实际使用哪一更新、是否转置、Ω到底从接收还是发送槽起算。** B有较强的数学意图依据，A保留印刷公式。此证据不足以选择唯一author-faithful分支或重训“正确作者版本”。

当前adapter的Δ+1列代表G4严格下一边界的首次服务承诺，有R20环境依据；它不是已经确认的原文receiving-queue列含义。

## 3. 奖励与训练时钟：已明确部分

| 项目 | 原文定位 | 能确认的语义 |
|---|---|---|
| 物理时钟τ | p2 §II.A、p3 §II.C | GF/CQF联合槽；不是GRU每次推进计数 |
| 决策时钟t | p3 §III.A；p5 Algorithm1 line10 | 每个联合动作后递增；一个BS每t处理一个待注入flow |
| 周期内决策数 | p5 Algorithm1解释段 | 当前槽各BS解码flow数最大值；可以一周期多个t |
| flow到达 | p2 §II.B/C；p5 line5 | GF解码后进BS待处理buffer，不是未来产生的flow |
| offset动作 | p2 footnote、p4 Eq7/10 | Δ=-1不注入，0…M−2等待后注入；不等同UL priority |
| 成功奖励 | p3 §II.D、p4 Eq8 | 成功到达的**调度cohort**计数；不直接等同ACK成功，也不能默认按实际交付周期归属 |
| 团队奖励 | p4 Eq8及§III.A.3 | shared global reward，联合动作产生一个团队标量；不是每个agent各拿整队数再累加 |
| 折扣 | p4 Eq9、p5 Eq12 | γ按决策t/经验转移使用；不是无条件每CQF周期使用 |
| done条件 | p4 Eq8 | μdone=1 iff τ=T |
| target max | p5 Eq12 | θ−下max联合动作值；没有明确使用Double-Q；当前不替换为Double-Q |

例如单BS在τ0有2个flow，t0和t1都属于τ0；τ1无flow时是否仍有idle经验未定义。不能证明 `t=τ`，也不能证明1000 iteration steps等于1000 CQF周期。

### 3.1 原伪码本身的边界冲突

1. line3 initialized `terminated=False`，line4条件却要求terminated，按印刷条件循环不会开始。
2. line6 `step≤max(...)` 且step初值0，执行数是max+1；正文说执行数为max。
3. line12 done写为τ>T，而Eq8奖金在τ=T；空flow周期、最后一次奖励经验如何落盘没有说明。
4. IV.A.2写1000 iteration steps，Algorithm输入T称maximum time slot；无法唯一证明同一计数器。
5. Y=200有数值，line17的steps未明确是决策t、episode还是gradient update。当前按gradient update是复现假设。

修复这些不是合法index换算就能唯一确定的事。R20事件解码可能发生在CQF周期内部；当前state追加fractional τ/T也是环境阶段映射，不能称为作者离散τ编码。

### 3.2 当前实现时间轴与实际反例

当前链：G4 decode/forward事件 → gateway上下文 → 当下observed flow/Q选择offset并推进GRU → kernel依法完成/失期/丢包 → 仅在离线训练构造record时将真实on_time回填该动作 → 若无提前违规，把+10及terminal附在最后flow动作 → prefix replay / TD update。

这没有向执行策略泄漏未来成功结果；但因果信息合规**不能证明信用分配与原文一致**。

使用冻结B的末checkpoint（epsilon=0、seed42）回放训练dataset第0个episode，并调用未修改的training_records：31个decoded-flow动作，最后p031动作tick=3,821,792；周期3840ticks，即τ=995.2583333333333，归一stateτ/T≈0.9952583333333334。该record reward=11（真实成功1，加done10），terminal=true；source Eq8的τ=T=1000条件在**该动作状态**为false。此为已保存权重上的可复核反例，不冒称恢复了原训练episode0的探索动作轨迹。

因此“最后动作回填奖金”与“原文每步即时奖励”不能直接混称。把它视为宏转移/延迟信用重分配，仍需说明末尾无动作阶段、终止next-state、γ指数和replay步是否等价；当前没有这样的证明。只改成一条dummy terminal transition也会引入未定义idle动作和新的折扣，不能用任意替代方案冒称修复了作者流程。空decoded-flow episode的当前records为空，更暴露最后动作不存在时的completion处理缺口。

这是**当前训练轨迹的确定差异/未验证信用重分配**，不能用“所有结算方式都可能等价”掩盖；作者究竟怎样处理终止空窗仍未知。当前500 episode产物只证明这套登记过的R1条件实现运行完毕，不证明原作者训练语义。

## 4. 三种结算的独立等价性反例

以下是语义对照探针，不是增加baseline或修改训练器。γ=99/100，controlled next-Q=5，T=6个周期：

- R1：当前flow-action压缩回填；每flow一个decision record，最后动作加done10。
- R2：按周期逐步结算实际on-time completion（含idle周期），在τ=T加done10。
- R3：一次episode级经验集中计全部成功及done10。

R2/R3不是原文已经许可的语义：尤其源F_SUCτ指scheduled cohort，Eq9按decision t；这里用作反证“回报总和相同就等价”。

| case | 差异受控项 | R1 / R2 / R3结果 |
|---|---|---|
| 两flow同周期决策，周期2/3完成 | 一个τ多个t | 原始总reward均12；R1 sequence=[1,11]，R2=[0,0,1,1,0,0,10]，R3=[12] |
| offset延迟首flow，后flow先完成 | 动作与交付排序 | 成功总数相同，completion周期不同；回报和replay时钟不同 |
| overlapping offset，一包未交付 | 冲突/全分母 | 总reward均11；零成功flow保留R1步骤，不能从经验中无痕消失 |
| 两个不同deadline，一包晚到 | delivery与on_time分离 | 晚到成功信用0，按期另一包1；不把最终交付当作按期奖励 |
| 单flow，terminal有长空窗 | 回填终止bonus | 即使只有一个flow也不能证明R1与R2等价 |

第一case精确折扣回报：R1=`1189/100=11.89`；R2=`γ²+γ³+10γ⁶≈11.36520049401`；R3=`12`。同样的next-Q探针，R1第一TD target=`1+.99×5=5.95`，terminal target=`11`；R2第一target=`4.95`，最后=`10`；R3terminal=`12`。RNN推进数2/7/1，mixer global-state clock输入[0,0]/[0,…,6]/[6]；replay联合动作记录也不同。

γ=1仅让总回报相等，不消除RNN、replay、TD、state差异。若要通过宏步重分配证明等价，需要额外的γ^elapsed、回报累积及next-state定义；不能默认为现有一阶TD已具备。

## 5. QMIX/DRQN语义审查与分类

| 组件 | 当前实现 | 分类/结论 |
|---|---|---|
| agent数量 | 一个aNB，paper实验两个BS | r20-adapter；不是原数值实验 |
| local observation | 当前flow(route/size/deadline/k)+own Q | paper-explicit字段；归一化分母、首个k编码0为reproduction-assumption |
| global state | 单agent flow/Q+当前τ/T | paper-derived单agent特化；编码/fractional CQF相位为adapter/assumption |
| previous action/history/agent ID | DRQN previous onehot+GRU+ID | 三者原文p4明确；不能把agent ID仅归为框架默认 |
| joint action/shared reward | 当前单agent一个offset/一个scalar reward | 原文团队标量明确；推广多agent不能复制团队数后再次相加 |
| GRU128 / mixer64 / hyper128 | 维度一致 | paper-explicit；精确层实现借QMIX/PyMARL，版本未与作者绑定 |
| nonnegative mixer/IGM | abs hyperweights | paper-explicit；2agent梯度monotonic测试通过，不代表2BS完整训练复现 |
| RMSProp、γ、batch/buffer、Y数值 | 来源值一致 | paper-explicit数值；Y计数单位不是paper-explicit |
| Double-Q | 未采用，target network max | 与FDRS Eq12主式一致；不能把PyMARL Double-Q自动当原设置 |
| target同步 | 每200 gradient update | reproduction-assumption，原steps单位未知 |
| recurrent replay | 32 transition采样、完整prefix重算、prefix detach、整episode逐出 | reproduction-assumption；原未规定BPTT长度、burn-in及打包方式 |
| hidden reset/termination/bootstrap | 每episode重置；matrix首违规停止training records；terminal mask | 原文目标/终止主干有据，具体停止/idle/最后next-state未完全定义 |
| εstart/anneal、RMSα/ε、gradient clip | PyMARL默认/参考 | framework-derived，不是FDRS作者原设置 |
| 500 episodes、seed42、trace、1000C | 现有冻结训练 | 500原文明确；seed/业务为复现/adapter，1000C不是已证实原iteration |

结构参考：[QMIX作者JMLR论文](https://jmlr.org/papers/v21/20-081.html)与[PyMARL](https://github.com/oxwhirl/pymarl)。FDRS的原文引用允许参考结构，不授权将参考框架的所有默认值视为原作者recipe。

## 6. 作者/相关资料检索

在前轮冻结的本地2507路径核查、PDF附件/URI核查基础上，追加标题+作者+matrix/offset/DRQN/QMIX、arXiv、机构域、学位/技术报告/slides、GitHub及作者邮箱handle的定向检索。保存完整工具结果及精确query，第三方聚合页仅作线索，不作语义证据。

- 没有取得可验证的作者FDRS源码、checkpoint、补充算法、带时间标记queue示例或训练日志。
- IEEE原文页面仍只给JS/robot验证，不能声称已检查全部在线supplement。访问失败不是零结果。
- 作者同组DecAge本地原文p5 Eq5/6使用绝对链路时间资源定义，可佐证绝对槽建模思路；其机制为另一种采样/资源控制，不含FDRS Eq3勘误或QMIX结算时钟，不能代替作者澄清。
- 官方ICCC2024程序列出部分同作者的Joint Transmission / Deep Graph Clustering论文；仅取得标题/作者程序信息，未取得可用于FDRS语义认证的全文/附件。不能声称已排查其全部公式。
- 搜索到的非机构镜像、其他同名作者、不相关学位论文不作为证明。没有因检索结果声称作者从未公开资料，也没有未经用户授权联系作者。

完整访问边界另见 `FDRS_REPRODUCIBILITY_LIMITATION.md`。

## 7. G5定义审查，不作研究设计变更

保护的八阶段计划§G5原文要求：同配置/trace/seed/信息时点/资源，全尾包和失败原因可审计，每个baseline说明原文机制、适配、省略；Stage5任务要求完整QMIX/DRQN+offset才可称FDRS。**它未写“唯一复现作者实际运行代码/权重”。** 后续用户明确加上至少一个完整忠实核心策略，允许paper级重训、缺权重不要求逐action相同。

当前validator/fidelity_review进一步要求queue transition唯一闭合、奖励clock equivalence成立。因此存在待澄清的验收定义边界：公开定义一致/明确勘误读法接受，还是唯一确定未公开作者实现。取得作者源码不是唯一可接受路径；权重输出相同也不是必要要求。但原文冲突和已证实的时钟不等价不能因“原计划没要求官方代码”而自动豁免。

本轮严格保留现有门槛：certified=false，两项语义阻塞不免除，不把A/B自动算作严格覆盖作者实现空间；不修改原八阶段计划。若未来接受B为文字意图及一种声明过的reward clock，那是显式研究设计/复现合同选择，需先确认后更新contract、测试并重新训练，再G5复核。

## 8. 正式判定

1. 矩阵：数学冲突已可重复证明；文字意图左移可确定，作者实际方向/接收发送槽起点不能唯一确认。
2. 奖励：global team scalar和decision-t折扣已确认；当前R1终止信用与即时Eq8不等价未经证明，R1/R2/R3存在实质反例；不宣称三者均符合论文。
3. 训练：本轮不变更算法，不新增episode。原500episode权重保留为**条件实现产物**；若将来clock或matrix合同改变，旧权重必须重训，不可仅改标签复用。
4. 剩余不是组件或接口缺失；是原资料冲突/缺失、当前信用分配待定义及G5忠实性边界需明确。需要作者勘误/日志/说明，或后续显式研究设计决定。
5. G1～G4与原10源码保持；G5=false；阶段6禁止。运行通过和数值证据通过均不提升fidelity状态。

## 本轮回归与验收结果

新增19项，226项总测试全部通过；FIFO/EDF既有163检查和核心42检查通过；11公平场景×4标签=44回放通过，未作性能排名。G2完整参数检查、G3独立47断言/实现对照、G4 106检查均通过；87个G1～G4保护文件、原10源码、35算法/adapter/训练文件及16训练产物哈希不变。专门fidelity及G5的native退出码均为2，证据完整性通过而语义认证未通过，Stage6=false。详见G5_review.json、G5_tests.txt与fidelity_semantics/prior_gate_recheck.json。
