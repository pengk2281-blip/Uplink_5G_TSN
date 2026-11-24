# Stage 8C-4H：精确O冻结与V2长期学习空间验证

题目保持《面向6G-TSN混合流的虚拟队列引导强化学习调度研究》。
G1～G7有效，G8=false。C-O2正式采用；C-O1退出主线。
**4H诊断完成；重新启动policy训练 = No-Go；不进入8C-5。**
本轮没有PPO、actor-critic或正式policy更新/权重文件，没有读取认证trace。

## 1. 冻结、数据与信息边界

精确O正式绑定 `structured_rl/optimized_opportunity.py` 和原4G exact.py。
四UL机会、候选8/已知active16/H日历128/node10000，原H-protection EDF续策略、
原CQF及feedback/retry规则、整数概率分子最终Fraction化，数学语义不变。
前轮727状态/24扩展配置精确一致，本轮36个V2实际状态再与原reference逐坐标一致。
不把cache/整数算术作为主创新，不宣称满足RAN实时部署。

原V2 FINAL配置原字节未改，依据本轮明确授权生成六个开发trace：1280ms，
A640、B320、recovery临时B128，arrival phase不是CQF phase。
恢复突发严格按FINAL [320ms,832ms)，优先于旧文本中的[320ms,640ms)。
TB为packet/attempt键控SHA256固定序列，五个方法共享同一输入和结果；
新诊断第二CRN序列只用于executor标签，绝不进入observer。
旧V2 JSON中的“未生成/Ohat先决条件”保留不回写，本轮授权由4H附加合同明确覆盖。

长时域公共history增量投影/紧凑日志是实现支撑，不修改G4事件物理：
六个旧开发trace的180次DTO、全部G4事件轨迹、动作和Z/Y完全一致。
V2排满2560个UL机会并FLUSH至1280ms测量边界，报告再晚125us释放；
释放延迟不计入availability分母。全部已生成packet有deadline标签，
late/undelivered/CQF drop仍分开。
一次完整joint V2重复：动作、G4事件和metrics逐字节一致；
36次“原根动作+原后缀”完全重现原B4业务结果。

## 2. 五组规则结果（按期数/总生成数）

| V2 family | B0 EDF | B1 H | B2 Z+H | B3 Z/Y+H | B4 Z/Y+H+O |
|---|---:|---:|---:|---:|---:|
| dev-normal | 899/960 | 899/960 | 902/960 | 902/960 | 902/960 |
| dev-phase | 893/960 | 893/960 | 890/960 | 890/960 | 890/960 |
| dev-joint | 899/1600 | 899/1600 | 886/1600 | 890/1600 | 886/1600 |
| dev-availability | 579/1280 | 579/1280 | 575/1280 | 576/1280 | 575/1280 |
| dev-recovery | 906/1216 | 906/1216 | 901/1216 | 902/1216 | 901/1216 |
| dev-stress | 574/2240 | 574/2240 | 577/2240 | 581/2240 | 577/2240 |

B3为明确披露的开发规则 `Z_i+Y_i/T_i`（Class B无Y），不是旧神经网络A3；
B4为原G公式，EDF定tie。B0只受物理合法性，B1～B4保持H优先。
所有规则获得同一公共observer；为统一诊断，B0～B3也计算O但不用于动作，
其计时不能用来宣称EDF真实部署比某方法慢。
表格不构成算法总体排名或学习收益认证。B4相对B3在本次六轨迹总计少10个按期包。
stress下B4三个B流各0/320，原始packet债务在不同到达率/严重过载下不能自动保证流公平。
不能因债务递推语义正确，推导公平性或稳定性已成立。

## 3. 先审查SLA物理可行性

| Family | Perfect-radio relaxed OT ceiling | Minimum OT for all average SLAs | Necessary condition |
|---|---:|---:|---|
| dev-normal | 960 | 832 | not ruled out |
| dev-phase | 960 | 832 | not ruled out |
| dev-joint | 960 | 1344 | impossible |
| dev-availability | 640 | 1088 | impossible |
| dev-recovery | 960 | 1038 | impossible |
| dev-stress | 640 | 1920 | impossible |

上界以当前已知UL日历、prep/deadline/CQF求每个互不重叠1ms到达cohort的
合法机会并集，每个机会最多服务一包，假设无线100%成功，进一步放松UE/重传约束。
这是必要条件/乐观上界，不是长时域oracle，也不是预期p=.1最优值。
四个压力family即使无线全成功也不可能同时满足所有平均SLA。
每个packet单独有路不等于联合SLA可满足。不要把此处持续债务增长全归因RL失败。

## 4. 分辨率与真实债务演化

A失期率步长0.15625个百分点，B0.3125个百分点，临时B0.78125个百分点；
旧8包是12.5个百分点。平均SLA分辨率显著改善，但不等于统计显著性/样本独立性。
time积分仍精确到整数tick：一个tick/H为0.000002543个百分点；
一个125us报告cycle/H为0.009765625个百分点，eta=0.01%，预算128us。
真实一次连续中断可能比128us大很多：joint/recovery的实际U=61439 ticks
（约2ms），因此长窗虽改善比例网格，availability并未变成平滑、充分有力的指标。

Z/Y真实增长、释放和恢复已发生；不是8包一次跳变。normal/phase的Y保持0；
recovery A0的Z从峰44.7降至33.2（UL观测），但临时B流停发后Z约45.4无法再偿还。
stress的Z峰288、Y峰约376万ticks。有限1280ms演化不证明均值率稳定，
也不保证全部债务可偿还。全部20个flow终点平均margin中4个safe、16个severe，
没有near-boundary；V2仍不是已验证的长期SLA边界学习分布。

## 5. O、Y动作作用与决策自由度

在B4同一状态上比较B3/B4，O使360/15360=2.344%动作不同。
其中Z消融标签337，Y独立消融标签0；标签允许重叠，不作互斥因果分解。
这些改变全部在H-critical窗口内，H合法集合未改变；“last-opportunity”只指
共享该H约束内的选择差异，不是guidance覆盖H。
非选中flow相对idle的X/U外部性1280/15360=8.333%；
另有2773/15360=18.053%跨flow候选竞争窗口。
最后机会下同周期相互排斥可能没有相对idle的非本流坐标变化，所以两种频率不混称。
CQF一直参与可达性和O；没有运行去CQF模型，不能单独认证360次中多少因CQF造成。

Y>0的6952个窗口中，630=9.062%具有当前四机会U动作敏感性。
细分实际记录于analysis.json：H locked累计5631、
time mask关闭307、多候选但U无差异691；分类可以重叠。
旧4C的positive-cost batches与这里positive-debt windows不是同分母，
不能直接声称可控比例“提高”。Y有可控机会不等于它已独立改变动作。

所有15360个UL：empty 10116；H唯一2471；多合法候选2773。
多候选内O清晰赢家1598，near-tie1175（预登记gap<=.05）。
DFR=1175/15360=7.650%；非空分母下22.407%，多候选下42.373%。
本轮没有启用analytic winner层；不杜撰“解析唯一”比例。
DFR是结构上允许探索的窗口比例，不是这些窗口必有长期可获收益。

## 6. 长时域CRN headroom与残差

六family各64/256/448/640/832/1088ms之后第一个多合法动作，共36根状态。
比较B4动作与exact-G次优动作；每根两套共同未来序列、统一B4闭环续跑到FLUSH，
144条后缀。生成环境与所有已开始attempt的结果前缀保持不变。
这是稀疏、预登记的有限根动作诊断，不是全部动作或所有后续策略的长期oracle。

72个配对标签中，长期primary指标非零16/72=22.222%；
存在某种有利次优动作5/72=6.944%。**两套序列共同同向有利：0/36根，0个family**，
未达到预登记20%根且>=3family门槛。SLA satisfied边界迁移0/72。
stress效应有反向：同根原序列B4多2包，另一序列却少1包。
normal有少量服务分布变化；joint/phase/recovery无稳定primary长期增量。
这不证明更长政策路径不存在价值，只证明本次规定的准入证据尚不足。

单位正确的加性残差：ΔM_long-(-ΔX_O)，ΔU_long-ΔU_O，按flow保留。
全部72标签某坐标非零不能当长期headroom：O是概率期望且续策略为H-EDF，
实际闭环为B4，所以其中含无线实现噪声和短窗口续策略差异。
另外用实现的已知cohort短效果扣除，tail-only任何flow差异30/72；
也不等于可预测或有利长期目标。非线性excess、sat、worst不与packet/tick相减。

整体规则B1→B4：joint与recovery各2个flow满足→违反，0个反向跨界。
joint把原两个极差B流各减少141个miss，同时A0/B0分别多175/120个miss；
worst-flow改善与SLA满足流比例下降可同时发生，是不可行区域内目标几何/约束
再分配，并非已证明某个单步长期boundary residual。B3→B4无满足跨界。

## 7. 合法信息probe（不是policy或可预测性上界）

固定ridge alpha=1、kNN k=5，所有归一化仅来自训练trace，leave-one-whole-trace-out。
特征仅当前physical/H/Z/Y/O/已释放N/M/margin/pending/time及候选动作。
未来arrival/TB仅作为标签生成，不作模型输入；probe不控制G4、不输出policy checkpoint。
根状态两tape非独立，共36根、小量非零标签，跨family分布差异很大。

| Target | Ridge pair EV | Ridge sign (nonzero labels) | kNN pair EV | kNN sign |
|---|---:|---:|---:|---:|
| Z | -108.581 | 33.333% (9/72) | -0.348 | 22.222% |
| Y | -2.577 | 38.462% (13/72) | -0.149 | 0.000% |
| excess | -181.135 | 33.333% (9/72) | -0.312 | 22.222% |
| availability | -6.231 | 38.462% (13/72) | -0.141 | 0.000% |
| worst | -75.489 | 25.000% (4/72) | -0.216 | 0.000% |

绝对剩余Z：state ridge EV=.751，action-conditioned ridge EV=.701；
绝对Y：state ridge -.571/kNN .117，action-conditioned ridge -.959/kNN -1.176。
因此coarse绝对Z有较强合法预测信号，但不转化为action rank；Y仍没有稳定改善。
与旧probe的数字不能作严格成对“提升认证”，数据长度、分布和目标不同。
pairwise SLA excess及availability所有EV<0，非零sign最高38.462%，低于70%准入。
这是固定合法探针的失败，不证明所有可能网络或完整合法状态都不可学习。
只有两根动作，sign等价二者top1；没有多动作rank或Spearman充分认证。

## 8. 开销和训练判定

B4六trace总采集38.140s，单trace4.788～8.938s（含根snapshot）；
O/collection=10.896%；30规则采集总138.751s，其O20.124s，占14.504%。
CRN后缀总372.700s，未单列该阶段O时间，不捏造全研究总O比例。
日志/JSON/probe/测试等另有开销，上述为明确采集范围，不是整轮wall clock。
exact O满足本轮离线预算，停止C-O近似主线；不宣称实时可部署。

重新训练门槛：分辨率✓、实际债务演化✓、计算预算✓、历史保护✓；
稳定有利headroom×、跨family可重复方向×、pairwise可预测性×。
选择 **L4：当前无稳定可学习增量目标**。不实现state-dependent系数，不训练，
不进入8C-5、不碰held-out。不把No-Go解释成所有VQ研究均失败。

## 9. 最终26项回答索引

1. exact O正式冻结；输入输出、四机会、scope/预算/精确算术/cache和H合同均绑定。
2. C-O1正式退出，Full/Residual/graph/fallback保留负结果和future work。
3. 六V2按原FINAL合同生成，原字节与旧结果未改。
4. 平均SLA步长A .15625pp、B .3125pp、临时B .78125pp，显著细于12.5pp。
5. time分母扩大、tick积分正确；事件仍可能远大于eta预算，未充分统计认证。
6. 真实长期演化成立，稳定性不成立/未证；不可行压力下不能期待稳定偿债。
7. Y动作敏感630/6952；旧批次分母不同，不能直接认证“提高”。
8. exact O同状态改变360次动作；未普遍改善终点性能。
9. 非本流相对idle外部性1280次，跨flow竞争2773次，定义不同。
10. B4按期902/890/886/575/901/577；完整分母、流级指标见表和analysis。
11. B4无终点near-boundary流，4 safe、16 severe。
12. B1→B4 joint/recovery各2流越界，约束再分配仍存在。
13. primary长期非零16/72；严格同向有利0/36；不把期望噪声100%当headroom。
14. 主要见不可行stress的无线实现/服务历史传播，未稳定出现boundary/recovery学习结构。
15. pairwise没有优于旧环境的稳定认证；本次sign最高38.462%且EV负。
16. Y预测仍弱、action-conditioned EV负。
17. coarse Z绝对预测可用(.751/.701)，动作差值失败；不据此重训critic。
18. DFR=7.650%，定义分母为全部UL。
19. 多候选2773但真正near-tie1175；自由度不等于收益。
20. L4；L1/L2/L3尚无满足预登记的稳定学习证据。
21. B4 O占10.896%，30规则采集内14.504%；不虚构未测的全轮O占比。
22. 停止学习型O近似主线。
23. 全部policy准入条件未满足。
24. 不允许进入8C-5。
25. 已建立异构VQ/H/精确联合机会的可审计结构骨干；RL长期协调仍为研究目标。
26. G8=false；G1～G7保持有效。

## 10. 证据、风险与下一步边界

数据/规则/CRN/probe均在 `artifacts/stage8c4h`，私有executor快照在private_roots，
不是policy checkpoint。源文件、新合同及结果由evidence_manifest.json绑定。
本轮新增32项，实际新运行272项通过，测试库存831项；
未重跑会更新policy的全库存，不写“全部831项本轮全跑”。
历史10080个保护文件复核和G1～G7验证在review.json；认证仅校验历史哈希，未语义读取。

后续仍限于目标/可行性审查：区分债务最小化、worst-flow、公平性与SLA满足比例，
明确不可同时满足场景中的目标优先级。任何改场景、再采样或训练均需新的显式预登记，
不能根据本轮负结果修改V2或held-out，也不能为题目硬造RL收益。
第二创新点可写“构建异构长期债务、可达性和联合服务机会的结构化调度引导，
研究RL对其未覆盖长期协调的近似”；不能写“已认证高性能VQ-guided RL”。
