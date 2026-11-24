# Stage 8C-4L：新P2轨迹的因果残差、可预测性与RL准入

## 独立调查范围

π_CC=P2。7个CRN0自然轨迹共17920决策，2812个至少两H合法动作；先于结果登记的1/8概率SHA抽样364根，不依赖P2分差/near-tie/反事实结果。全部合法动作×三既有CRN，共2292次完整P2续策略FLUSH回放。保留根前所有已开始TB（包括pending解码）；原动作CRN0在364/364根恢复原始业务终点。CRN1/2也是同一自然根前缀，仅根后环境随机序列改变，不能误称三条独立自然策略轨迹。

ALW需同一替代动作在三CRN中至少一核心约束改善≥0.001，其余不恶化、OT损失≤1pp。DAW再要求每条磁带OT包数差绝对值≤1。规则和标签均非oracle在线控制。

## 密度及未标注边界

| 分区 | decisions | 多动作框 | 标注根 | ALW | DAW | 确认ELR下界 | 1/8抽样HT估计 | 未标注最宽上界 |
|---|---|---|---|---|---|---|---|---|
| F | 7680 | 1174 | 155 | 0 | 0 | 0.000000% | 0.000000% | 13.268229% |
| B | 10240 | 1638 | 209 | 3 | 3 | 0.029297% | 0.234375% | 13.984375% |

ALW=3，DAW=3；全样本3/364，全部决策确认下界3/17920。F标注根中未发现ALW，不把零样本标签等同总体零。HT仅设计估计，不是精确普查/显著性区间；未标注上界仍宽。不包含I区，不外推整个负载网格。

## 三个稳定局部残差

| 配置 | tick | 更优动作 | 三CRN worst改善 | OT包数变化 | margin+H已选中 | P1已选中 |
|---|---|---|---|---|---|---|
| 4j-A1B1-aligned0-continuous | 26931576 | ['B0', '219'] | +0.312500 pp / +0.312500 pp / +0.312500 pp | [0, 0, 0] | True | False |
| 4j-A1B1-aligned0-continuous | 32215416 | ['B0', '262'] | +0.312500 pp / +0.312500 pp / +0.312500 pp | [0, 0, 0] | True | False |
| 4j-A1B1-aligned0-continuous | 35287416 | ['B0', '287'] | +0.312500 pp / +0.312500 pp / +0.312500 pp | [1, 0, 0] | True | False |


三根均在单一Boundary配置A1B1-aligned0-continuous；worst改善每次1/320=0.3125pp，不改变SLA满足数/excess/time；两个严格保持OT数，第三[+1,0,0]。已有margin+H选中3/3，P1选中0/3。本轮因此不能证明需要更复杂RL或state-dependent coefficient。

R4合同比例/跨flow权衡是已观测的局部差异；R3的“O窗口外”仅候选解释，未证明缺失feature/有限视野有害。未观察到这些ALW中的R1（Z/Y双约束动作冲突）或R2（短会话结束后恢复）；不得为所有非零残差强贴一个创新类别。跨配置重复门槛≥8根、≥2配置且含F未满足。

400个原动作-替代动作对中312个三磁带核心终点完全相同；只有4个对至少一指标有幅度≥0.001的稳定正/负方向，3个对有跨CRN方向翻转。其余可能有单磁带/小幅改变，不写成绝对没有效果。

## 离线probe

whole-configuration留一；同根全部动作/CRN同fold。raw仅public物理/债务/O动作摘要；CC额外合法margin、S、PCI和P2摘要，不加入ID、session终点或未来标签作为输入。线性、小树、小MLP、pairwise ridge四个固定probe，不控制G4、无policy checkpoint。

| 标签 | 稳定样本 | 配置 | 正/负 | raw/CC cross-config准确率 | 可认证 |
|---|---|---|---|---|---|
| worst-flow miss | 4 | 2 | 3/1 | 四模型均0/4；fold多数基线也是0/4 | 否，低于20样本/3配置/各类5 |
| average excess | 1 | 1 | 0/1 | N/A，无法跨配置 | 否 |
| satisfaction | 0 | 0 | 0/0 | N/A | 否 |
| time excess | 0 | 0 | 0/0 | N/A | 否 |

零准确率主要处于类别按配置分离的极小样本条件，不是“合法观测无法预测”的证明；CC没有获得可认证的predictability提升。本轮不从探索性accuracy更换网络/预算。

## 七项准入

| 项 | 本轮判定 | 依据 |
|---|---|---|
| Need | 局部成立，跨区域未认证 | 3个Boundary失误 |
| Freedom | 成立 | 同根至少两个H合法动作 |
| Controllability | 局部成立 | 唯一根动作干预+共同未来CRN+P2续策略 |
| Predictability | 未通过 | 标签数/配置/类平衡均不足 |
| Repetition | 未通过 | 只有一个配置，F样本零 |
| Relevance | 局部成立 | worst-flow改善；非SLA跨界/availability改善 |
| Scale | 未通过 | margin+H解释已发现3/3；没有规则难以处理的重复问题 |

RL-A/B/C均不准入，选择**RL-D：No admissible target**。Gated RL仍须基于当前合法状态构造并验证gate；离线识别根不能直接成为oracle在线gate。本轮不存在合格gated策略训练依据。Route R=No-Go，不建立V3，不进入8C-5设计或训练。
