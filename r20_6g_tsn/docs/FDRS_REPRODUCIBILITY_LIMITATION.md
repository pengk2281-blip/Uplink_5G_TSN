# FDRS不可唯一复现的证据与边界

日期：2026-10-01。范围：当前已取得/可核读公开材料；不是“世界上不存在源码”的证明。

## 1. 已有材料

原IEEE GLOBECOM2024六页PDF、全文文本及图像；Fig1/2静态4×4数值矩阵；Eq1–12、Algorithm1和Table I。前轮本地workspace/archive/reproduction/extensions、Desktop文献、Downloads的2507路径清单、PDF attachment/URI核查已冻结。本轮保留当前A/B实现、500episode两支训练权重/config/log/seed/hash，并重新运行不改算法的公式反例和公平trace。

追加的定向检索包括：精确标题、第一作者Houling Liu、共同作者Mingyan Li、FDRS、queue matrix、injection offset、DRQN/QMIX、学位/技术报告/slides、arXiv、GitHub、重庆大学及吉林大学机构域。原始结果与query对应登记在 `artifacts/stage5/fidelity_semantics/source_ledger.json` 和该目录文本快照。

同作者组DecAge原文核读p5，定义绝对时刻队列资源但没有FDRS矩阵更新或训练时钟勘误。ICCC官方程序可确认另一相关论文标题/部分同作者；未取得其全文，不能推断它解决FDRS问题。PyMARL是QMIX作者参考，不是FDRS作者代码。

## 2. 未取得材料及访问限制

未取得可验证FDRS作者源码/版本、预训练权重、supplement、appendix、博士/硕士论文中同方法展开、带τ/t的状态动作奖励日志或定向勘误。IEEE页面返回JS/robot，在线supplement不可全面核读；搜索引擎索引不完整。GitHub搜索不可访问的历史记录不计为零结果。搜索中同名作者或非机构镜像不作认证材料。本轮没有主动联系作者。

## 3. 不能唯一证明的两组内容

### 队列语义

- Eq3上移位T右乘给出A右移；τ+m未来窗口和CQF推进要求B左移；全文缺勘误或带时间的连续矩阵实例。
- Fig1/2同一静态矩阵可以初始化两分支，无法证明下一步。
- Ω称sending queue，Q称receiving queue；Δ与Δ+1预约列的统一槽原点不明确。
- 可证明B符合文字的绝对时刻语义；不能据此断言作者训练和实验确实使用B。

### 奖励与clock

- decision t与physical τ在多flow场景不一一对应；全局团队reward、γ按t明确。
- Algorithm1存在while布尔、≤计数、τ>T终止与τ=T奖金边界冲突。
- 1000 iteration steps、target every200 steps的计数器未唯一确定；空flow周期及delay-success credit经验落盘未给足。
- 当前最后flow动作回填done10的状态τ≈995.2583不是1000；它是明确登记的信用重分配，不能称为源即时R(s,u)逐步一致。
- 三种结算有相同未折扣总数却不同return/TD/replay/GRU/mixer输入。收敛或更优表现不能鉴别真实作者时钟。

## 4. 对当前实现的准确称谓

`paper-level reimplementation (conditional A/B and R1 assumptions), author-implementation-unverified`。

已验证组件：原文observation字段、offset动作域、DRQN/QMIX结构家族与维度、团队奖励代数项、decision折扣主式、共享kernel/合法adapter和信息权限。

未认证整套控制策略：A/B各满足原文相冲突的片段，不是同时满足全文；current R1完成奖金回填不等于已验证即时奖励。不能把整个方法无保留称作paper-consistent或author-faithful，也不能因为实现能跑就替换faithful_migrated标签。

这不是只缺权重，更不是技术模块未实现；是**作者语义不可唯一验证 + 当前信用重分配尚未证明等价**。若唯一作者实现是门槛，未公开材料使证明确有边界；若门槛是带公开假设的论文重实现，也必须显式决定接受哪个勘误/clock，不可静默豁免。

## 5. 可闭合办法（本轮未执行研究设计变更）

1. 取得作者定向澄清：T方向与Q列定义、Ω接收/发送映射、每τ内t推进、空队列动作、success/terminal reward归属、1000和Y计数器、序列replay。
2. 或由后续研究设计显式接受公开数学意图/某clock解释，并把算法修改、非官方身份、假设和比较边界写入G5标准。
3. 或后续另行决定改换可忠实实现的核心文献路线；不能用Joint AoS组件自动填满完整policy门槛。

本轮不选上述设计变化。若matrix/reward/replay合同改变，先更新contract/tests/fidelity，再按同seed/config/trace重训并生成新checkpoint，不复用旧权重作新语义证明。

## 6. 本轮状态

冻结算法和权重未变；没有继续长训练，没有加入我们自己的RL/虚拟队列。数值证据及运行回归与忠实性状态分别登记。G1～G4有效，G5=false，阶段6禁止。详见 `FDRS_FIDELITY_EVIDENCE.md` 和新的FDRS专门凭证；G5原门槛没有修改。

## 本轮回归与验收结果

新增19项，226项总测试全部通过；FIFO/EDF既有163检查和核心42检查通过；11公平场景×4标签=44回放通过，未作性能排名。G2完整参数检查、G3独立47断言/实现对照、G4 106检查均通过；87个G1～G4保护文件、原10源码、35算法/adapter/训练文件及16训练产物哈希不变。专门fidelity及G5的native退出码均为2，证据完整性通过而语义认证未通过，Stage6=false。详见G5_review.json、G5_tests.txt与fidelity_semantics/prior_gate_recheck.json。
