# Stage 8C-2后继执行索引

2026-10-04。继承 `STAGE8C_EXECUTION_INDEX.md`，不覆盖旧计划、历史stop锁或验收凭证。主八阶段编号不变；G1～G7=true，G8=false。本轮没有RL训练、held-out或新的策略实现。

## 本轮产物

| 事项 | 本轮状态 | 证据 |
|---|---|---|
| 最近邻全文 | 新增完整读N11/N17；Choi/Yang全文仍受限 | `VQ_NEAREST_NEIGHBOR_MATRIX.md`、`artifacts/stage8c2/source_review.json` |
| 业务来源 | 标准20byte/2ms周期/2ms survival可适配；D1ms研究映射，K1论文count约定；η未知 | `artifacts/stage8c2/business_contract.json` |
| C2语义 | 更新样本连续失期超限频率，非标准时间availability、非永不中断保证 | `STAGE8C2_MATHEMATICAL_REVIEW.md` §§2～5 |
| C1语义 | 反馈因果的joint expected timely-service region；signed净余量与反射后债务分离 | 同报告§§6～9 |
| 无训练精确控制 | 21组/41检查通过；三包四机会22682向量/1181状态 | `artifacts/stage8c2/exact_cases.json` |
| 原内核后置核对 | 20次确定性回放/23检查通过，(.99,.81)端点逐tick一致 | `artifacts/stage8c2/kernel_crosscheck.json` |
| C1筛选 | 淘汰新VQ身份；保留joint oracle/分析工具，不准入8C-3 | 报告§11 |
| C2筛选 | 有独立业务问题价值；η及新颖性缺口未闭合，暂缓算法实现 | 报告§11 |
| 历史保护/凭证 | 入口9652项；最终复核与G1～G7有效性见review | `artifacts/stage8c2/review.json` |

## 可重跑入口

使用已有文档Python环境即可，无需torch、优化器或新依赖：

1. `research/stage8c2/run_cases.py`：独立Fraction数学/枚举/Bellman检查。
2. `research/stage8c2/kernel_crosscheck.py`：后置只读原G4/调度adapter交叉验证，非模型求值来源。
3. `research/stage8c2/register_review.py`：新的来源/业务记录；不回写冻结来源或profile。
4. `research/stage8c2/review_evidence.py`：保护、gates、来源哈希、准入与结果登记；不训练。

本轮64项新检查不是完整pytest回归；历史584项普通与正式runner通过证据保持原样，不宣称本轮重跑。重复数学结果比较排除CPU用时；随机未来结果不传给决策器。

## 后续顺序

当前仍停8C-2，不直接启动8C-3：先补两篇最近全文，选择count-overrun还是time-survival合同并闭合业务预算；与DBP/dual-mode/经典joint finite-MDP逐式查重。只有形成未被覆盖的明确控制问题，才实现一个参数化业务observer及同信息经典对照。若文献覆盖或业务预算无法成立，淘汰，不训练。

不融合C1+C2；C3保持暂缓；未发现合格C4。工作题目保留，强化学习的必要性尚未证明。既有VQ负结果、shadow边界、reachability正证据和全部旧checkpoint保持冻结。
