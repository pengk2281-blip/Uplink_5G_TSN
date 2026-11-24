# 阶段8证据闭环与停止优化：当前入口

2026-10-03，`G8-EVIDENCE-CLOSURE-v1`。本页接续[最后约束活跃验证](STAGE8_CONSTRAINT_ACTIVE_EXECUTION_INDEX.md)。原DOCS_EXECUTION_INDEX/MIGRATION_PROGRESS属于历史保护快照，本轮不改它们。

## 当前状态

- G1～G7=true；G8=false。算法搜索正式停止，不增加训练或参数搜索。
- H：固定协议下有较强的正向性能证据，不承诺所有场景最优或全部报文联合可达。
- Z：长期逐流债务定义和独立成本通道真实存在，可保留为方法组件；条件性约束收益，不认证稳定独立优势。
- shadow及固定q只保留为历史/迁移边界结果；FDRS身份仍为论文级R20适配、R1 timing assumption。
- 题目和三层写作框架保留；正文须限缩；不认证三个独立新理论。

## 阅读顺序

1. [最终统计汇总](STAGE8_FINAL_STATISTICAL_SUMMARY.md)：2525份现有汇总的独立计数重算，主/次终点及区间、全部协议不混池。
2. [最终贡献定位](STAGE8_FINAL_CONTRIBUTIONS.md)：A约束表达/B实际机制/C独立性能区分；题目、三层贡献定稿建议和禁止主张。
3. [G8验收定义审查](G8_ACCEPTANCE_DEFINITION_REVIEW.md)：原G8完整含义、后续假设门槛、建议的限缩结项版本。**建议未替换生产门槛。**
4. `../artifacts/stage8_evidence_closure/claims.json`：主张分级机器记录。
5. `../artifacts/stage8_evidence_closure/entry.json`、`statistics.json`、`review.json`：本轮保护、统计、最终证据审查。

## 仅证据复核入口

```text
python -m tools.close_stage8_evidence capture
python -m tools.close_stage8_evidence summarize
python -m tools.close_stage8_evidence review
```

脚本没有训练、模拟或改变gate的入口；输出只到新的stage8_evidence_closure目录。原25训练/2525回放不重跑。518普通discovery和正式runner凭证均以哈希认证，本轮没有代码行为或测试变更，不把旧测试说成本轮重跑。

## 剩余事项

实验和证据整理可以闭环，不再等显著性。正式G8仍需明确审定“限缩贡献下研究结项”的口径，不能把未通过的独立VQ假设改成通过。若坚持旧强认证，接受G8以失败结论结束；若采用新建议，再另发版本化凭证，所有旧失败结果保留。本轮未进入后续阶段。
