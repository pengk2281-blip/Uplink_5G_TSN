# Stage 8B后继索引：idle异常审计

2026-10-04。G1～G7=true、G8=false。原development No-Go保持；本轮没有通过修复准入，不产生B1、不重训、不启动held-out。阶段8B有限探索结束。

| 任务 | 结果 | 证据 |
|---|---|---|
| 742 idle逐窗口审计 | 331单候选、411多候选；确定性idle logit胜出 | idle_events.json、idle_review.json |
| 独立mask/softmax核查 | 0错误、0负债务项、0随机采样idle | idle_review.json |
| 同状态NEW/Z0对照 | 4410个差异；不对齐分叉轨迹序号 | same_state_policy_differences.json |
| 同trace单动作干预 | 全4410差异、742最高分发送对照；原动作终点复现 | interventions/、intervention_review.json |
| 已知packet联合容量上界 | 212次名义上界损失；不自动证明更优资格规则 | joint_idle_capacity_review.json、joint_idle_effect_crosstab.json |
| 有利idle反例全部发送动作 | 逐条反例枚举；仅固定续策略意义 | helpful_idle_all_actions.json |
| 两head梯度与critic | 梯度路径分离；critic解释度低；根因未单独认证 | critic_gradient_cases.json、critic_gradient_review.json |
| 初始化偏好复核 | 同状态重建；未冒称原始梯度轨迹 | initialization_review.json |
| 因果效应分组 | 正/负/中性/重新分配；不能叠加单动作效应 | causal_analysis.json |
| 修复准入 | 未满足明确缺陷及合法资格证书条件 | STAGE8B_IDLE_DIAGNOSIS.md |
| B1零训练/开发 | 未启动；无新训练、预算不增加 | review.json |
| 新测试 | 16项；普通/正式各584通过 | unit_tests.txt、ordinary_tests.txt、formal_tests.txt |
| 历史与正式门槛 | 原R16、旧PPO/配置/checkpoint、G1～G7保持；G8=false | entry.json、review.json |

JSON与测试日志均在`artifacts/stage8b_idle_audit/`。报告见`STAGE8B_IDLE_DIAGNOSIS.md`。

入口：`tools/audit_stage8b_idle.py`、`tools/diagnose_stage8b_idle.py`、`tools/intervene_stage8b_idle.py --aggregate`、`tools/trace_stage8b_idle_initialization.py`、`tools/finish_stage8b_idle_audit.py analyze`与`review`。单动作干预支持独立case评价进程，不改变随机trace；不调用训练入口。

研究结论限定于冻结模型、两个原seed与6episode预算的已验证结构。停止新增网络或训练；后续只整理证据、机制/适用边界及题目/贡献表述。
