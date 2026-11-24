# 阶段8最终机制与一次匹配训练：执行索引及进度补充

2026-10-03。此文件补充已有冻结执行索引和进度，旧文档/凭证不覆盖。

## 正式状态

- G1～G7继续有效，G8=false；没有进入后续阶段。
- 现行题目和开题DOCX未修改；三层结构是拟创新框架，不是已认证三项创新。
- shadow退出核心，本轮未新增shadow机制；旧R16条件正结果及R20负结果保持原样。
- 用户明确授权Go后执行一次匹配训练；已完成L0/L1/L2-Z/L2-E/L2-C，seed42/7/19，每组48episode。
- 旧PPO31、83正式场景、旧checkpoint、原R16及3124项保护绑定无变化。
- 新增26项机制测试；常规发现与正式runner均为447项通过。
- 104场景（83正式+21压力）×15个checkpoint=1560次主回放，通过公共环境、reward、整数时序检查。
- 111105个决策窗口由独立整数/分数计算复核。30次checkpoint重加载对照逐结果一致；没有声称做15次完整重训重复。

## 机制与结果

H_now/H_skip保护即时名义成功和一次失败的补救时序；Z为ACK因果代理长期违约债务，跨包/周期保留、episode reset0。
三历史组采用同35维结构、同有界先验、同真实基础reward和预算；L0/L1历史槽零填充，L0不是旧PPO31。

Z相对L1的压力最差流失期率变化为+9.642857/0/−3.958333百分点，按期包数−8/0/−13；正式集按期包数0/−2/+2。
没有稳定独立增量。数学状态及实际策略响应成立，公平/尾部收益未被认证，不加训练预算或改变场景修理结论。

推荐正文身份：RL with Virtual-Queue-Based Long-Term Constraint State（明确代理标签），强名称只保留为研究题目/假设。
若后续继续，先审查目标函数与逐流约束是否一致；本轮不新增目标、reward、训练或开G8。

## 事实基线与复核入口

| 内容 | 文件 |
|---|---|
| 训练前合同与创新表述 | STAGE8_CONSTRAINT_FINAL_CONTRACT.md |
| 完整结果、负反例、命名与后续条件 | STAGE8_CONSTRAINT_FINAL_RESULTS.md |
| 唯一训练/评价配置 | ../configs/stage8_constraint_final.json |
| Go、数据和源冻结 | ../artifacts/stage8_constraint_final/precommit.json |
| 每组seed权重/日志 | ../artifacts/stage8_constraint_final/training/ |
| 固定训练数据与压力数据 | ../artifacts/stage8_constraint_final/training_dataset.json、stress_dataset.json |
| 全部公平回放/主评价 | ../artifacts/stage8_constraint_final/evaluation/ |
| 主统计 | ../artifacts/stage8_constraint_final/analysis.json |
| 逐流、恢复、理论窗口上界 | ../artifacts/stage8_constraint_final/supplementary_analysis.json |
| 训练后固定状态历史反事实 | ../artifacts/stage8_constraint_final/trained_policy_counterfactuals.json |
| EWMA无限精度与float32适用边界 | ../artifacts/stage8_constraint_final/history_precision_audit.json |
| 全部测试日志 | ../artifacts/stage8_constraint_final/ordinary_tests.txt、formal_tests.txt |
| 技术审查（非G8认证） | ../artifacts/stage8_constraint_final/final_review.json |
| 本轮报告与补充文件哈希 | ../artifacts/stage8_constraint_final/completion_manifest.json |

复核：`python -m r20_6g_tsn.verification.validate_stage8_constraint_final`。
训练入口拒绝重复启动；不执行该入口以重新选择seed或找更好结果。
Go允许本轮实验，不表示研究增量通过；技术valid=true与G8=false同时成立。
