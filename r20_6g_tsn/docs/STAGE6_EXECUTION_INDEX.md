# 当前阶段6执行记录与入口

日期2026-10-02。本轮正式进入无虚拟队列RL适配；2026-10-01旧文档“本轮不进入阶段6”是当时授权边界，已被本轮明确授权覆盖。旧G5-PAPER-v2全部绑定文件及凭证保持不变；当前执行事实由本文件、STAGE6_RL_CONTRACT及G6凭证补充，不把旧历史文字当作新禁止。

## 1. 当前产物

- 合同：[STAGE6_RL_CONTRACT.md](STAGE6_RL_CONTRACT.md)；配置configs/stage6_ppo.json。
- 环境env.py，因果输入/action/GAE接口rl/interfaces.py；optional数值后端rl_training/ppo_runtime.py与train_ppo.py。
- 训练：python -m rl_training.train_ppo；artifacts/stage6/training有dataset、seeds42/7及42_repeat、initial/last/logs/manifests。
- 公平评估：python -m r20_6g_tsn.experiments.run_stage6；原11场景×5标签，新增PPO回放11份，旧44份参考不覆盖。
- 正式验收：python -m r20_6g_tsn.verification.validate_stage6 --write-evidence；G6_tests.txt、training_review、G6_review.json。
- 下阶段完整哈希检查：verification.validate_stage6.verified_stage6()，包含目录外learning runtime；旧通用checker仅验证目录内receipt输入。

## 2. 已确认的验证结果

33项环境/优化测试通过，另有4项数值runtime绑定和就绪生命周期反例。固定first-legal策略经过新环境时，全部11case的事件、packet状态、metrics与冻结FIFO逐tick相同。反事实检验覆盖future TB/arrival、隐藏CQF及未反馈decode。

种子42和7分别24episodes、624UL decisions、96optimizer updates；种子42独立重复日志及initial/last checkpoint哈希相同。无非法动作、非有限loss/gradient或丢弃尾包；权重确实更新。前后六episode均值4.0→4.333包含不同竞争case数，不作为收敛或改善证明。仅报告小规模可用性，未比较算法排名。

PPO checkpoint在原冻结11场景全部合法运行，与FIFO/EDF/FDRS_A/B共享profile/trace/outcomes/日历/CQF/deadline/容量。PPO选UL packet，FDRS选gateway offset，两者native动作空间不同；PPO有资格成为without-VQ对照，当前不推导性能结论。

## 3. 正式状态与历史保护

G1～G5保持有效；G5仍G5-PAPER-v2，作者fidelity仍false。G6正式状态以artifacts/stage6/G6_review.json及stage_status的有效哈希为准；全量测试数与退出码记录在该凭证，不以本文件代替验收。

本轮新增37测试，计划全量278；实际最终结果见凭证。159项G1～G5绑定输入、原10源码、35 FDRS算法文件及16旧训练产物保持；既有模型/adapter/trace/旧证据未改。不为进度同步破坏旧receipt的输入哈希。

## 4. 下一阶段条件

G6=true才具备原方案阶段7迁移验证条件；G7/G8未开始。当前八阶段计划VQ在阶段8，而最新用户的未来“阶段7VQ比较”编号需要后续显式对齐。本轮不作该研究范围变更，不新增虚拟队列状态、reward、Lyapunov或constraint queue。

## 5. 回归前提修正记录

首轮裸discovery的276项中仅阶段2历史not-ready绝对断言失败。代码/文档复核表明legacy的17字段只是tracking，实际合法readiness来自独立study_profile及G5；不是填零启用了训练。

正式runner为python -m r20_6g_tsn.verification.stage6_regression：为唯一历史断言显式提供内存G5关闭前提，原断言照常执行；新增canonical/填零tracking在当前G5开放与关闭两组反例。原测试/生产checker字节未改，无skip、无磁盘gate改写；原始失败证据保存并入G6绑定。裸discovery仍含不适用的历史绝对断言，不将正式runner的通过混称裸discovery通过。
