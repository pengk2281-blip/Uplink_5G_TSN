# Stage 8C-4J：SLA可行域与RL学习区诊断

课题：《面向6G-TSN混合流的虚拟队列引导强化学习调度研究》。
G1～G7保持true，G8=false。没有policy更新、训练seed/episode、参数搜索或认证集语义访问。
本轮是事先登记的业务负载扫描，不是Prospective V3。旧V2、83场景、H/Z/Y/O、业务合同、内核及checkpoint不变。

## 26项正式回答

1. Γ用平均miss与time-unavailability相对各自SLA预算的最小归一化余量；报告因果见证Γ_L与必要容量Γ_U，非完整全局距离。

2. 51点：A0/1/2×B0/1/2/3除空，三arrival相位，33常开+18有限B会话，1280ms。业务合同和无线协议均未改。

3. F12/B4/I35；逐点位置见可行域表。错峰、低负载有F，A1B1同相位和320ms短B为B，同相位多A/全开三B等为I。

4. Interior Feasible存在，有有理化因果联合服务见证，非靠启发式好结果判定。

5. 严格SLA-FNT存在：F中3点、B中4点；另三个F只有worst-flow终点分离。预登记分离统计10点保留，但不等于RL Learning Region。

6. DFR F=4.39128%，B=8.02734%，I=8.02567%。

7. 确认ALW2个，都在同一个F配置；B样本0，I未因果标注。样本131根/822完整后缀。

8. ELR不是总体精确值：F确认下界0.00651%、宽框上界6.93034%；B0～15.57617%；I未识别、结构上界25.59710%。

9. 两ALW为联合机会/重传冲突，worst改善0.3125pp；没有SLA excess/满足比例/time的改善。

10. 不同冻结规则在10个FNT点有三CRN稳定worst/SLA分配差异，不代表统计认证。

11. Z+H相对H在10点有稳定worst改善；没有证明Z胜过普通历史统计，也不是RL增量。

12. Y相对Z：F/B终点完全相同，本网格未识别独立availability性能价值；不否定其约束语义。

13. O相对Z/Y+H：F/B终点相同；F第0序列14次动作改变不能作为独立性能增量。

14. 主错误为常开流满足、有限会话高失期；raw packet债务与最终比例敏感性不同，且会话结束后无新包偿债。

15. 整体错误的可控性有容量见证与规则分离支持；单根安全可修复性只确认两处，宽框未闭合。

16. 两确认ALW在三CRN同方向；重复会话规则差异也同方向，但其单根因果修复尚未证实。

17. 当前观测含合法历史margin等；两稳定标签仅一个配置，外配置预测N/A，不能判断信息足够或不足。

18. 有重复会话分配问题；尚无跨配置重复ALW形成可学习长期任务。

19. margin+H已大幅降低worst，但未完全满足全部F点；简单rule是否足够仍未证明，不能径直要求RL。

20. 五项未同时满足：Need/Freedom有必要证据，Controllability/Predictability未过，Scale未知。

21. 发现FNT候选，不存在已认证的RL Learning Region；未认证不是不存在的反证。

22. 不允许建立V3：学习区门槛未闭合。

23. 如果以后允许V3，从全网格固定覆盖F/B/I并含常开/有限会话/相位，不能只留正向点。

24. 若获准，RL仅学习结构规则未解决的长期混合SLA协调；当前无正式目标，不训练。

25. 第二创新点目前只能陈述结构化VQ/H/O机制与可行域/分配分析；RL增量仍属研究目标。

26. G8=false；G1～G7由保护和正式凭证独立复核，认证集未使用。

## 工程核查

新增38项；本轮fresh 341项全部通过；测试inventory 900。
未重跑含训练smoke的全inventory，不表述“900项本轮全跑”。原303项无训练检查+38新检查逐模块独立执行。
首次诊断中top-two tie误写成all-actions tie、prefix日志计数误当业务差异已修正，未改抽样或规则。
初次测试的相位L参考与模块累计内存错误完整留档；隔离模块仅改变测试进程生命周期，未改断言或门槛。
全51点结构普查恢复原B4动作/事件hash和业务metrics完全一致。

主要文档：SLA_FEASIBILITY_REGION_MAP、FEASIBLE_NONTRIVIAL_REGION_ANALYSIS、
ACTIONABLE_LEARNING_WINDOWS、STRUCTURED_POLICY_GAP_IN_FNT、RL_PROBLEM_ADMISSIBILITY_REVIEW。
正式完整性以artifacts/stage8c4j/review.json及evidence_manifest.json为准。
