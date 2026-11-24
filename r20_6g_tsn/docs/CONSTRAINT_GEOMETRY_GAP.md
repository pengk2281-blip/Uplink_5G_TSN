# Debt、margin与threshold的几何差异

原始递推与目标分别为：Z+= [Z+M−εN]+；J_Z=ΣZ²/2；J_M=mean positive miss-ratio excess；J_S=satisfied flow ratio。
geometry_counterexamples.json保存两个完整历史、原始Z递推和精确单机会两分支概率树。

第一例：A已释放N99/M21/Z1.2，B N9/M2/Z.2。原始债务偏好A，曝光条件化控制和SLA目标偏好B。
给同一个当前服务机会，在同样.9成功概率下，两动作期望总服务都.9；J_Z最优A，J_M/J_S最优B。
第二例：A N99/M25/Z5.2，B同上。margin与B6仍偏A，但threshold满足目标偏B，揭示B6的不充分性。
相同Z=0和相同miss ratio=.2，N5与N100的新增结果敏感度却分别1/6和1/101。

这些是数学/决策非冗余反例，不是新queue递推，不是VQ优于EWMA的性能认证，不是文献原创性证明。
raw-Z×服务忠于packet-equivalent漂移，但不等价于最小比率超额或最大SLA满足数；三种目标必须分别报告。
曝光条件化仅是控制层一个由明确势函数导出的诊断，不承诺threshold优化、全可行域最优或稳定性。
