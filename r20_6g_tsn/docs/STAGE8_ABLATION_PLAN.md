# Stage8预登记消融计划

2026-10-02，训练/查看结果前固定。

1. 核心A=PPO、B=PPO+VQ-State、C=PPO+VQ-Guidance；增加A_pad=45维零新增状态控制、C_calibrated=独立校准的反馈强度参考。不把维度/初始化差异称VQ贡献。
2. 原Stage7 pure PPO checkpoint、合同与83场景一字节不改。保留其冻结结果作为reference。为公平对照，另训练A/B/C/A_pad/C_calibrated，全部使用相同新预生成压力training dataset；**不把旧dataset训练的A与新dataset的B/C混作等预算实验**。
3. 24 episodes、每episode完整drain；4个主流packet沿用0/4/8/12 ms产生，最后deadline1ms保证26个UL步。早期加入明确的2-flow竞争与phase扰动，所有方法共用，同seed集合42/7/19、trace_seed314159。不使用evaluation IDs或结果训练。
4. hidden128×2、ReLU/LayerNorm、Adam lr.001/eps1e-8、gamma.9、GAE.95、clip.1、entropy.01、value.5、gradclip.5、minibatch32、4epochs、CPU单线程、last checkpoint全部继承纯PPO，不按结果调优。B/C只改登记的VQ输入/反馈，实际UL mask完全复用原环境。
5. sanity先在前2个独立training episodes验证，再从头同样初始化执行正式24 episodes；sanity不是部署权重。
6. 独立校准采用不同trace seed271828，不训练policy；预测结算与评估器真实结果比较仅作为离线标签。之后冻结confidence；若constant confidence只等价beta缩放，应记录不可区分。
7. 五个训练版本×3 seeds，每个完整83场景；每份重新加载再回放。冻结Stage7参考按非CPU字段复核。记录真实指标、代理违约、每flow债务轨迹、shadow queue、reward基础/反馈分解、entropy、训练return和CPU时间。以scenario-trace seed作为配对单位，且只有3条trace，不能给可靠性/广泛优越性结论。
8. sensitivity仅控制范围：w∈{.5,1,2}、s∈{.5,1,2}、initial Z∈{0,1}；队列手算/固定轨迹重放，不称重新训练后的policy敏感性。beta∈{0,.5,1,2}做相同训练预算、固定seed42的有限重新训练参考；不选best部署。beta=0必须与B参数/轨迹相同，beta=1必须与C相同。
9. G8技术链要求数学/因果/合法性/保护/三组消融/83场景/multi-seed可重复。原G8研究门槛额外要求有独立可解释的增量及可辨识信息，且排除仅变小beta；不以软件可运行自动认证方法创新。无稳定增量则G8=false，保留负面结果，不修改旧门槛。
