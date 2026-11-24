# 全关系模型真实连续安全纠错窗口 v1

2026-10-14。构造器v1.2完整准入passed为前提。旧29窗口未执行，旧600秒接口超时和证书类型失败继续保留。本轮开始一次真实全非线性研究SLSQP窗口，结果不代表原G8通过。

同一影子B4、seed42、全关系7053保护池及已封存generation0真实32决策批次，lambda=1、原PPO/CE/value_coef/Adam均不改。尝试两批，后批必须重新运行当前实际政策的新32决策轨迹，oldlogp/旧value/优势/targetv来自同一新轨迹，采样profile O调用0，完整FLUSH，尾后标签优化/参考各32核对。不将旧29数据重新签名或重算oldlogp来掩盖采样政策改变。

两批合计最多16尝试，共享200迭代、1000参数评价、1000完整J、1000标量调用，研究solver钟7200秒自第一个构造器开始，worker7500秒、3GiB、128MiB。阶段、候选和批次之间不重开上限。完整7053池加后批32为7085，不截断；表示行实际须<=6467。若首批失败且预算尚有余，仍收集并诊断第二批；迭代用完则后批明确NO_SOLVER_BUDGET，不能算更新完成。硬时间/内存终止时如实报告未执行部分。

当前批固定前16minibatch和16 teacher样本，不反复重抽直到容易通过。固定原始target持续求解，终点20ftol保持，先前目标保持。全4529隐藏与读出参数共同参与；从原Adam内部种子开始，不把16维固定末层方案代替全网络。原完整greedy/mask/H/last/retry/期望与高风险理想概率/实际采样权重、原loss/value loss、精确范数上下界及存储重算门槛均保留。min装配非光滑性不假定收敛。

真实PPO来源区分“采样generation”和“当前更新generation”：同一批可作多步优化，但oldlogp保留实际采样参数不重锚。每次Source验证保存rollout_theta/value的架构签名，逐记录单状态推理重算其实际采样logp；当前generation另绑定完整learner/RNG/Adam/current参数。第一个包须与generation0源提案逐值一致。假证书、复制approval、重新封装step、已消费来源必须拒绝。实际获准候选才测试policy半安装故障回滚和重新采用，未获准时不冒充rollback覆盖。

每个候选存储参数后重推理完整池与loss/value，再由原有限证书实现判定；permission同时要求原生求解资格、全部raw/signed/精确norm/objective、SAFE_PROGRESS或SAFE_CORRECTION、当前目标严格增长和保留目标余量。仅影子实例采用，生产模型和正式训练checkpoint发布0。保存源/预测矩/原生请求事件/候选/证书/采用或拒绝完整数据。无错误保持明确标hold，不认定为学习更新。

后批是否来自实际采用后的新generation必须根据记录判断；首批无采用则后批仍是generation0诊断，不冒充连续采用。独立研究审查仍需单独完成；BC/无回报监督公平消融、独立校准及分析原创性尚待，不宣称本窗口功能成功即G8通过。
