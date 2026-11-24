# 原行为约束修复：实现与一次有限验证

用户回复“继续”，承接已完成设计及明确下一步。只执行设计Stage B；原40位置训练窗口、环境闭环和认证开发仍不开放。原设计封存目录及全部旧No-Go不修改。

原设计中唯一SLSQP、原Adam归一化初始化、maxiter20、ftol1e-9、64参数求值、24Jacobian求值、实际位移5%—100%、理想softmax和实际二进制名义权重双风险、原policy/value目标与精确greedy全部继承。前瞻行为合同只用于本次独立试验，不能改判旧margin候选。

18边界顺序固定cp0/cp3→B4/B5/B6→42/7/19。复用原完整bundle和checkpoint；每压缩数组每worker只解压一次。7680条、2996对、原critical与配置标签均保持。不重放环境、不采集teacher/O、不增加数据、架构、loss或seed。

原batch损失及梯度在临时参数上重算并与封存值核对，原Adam提议和moments重构核对。B4的原value提议独立计算；BC/B6无value更新。网络Jacobian使用原Linear/Tanh链式解析导数，保留原present pooling；实施前用同一原网络的无研究数据张量与autograd独立核对，零读出与非零读出均覆盖。

仅可代数证明恒等的风险约束不进入数值solver，例如全部合法G同值或高regret集合空；仍在全7680证书中检查并计数，不删原critical记录。所有非恒等行及动作见证均进入同一个solver调用。真实有限证书使用原float64存储候选参数再次前向的logits与softmax权重，不用solver残差作为通过证据。

真实事务适配在独立模块实现，原Learner源文件不修改。覆盖policy/value参数、buffer、grad、requires_grad、模式、optimizer state/groups/defaults、Learner计数/配置、两类局部RNG和Python/NumPy/Torch全局RNG。无研究数据故障注入覆盖在policy/value/optimizer/RNG/计数发布各阶段出错后的完整恢复。实际边界验证只检查临时提议并执行拒绝/丢弃，不向研究live Learner提交；通过也不能自动开始训练。

采样计划复制原rng，生成两epoch各20位置，核对首个idx/ids/BC第二组及入口尾状态。失败位置不得重抽；外部audit保留attempt、拒绝及资源使用。真实环境action_rng在有限验证中不消费。

准备和设计检查分别限于120秒及总执行5400秒；cell300秒、solver120秒硬上限。父监督器按已创建worker PID监控工作集2GiB及phase时间，超限只终止自己的worker。solver阶段时间包含callback与Fortran工作；不能仅依赖callback计时。输出256MiB。资源、绑定、实现异常或超时即停止整个试验；正常返回但不收敛的solver状态保留并继续其余注册cell，不自动重试。

实施前按已安装SciPy原SLSQP工作区公式核算内存，公开workspace/Jacobian估计及实际峰值。预算可行性未知，不能因首个cell受阻就改算法或降低保护数量。若worker被终止，最后phase计数为已记录下界，不伪造完整求值数量。

一次独立复核预算5400秒；source、数据绑定、布局、原提议、采样与所有完整候选逐条核对。独立候选风险实施使用独立标量Decimal上下界及Fraction动作/G/二进制名义权重，不直接采信primary分类。共同Decimal exp底层依赖如实披露；独立有理Taylor反例检查继承63项设计凭证。若没有正常最终候选，只能审查停止凭证和实现，不补造行为成功。

交付状态严格区分：实现检查完成、完整18边界有限证书通过、正常求解未获证书、资源/数值/完整性阻断，以及未执行cell。SLSQP非收敛不证明数学不可行。原G不是全局长期价值，有限teacher状态证书不是闭环SLA收益。

G1～G7=true，G8_original=false、G8_claims_closure=true；Learning/Amortization/Closed-loop Benefit与RL独立必要性false。无V3、正式8C-5、训练窗口或认证开发语义访问。历史4N绑定例外保留。
