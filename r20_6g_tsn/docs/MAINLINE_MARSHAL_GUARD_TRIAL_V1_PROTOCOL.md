# 完整绑定容量修复：原18边界有限验证 v1

直接授权为2026-10-11用户“继续修复传递链”。前置为完整ABI/容量双基线成本预检及MarshalConstructor接入250项主检查、97项独立复核正式通过。新输出与入口必须新建，旧120秒停止试验及所有旧No-Go保持，不恢复、重试或补齐旧登记。

固定原B4/B5/B6×seed42/7/19×checkpoint0/3，按checkpoint→variant→seed原顺序，7680状态、2305参数，每边界一次求解。solver120秒、边界300秒、总执行含全部准备5400秒、独立复核5400秒、进程2GiB、输出256MiB、64次参数/24次J/20次主迭代、ftol=1e-9、尝试1重试0。入口合成阶段180秒/64MiB；全部配置必须与原科学配置逐项一致。

新增求解实现仅采用已封存ABI保护的128MiB完整marshal2容量writer，原22字段、全状态和派生缓冲、SHA前缀、每次完整绑定、legacy生命周期、安全门控、缓存、原受保护零尾部后端及fixed baseline保持。新增TrialConstructor在第一次basis_hash后，准备阶段额外执行一次原builtin完整摘要对照，必须相同；计入原边界与总预算，不计作新研究参数点或新前向/J。每次candidate调用仍只有一个根对象审计事件，独立builtin控制额外产生一次原审计事件，如实披露。初始化校验失败则停止，不改门槛。

入口预检继承受保护试验41项，改为实际TrialConstructor并补核一次准备对照、真实完整序列化计数及无计算归档。先通过入口再创建研究登记。研究入口显式绑定新Adapter和入口清单、完整源码/二进制/运行时；不修改原入口。科研语义只读取已冻结development checkpoint与原边界bundle、metadata，不重新生成teacher O、不读held-out。

原worker与受监督循环、完整旧代理、有符号全风险、实际stored理想/二进制/greedy、范数和policy/value目标独立复核继承，不重复新点或重求解。原Grad/Adam moments核对保持，研究J不另外全列微分，合成列证据继承。另审查全部已启动边界的marshal计划/17项ABI/源码和二进制SHA；准备控制必须在solver开始前成功返回。完成边界的builtin摘要、source_basis、完整二进制检查次数与序列化次数一致；强制停止后只有事件证据，不伪造关闭记录或live恢复。

遇首失败、超时或资源上限立即停止整轮，其余边界不补齐。只完成且独立审查支持的证书可计入结果。18/18有限安全证书才通过完整范围，18/18 SAFE_CORRECTION才支持该固定范围可靠纠错；局部结果不推断全局不可行或闭环SLA。父32%/42%合成降幅不等于真实稳定提速，128MiB临时峰值可能更早OOM，不提高内存预算。

原VQ/H/O、B4/B5/B6、RL/CE/PPO/Adam、模型、loss/reward/critic、up(20*ftol)内部余量、严格零违规、旧No-Go和4N历史绑定例外保持。Learner.update、Adam.step、live发布、扰动checkpoint、环境重放、新O、held-out语义开发访问均禁止。无论有限结果如何，训练/40位置窗口、8C-5/V3及G8_original关闭，G8_claims_closure=true，不自动进入后续学习实验。
