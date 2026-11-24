# 原VQ引导RL更新：约束表示适配实现与预检v1

本阶段落实已通过154项检查的约束表示设计。只增加独立适配层，不修改原Learner、原完整构造器、原worker/certificate/reviewer或旧封存目录。预检采用固定合成数组及原模型结构，原有seed42初始化；不是新增development场景、seed或训练数据。研究网络/checkpoint、真实optimizer/backend、teacher、环境及认证语义访问禁止。

## 数值与映射接口

RepresentationConstructor继承冻结TimedConstructor/StreamedConstructor。完整values/J仍由原函数执行，原状态、参数、present池化、128合法动作块及9位置归约保持。只有同critical状态唯一正regret且原high存在时，省略expected的solver表达；所有其他行保留。绑定cell、原theta/delta/logits、原batch/元数据和原函数来源，布局求解前固定。每次回调验证绑定及固定映射，完整数组不变，保留行私有副本缓存仅保留最新点。完整原计数口径不变；映射/验证/复制时间在原预算内。

真实调用必须7680状态、2305参数及原trial设置逐项一致。合成预检明确标为synthetic，元数据含合成来源标记；不能冒充真实样本。预检不得创建研究RUN目录。未来真实context必须独立登记文件、完整来源绑定、预检封存哈希及直接用户指令齐备；本阶段不提供execute入口或登记真实试验。

仅在原minimize入口包装原约束fun/J，目标、起点、梯度、SLSQP版本/设置/预算均不覆盖。原计时包装、SciPy打包及后端观察沿用。表示数组形状随固定映射变化，数值轨迹可能变化，不要求与原SLSQP有限路径相同。每边界仍一次solver，无替代构造/回溯/重试。完整describe保留原行数和原保守工作区估计，另标表示行数与静态工作区；不冒充实际内存/提速。

## 最终筛查与原执行器接入

正常solver结果原样记录为raw_solver。success=false不生成候选；success=true仅对唯一返回x进行原完整values复查，并经原点数/时间检查。全行有限且>=0才允许原worker候选分支。负的省略expected配非负保留high、非有限或绑定损坏抛完整性错误；正常全约束失败拒绝本单元，不改变raw solver状态、另选x或重试。

原worker的solver.success字段在适配context中明确标为proposal_branch_gate：若完整代理筛查失败，该分支为false，同时保存raw_solver.success=true及REJECT_FULL_PROXY原因。原status/nit/nfev/njev/fun/x不改，完整原结果在独立screen文件追溯，不把此情况称为原solver不收敛。正常拒绝无实际安装/原证书/原proposal archive；最终raw x及全原代理向量另保存一次，只用于复核，不是checkpoint或训练更新。

原certificate调用前再次核对cell、基线、唯一x及完整筛查，确认theta_after来自原shadow实际存储路径。原certificate函数仍原样执行；其SAFE_PROGRESS/SAFE_CORRECTION条件、全7680状态、H、理想/二进制风险、实际位移与独立policy/value损失均不改变。原2996 pair与1e-10 margin完整报告。此阶段context给出的正路由仍为待独立数值复核，不授权live发布。

原真实事务拒绝入口保留，certified只允许false；Learner.update、Adam.step、torch.save被阻断。context正常或异常退出恢复全部全局函数引用；追加式文件只新建/追加，不用替换式状态写入。实际强制终止后内存未知必须保留限制，合成正常/异常快照一致不替代该事实。

## 固定预检及独立复核

主预检采用B4/B5/B6×零/非零读出，65条固定合成状态、每组原起点和固定半径点；核对完整原values/J逐位、精确行切片、全部2305列、缓存及原计数。合成fake optimizer/backend检查目标、起点、设置、打包及可观察数组；真实minimize/编译backend和checkpoint加载被禁止。另在4状态合成例上检查context、完整筛查成功/失败、异常传播、原certificate调用及事务拒绝。不得根据结果换例或改成功阈值。

独立复核使用原独立fixture与自动求导图，不导入主fixture或主行映射算法，独立重建每条expected/high/witness及同状态蕴含；导数比较沿用已冻结1e-10/1e-8，实际solver完整代理门槛仍无任何容忍。原worker证书在合成小例中只证明调用/数值接口正确，4状态不能宣称7680状态证书通过。

核对原追加式状态/事件、正常与异常恢复、跨边界/基线/metadata/映射损坏拒绝，以及success不等于安全接纳。主结果先封存，独立复核重算，不直接采信主摘要。合成后端返回成功只用于接口分支测试，不表示真实可行、收敛或纠错。

先冻结源码/config/本协议，一次主预检180秒、一次独立复核180秒、16MiB输出。任何失败保留failure并停止，不覆写、调整或自动重试。继承原合成120秒监督接口证据，不重新等待一次无信息增量的长阻塞测试。

通过后状态仅为“适配预检通过，真实有限试验尚未执行”。未来另行登记仍直接读取原18边界、120/300/5400秒、maxiter20/ftol1e-9、64参数点/24导数、2GiB/256MiB、重试0；原独立数值证书复核与新增表示/完整筛查复核必须一起完成。旧0/18停止目录不重启、不补齐。

G8_original=false、G8_claims_closure=true，四项收益false；训练、40位置窗口、认证开发访问、V3及正式8C-5继续关闭。当前只完善原6G-TSN/VQ/H/O指导原RL的有限更新接口，不引入新的RL方法或创新方向。
