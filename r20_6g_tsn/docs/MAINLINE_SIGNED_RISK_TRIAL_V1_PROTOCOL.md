# 原有符号风险差分：一次18边界有限验证

2026-10-10，依据用户在完整接入预检交付后回复“继续”，只验证已冻结同一数值修复。父182项实现及60项独立预检按封存继承，不重复父预检或恢复任何已停止试验。原架构、CE/PPO/BC/B6、loss/reward/critic、VQ/Z/Y/H/O及模型保持；无训练、优化器step或checkpoint保存。

固定B4/B5/B6×seed42/7/19×checkpoint0/3，共18边界，checkpoint→方法→seed原顺序。每边界一求解，原7680状态、2996保护pair、2305参数、原归一化Adam起点、maxiter20/ftol1e-9、64参数点/24次J和128合法动作导数块保持。120秒solver、300秒单元、5400秒含准备总执行、5400秒复核、2GiB工作集及256MiB输出保持。尝试1、重试0；异常、完整性、资源或超时停止全部，正常拒绝/不收敛继续原顺序。实际求解仍使用原已预检编译批量后端。

求解仅使用父SignedConstructor：原风险公式及精确teacher G、有符号80→160位下界、固定80位导数系数、理想公共输出bias风险导数0。原完整浮点门槛、有符号完整门槛、原实际存储证书串联，不放宽严格零门槛或更改二进制采样保护。仅新的同一数值表示允许改变求解轨迹；原Native记录的callbacks unchanged描述底层后端替换范围，不能理解成此修复所有数值callbacks未变。

研究登记前冻结本协议、配置、全部执行及复核源文件；另做数据无关入口/独立oracle控制。不新增实际研究合成求解。父真实编译预检只继承。新入口以直接指令、完整父封存、预检清单及科学设置绑定，不能绕过未登记拒绝。原transaction/certificate/publish不改，certified=True、Learner.update、Adam.step及torch.save继续拒绝。

正常返回后只归档已有计算，不新增候选点/前向/导数：旧完整screen、最后有符号缓存的u/实际theta/logits/weights/完整向量/系数、缓存与最终x对应性、完整binding生命周期及原编译调用数。若旧门槛拒绝，则新最终门槛可能未运行；最后callback缓存不能冒称最终证书。新增全状态forward和风险J成本按原观察日志及计数报告，嵌套时间不重复相加。超时后的未落盘计数为下界，live内存回退未知，不能以文件hash替代。

独立复核沿用原独立7680状态Fraction argmax/G/二进制风险、policy/value损失、实际精确位移及80→160位区间证书，不重复solver。原全量proxy用独立forward/目标重算逐位核对。新风险行以另一endpoint实现和math.nextafter重算全部缓存风险行；缓存u与actual Torch theta、全状态forward/softmax、非风险行、精确风险G及固定系数逐项核对，所有状态输入映射保持。共享Decimal.exp内核及沿用原独立标量实现公开披露；实际研究J不逐元素归档，不宣称再次全列独立核对每个研究J，父全列合成检验仅支持接口，最终实际证书支持行为结果。

两道代理门槛必须都通过才允许原certificate；若旧完整门槛通过而新门槛拒绝，独立复核不能仍按旧permission断言。raw success、旧screen、signed screen、proposal gate及实际certificate分别报告。全部18单元SAFE_PROGRESS/SAFE_CORRECTION才有完整有限安全证书；全部18为SAFE_CORRECTION才支持本固定范围可靠纠错。并非长期SLA、学习效率、泛化、摊销或RL必要性证据。无最终候选、拒绝或超时均不证明全局不可行。

无closed-loop、环境重放、新O或held-out语义读取。原4N绑定例外公开保留，受影响证据不作唯一关键依据。失败完整封存，此登记关闭，不自动修改margin/步长/loss、补seed、增预算或切换算法。训练/40位置窗口、G8_original、V3及8C-5关闭状态不变。
