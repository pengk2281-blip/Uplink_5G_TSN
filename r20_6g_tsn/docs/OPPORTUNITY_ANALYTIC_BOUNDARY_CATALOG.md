# 解析边界目录（Stage 8C-4G）

## 可一般化的边界

令H_now/H_skip在同一公开完整日历上计算，packet必须已生成、feedback已释放。
单包合法路径满足ready、UL容量、feedback+preparation、CQF严格下一gate及deadline。

|边界|严格条件|能够解析的内容|不能据此推断|
|---|---|---|---|
|最后成功机会|H_now>0且H_skip=0|H硬保护；若全部已知packet都如此或不可达，root之后无已知服务|只看root候选不能证明所有未来服务为0|
|最后保留重传余量|H_now=2且H_skip<2|原H tier保护|不能独立求每flow容量后拼接|
|共享最后UL|全部非pending radio packet的H_skip=0|X=初始ACK+(1-p)×被选flow；U用good/bad两branch真实时间积分|不代表所有竞争packet能同时交付|
|CQF截止切分|delivery=nextGate(end+decode+forward)+cycle|deadline<delivery则物理不合法；相等可达|不能把等号归为drop|
|deadline crossing|整数deadline比较、已知事件顺序|合法性与终端known miss时刻|不读取未来TB确定真实miss|
|单合法候选|physical/H mask仅一个true|无需O排序，直接保留H结果|未计算的O向量不能声称与teacher相等|
|严格等待价值|需证明idle优于所有服务动作|本样本域未找到严格idle优势；旧idle_wait是G零权重平局|不能因此普遍删除idle或宣称wait无价值|
|向量dominance|全部X_a>=X_b且全部有效U_a<=U_b|对非负Z/Y，G_a>=G_b|零权重时不是严格唯一赢家；不可比较向量不能按单坐标决定|

## 终端边界是完整向量计算

全部known H_skip=0时，每个root服务动作仅分成功/失败；后续不可能有已知合法
服务。将该分支状态的所有已知deadline、已知first_missed_deadline和及时delivery
按原次序积分到同一end，得到exact U；Class B/unsafe time仍mask。
这里没有把U误设为0，也没有裁掉超出四UL服务窗口但属于已知记账期的deadline。

覆盖：development132/180、teacher16/464、core5/9、supplement0/64。
原4个开发错误全部属于这一一般化边界，并被完全修复。此为解析计算结果，
不是训练改进证据。没有按四个packet ID做patch。

终端边界下send相对idle不降低其他flow的服务，且本flow及时恢复不增加U；
在适用域可建立weak dominance。当前H允许的packet-vs-packet通常不可比较，
因此不能把dominance包装成一种普遍高债务排序。

## 操作性分解与边界限制

local：隔离单flow、相同calendar/end/forced root和固定H-EDF续策略的向量。
boundary：满足上述终端条件时用完整解析向量减local，否则为0。
interaction：exact-local-boundary。每个状态重建恒等式成立，没有重复计数。
初始ACK和时间baseline已经包含在local，不再额外相加。

这是一种明确定义的、依赖续策略的分解，非唯一物理归因，也不是Shapley值。
local本身以小规模单流精确推演获得，并非所有状态都有无成本闭式表达；其成本
已进入residual的完整接口。identity成立不等于residual更容易学习。
