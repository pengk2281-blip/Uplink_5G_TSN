# 因果跨流机会图与干预核查

## 图定义

节点是flow，包必须已生成、非pending、仍有尝试次数。每flow收集同一窗口内
满足ready、capacity、CQF/deadline的公开UL占用envelope。集合交集非空则建立
无向direct边；使用连通闭包保留通过第三flow传递的影响。
包括后续retry可能占用的公开机会；不使用未来失败、arrival、DP Q或true O建边。
本冻结域相邻无线产出已排除CQF并发，不能人为制造TSN拥塞边。

图是potential-interaction上界，不保证每一边在每一根动作上实际有影响。
727状态、4405个有向根动作/其他flow坐标比较：真外部性672，
false negative=0，false positive=3626。
recall=100%，precision=15.64%。
大量保守连接不能称为准确影响图；也不能据此声称已证明任意域无漏边。
在本固定无exogenous CQF、逐flow终端会计及固定续策略下，互不连通的UL资源
集合支持无服务外部性的结构推理；扩展gate/background后必须重审。

## 预登记第三流干预

两组三流geometry，每组固定A/B packet、Z/Y与公共根动作，仅改变C的ready、
attempt或deadline机会关系。8个干预；先生成标签后单独评估，未纳入拟合。
不是从真O反推输入图。共10个非零服务变化坐标，time通道在这些Class B状态
不可用，不伪造availability准确率。

|模型|非零方向正确率|检测recall|变化幅度MAE packet|真零变化的错误响应率|
|---|---|---|---|---|
|full|70.00%|100.00%|0.03219|65.79%|
|residual|80.00%|100.00%|0.07024|100.00%|

没有模型达到90%方向门槛。数值响应不能替代正确外部性方向。
存在pooling响应≠精确因果解耦；pairwise消息也不自动保真。
优化exact在这些坐标保持Fraction真值，近似未认证。

模型保留共享flow encoder、图消息求和和公共EDF优先级，没有flow编号特征；
排列测试通过。编号变化若改变真实EDF tie priority就不是同一物理控制问题，
本测试仅置换flow数组，保留semantic packet priority。
