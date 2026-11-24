# SU键控随机重放预检v1

日期：2026-10-23  
状态：`PASS_KEYED_SU_REPLAY_INVARIANCE__ALLOW_RESUMABLE_BOUNDED_SEARCH_RUNNER`

## 1. 这一步在做什么

本步把上一轮冻结的开发随机带真正接入SU服务核。每个到达数、事件类别、接入单元、单例检测和数据TB结果，都由“随机带命名空间＋带编号＋场景＋消息/分片＋尝试编号”唯一确定，不再依赖程序先调用哪个候选、某策略消耗了多少次随机数。

这样解决的是比较公平性：两个算法遇到不同队列状态时可以查询不同的内生对象，但同一个外生对象永远映射到同一个基础随机坐标。控制器看不到原始均匀数或未来结果。

## 2. 实施与验证

- 新增无状态`KeyedSuOutcomes`，通过现有`access_unit / detected / tb_success`接口接入SU核，没有修改接入、EDF、重传、重组或CQF服务语义。
- 技术到达由同样的键控坐标产生；在中间插入无关随机查询后，消息集合仍逐项相同。
- 在冻结概率轴上，较低`p_det/p_data`的成功集合始终是较高概率成功集合的子集；更换概率不改变接入坐标。`g=2`与`g=4`保持同一基础均匀数的二分细化关系。
- 四个资源—回收单元、4条开发带和2个确定技术日历共产生32组候选—后端比较。原聚合求值器与索引求值器的消息状态、接入日志、数据日志、CQF记录及逐类计数全部一致。
- 同一候选按A→B和B→A顺序重放得到完全相同的候选专属轨迹。总计执行96次缩小技术episode重放，涉及208个跨单元技术消息实例。

本轮评价带访问、业务流量样本、业务目标、真实静态日历、控制器、优化器构造、训练和确认访问均为0。因此本结果不表示静态方法、VQ或RL有性能收益，也没有校准真实`p_det/p_data`。

## 3. 下一步及原因

失败即停止、可断点恢复的有界静态搜索执行器机制已经由后继干跑通过。检查点绑定协议/代码哈希、资源—回收—概率—场景单元、4条开发带、完整日历、精确Pareto档案和分区预算；只能在一个日历的4条带全部完成后提交，恢复时不得重复扣账或跨分区借预算。

后继同时发现正式业务单元仍不唯一：事件类在旧服务合同中是互斥场景，但静态协议写成一个聚合事件分量；事件跳数、CQF相位和CB响应等价类也没有主/敏感性执行清单。因此当前下一步先冻结有限场景清单，不能直接后台启动长搜索或把技术示例坐标当正式主点。

机器合同：[jf_r20_vq_su_keyed_replay_preflight_v1.json](../configs/jf_r20_vq_su_keyed_replay_preflight_v1.json)  
实现：[jf_r20_vq_su_keyed_replay_preflight_v1.py](../research/jf_r20_vq_su_keyed_replay_preflight_v1.py)  
机器结果：[results.json](../artifacts/jf_r20_vq_su_keyed_replay_preflight_v1/results.json)  
测试：[test_jf_r20_vq_su_keyed_replay_preflight_v1.py](../tests/test_jf_r20_vq_su_keyed_replay_preflight_v1.py)

执行器后继：[THESIS_JF_R20_VQ_SU_RESUMABLE_RUNNER_PREFLIGHT_V1_20261023.md](THESIS_JF_R20_VQ_SU_RESUMABLE_RUNNER_PREFLIGHT_V1_20261023.md)
