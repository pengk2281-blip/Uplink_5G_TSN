# Virtual-Queue Startup Lag假设审查

预登记操作定义：首次多动作竞争后前8个已释放结果中均没有最大raw-Z优先，且首次最大Z晚于session中点。
符合次数：0/18。早期缺少最大Z的窗口=127/273。
首次严格最大Z：约4.25026～13.25026ms；首次实际服务约4.25026～5.67891ms，远早于160/320ms会话结束。
详细Z/N/M、初次优先/服务、剩余包数见analysis.json startup。剩余包数是private离线标签，不进入调度器。

**本轮不支持“Z尚未积累会话就结束”作为主要解释。** 小范围启动延迟存在，不等于主失败的长时间尺度迟滞。
E1证据弱；E2受到数学反例和唯一曝光控制律的跨配置改善支持；E3有合同语义问题但没有通过修改字段做实验。
当前总会话曝光actor未知，不能伪造有限session contract；无需新增Class C。
反射VQ丢弃负债务信用、packet计数与finite-ratio目标不同，见STAGE8C4K_EXPOSURE_BOUND.md。
