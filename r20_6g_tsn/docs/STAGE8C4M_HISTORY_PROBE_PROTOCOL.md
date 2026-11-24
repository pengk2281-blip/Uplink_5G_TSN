# History probe补充合同

该补充在225回放完成、已知AG为0之后建立，是**事后解释性诊断**，不是新的准入门槛或模型选择实验。
不得用其预测成绩推翻缺乏AG/AH的No-Go。

仅使用4M C0公开decision log，以每16个decision取1个进行确定性稀疏采样。
模型为一个固定ridge回归（标准化、ridge=1、intercept不惩罚），没有搜索。
Instantaneous为当前public聚合：合法候选数、H/当前债务及已释放M/N摘要。
History为相同输入加已释放反馈产生的64样本window和EWMA估计。
Instantaneous本身的Z/Y与M/N已经包含历史，因此不叫“无历史state”。
禁止绝对时钟、切换时刻、regime ID、真实p、未来arrival/feedback作为feature。
真实当前p只作为离线标签；模型不控制G4、不保存policy checkpoint。

Validation 1：四个业务父配置整组leave-parent-out，包含该父配置所有3个regime/tape。
Validation 2：leave-channel-transition-pattern-out，分别保留low-high-low或high-low-high全部trace。
测试组不参与标准化/拟合。只报告p MAE、nearest-regime accuracy、EV，不预测动作或未来价值。
EWMA/滑窗系数与gate均继续使用先前预登记值，无事后修改。
