# O近似安全界：区分数学、统计和经验

## 数学坐标范围

对当前已知、非pending radio packet，flow i有A_i个已ACK；未ACK packet p最多
r_p次剩余尝试。公开iid失败概率为q。即使忽略争用，也不可能成功超过1-q^r_p。
因此：

    L^X_ai = A_i + (1-q) * 1{根动作a发送flow i}
    U^X_ai = A_i + sum_p (1-q^r_p)

未来合法机会不足时这个上界可能松，但仍有效；无可达packet可进一步取0。
对有效Class A time通道：0 <= U_ai/T_i <= (end-t)/T_i。
Class B/unsafe time没有Y约束坐标，用mask表示而非真实U=0的物理声称。
终端解析域用exact坐标，interval退化成点。727状态逐坐标核对无越界。
这些是对公开模型的概率积分结果的确定界，不是对真实随机delivery的保证。

## Guidance interval（不能混合单位）

使用absolute action rows：

    Gabs_a = sum_i Z_i X_ai - sum_ClassA (Y_i/T_i)(U_ai/T_i)

Z单位packet debt，Y单位tick debt；Y/T与U/T均无量纲。与原delta guidance
相差同一个idle baseline，因此排序相同。非负债务下：

    L^G_a = sum Z_i L^X_ai - sum (Y_i/T_i) U^(U/T)_ai
    U^G_a = sum Z_i U^X_ai - sum (Y_i/T_i) L^(U/T)_ai

若L^G_a > max_{b!=a} U^G_b，可在未知true O时认证唯一最优动作。
component dominance只能证明不劣；债务权重0时严格物理差异可能仍是G平局。
本开发域宽范围没有新增严格interval赢家：唯一H145、解析19、exact fallback16。
有效界的存在不等于实际足够紧。没有把这些松界包装成低成本通用证书。

## 排序误差的充分条件

若所有action的|Ghat-G|<=e，则exact top gap gamma>2e保证top1不变；部署时不能
读取真实gamma。可用Ghat_a-e_a > max_b(Ghat_b+e_b)，前提是e_a/e_b本身有效。
坐标误差上界eX/eU若成立，则eG<=sum Z_i eX_i + sum(Y_i/T_i)eU_i。
Idle-relative误差若分别预测idle需要额外考虑相关差值，不能偷用absolute界。

## 三种证据的强度

|类型|本轮是否建立|范围|
|---|---|---|
|数学确定界|是|known cohort、固定iid模型、无exogenous CQF、合法report观察|
|统计概率界|否|没有独立exchangeability/coverage论证；group CV不能冒充认证|
|经验calibration envelope|是|training-side maximum observed error，无域外保证|

三级决策里经验envelope用于fallback试验，但未授权安全部署。
16个开发multi-action非解析窗口全部fallback；teacher168个同类窗口全部fallback。
near-tie不强迫网络选唯一赢家；高风险失败由exact处理。计算账已包含此代价，
未满足20%节省。认证集未解析，V2未生成，无policy checkpoint更新。
