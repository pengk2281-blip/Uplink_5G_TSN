# 信道感知profile：正式业务Stage 1独立入口审查

日期：2026-10-25  
判定：`PASS_INDEPENDENT_ENTRY_AUDIT__ELIGIBLE_FOR_SEPARATE_NO_TRAINING_STAGE1_AUTHORIZATION`

## 1. 审查目的

比较器定义和1200秒成本门通过后，仍不能直接把业务矩阵视为就绪。本轮以不读业务终点的技术反例检查四个入口：

1. 无线成功/失败是否唯一地映射到ACK、网关入口和CQF交付；
2. epoch `t`的决策是否只在`t+1`生效；
3. `Z_c(t+1)=max(0,Z_c(t)+rho_c A_c(t)-D_c(t))`的算术和事件准入语义是否闭合；
4. 开发、Beta探针、Poisson控制与技术夹具是否分离，评价/确认集是否仍为空。

## 2. 无线结果—ACK—CQF映射

审查使用两个只用于触发分支的技术控制，不将其解释为部署概率：

- 强制无线成功概率为1：273次尝试全部成功，产生273个网关入口和273个完整CQF交付；
- 强制无线成功概率为0：283次尝试中有131次重试并形成131个终止失败，网关入口、CQF服务和完整交付均为0。

这两个反例说明无线结果不会绕过ACK门伪造CQF交付，失败路径也确实执行重试和终止。它们不证明绑定EESM曲线的物理精度；该精度边界仍由既有CBS双侧稳健包络约束。

## 3. 因果、VQ与数据隔离

- bootstrap动作只用于epoch 0；后续应用动作与上一epoch的决策逐项相等，一期提前量精确成立。
- 正债务和零投影两个算术反例分别得到3.4和0；负债务、`rho`越界及负到达/交付会被拒绝。
- 周期类`A_c`只接受已知释放数，事件类只接受新登记需求，未报告事件到达被明确排除。
- 开发、Beta探针和Poisson控制的namespace唯一，其tape集合两两不交；技术夹具namespace不与它们重合；评价和确认tape仍为空。

## 4. 结论与边界

当前已具备另行授权无训练业务Stage 1的技术条件：动作、比较器、服务映射、因果提前量、VQ算术、数据隔离和全成本门都有独立可执行证据。

“具备授权资格”不等于“Stage 1已通过”。本轮没有读取业务终点，也没有证明自适应价值、VQ增量、学习价值或RL增量。下一步应先将冻结协议、补充合同和当前实现哈希写入单次执行授权，再建立具有原子检查点和1200秒停止的正式运行器。在运行器缩小端到端预检通过前，不访问业务带。

## 5. 证据入口

- 审查合同：`r20_6g_tsn/configs/jf_r20_channel_aware_profile_entry_audit_v1.json`
- 审查实现：`r20_6g_tsn/research/jf_r20_channel_aware_profile_entry_audit_v1.py`
- 针对性测试：`r20_6g_tsn/tests/test_jf_r20_channel_aware_profile_entry_audit_v1.py`
- 机器结果：`r20_6g_tsn/artifacts/jf_r20_channel_aware_profile_entry_audit_v1/results.json`
