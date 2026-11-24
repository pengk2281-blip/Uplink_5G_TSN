# 候选X E1-A：二期选择性标签信息价值协议

日期：2026-10-21  
状态：**执行前冻结**  
范围：精确符号Bayes筛查与无权重有理网格；无随机业务、无部署参数、无环境实现、无训练。

## 1. 唯一问题

候选X的E1-S已经闭合“启用EarlyInfo才得到预测—真值标签，fallback没有反事实预测”的信息结构。本轮只检验：当第一期W即时收益`pG-K`不为正时，未来标签价值能否使两期Bayes最优动作改为启用。

存在信息价值不等于RL价值。若两期最优动作由闭式Bayes指标完全给出，本轮应保留机制结果并停止最小X的RL主张。

## 2. 冻结最小模型

- 完整端点增益`G>0`沿用W；按`G`归一化，令`r=K/G`；
- UE预测的未知正确率为`theta in {theta_L,theta_H}`，`0<theta_L<theta_H<1`；
- 当前belief为`pi=P(theta=theta_H)`，预测正确的先验均值

  \[
  m=\pi\theta_H+(1-\pi)\theta_L;
  \]

- 两期内`theta`固定，给定`theta`后两次正确性条件独立；这只是最小可识别参数类，不是部署可靠性动态；
- 启用时本期归一化随机收益为`z-r`，并在期末观察`z in {0,1}`；fallback收益为0且不观察反事实`z`；
- 第二期是终期，按更新后的belief选择`max(0,m_z-r)`；
- 第二期权重`beta in [0,1]`保持为相图坐标，不设默认值；
- 周期流保护已由W的可准入`C=0`类继承；本轮不重新开放争用lane。

## 3. 精确Bayes量

成功和失败后的预测正确率后验均值分别为

\[
m_1=\frac{\pi\theta_H^2+(1-\pi)\theta_L^2}{m},
\]

\[
m_0=\frac{\pi\theta_H(1-\theta_H)+(1-\pi)\theta_L(1-\theta_L)}{1-m}.
\]

第一期fallback的两期值为

\[
V_{off}=\beta\max(0,m-r).
\]

第一期启用的两期值为

\[
V_{on}=m-r+\beta\left[m\max(0,m_1-r)+(1-m)\max(0,m_0-r)\right].
\]

本轮的目标见证必须同时满足：

\[
m-r\le0,\qquad V_{on}>V_{off}.
\]

令

\[
H=m\max(0,m_1-r)+(1-m)\max(0,m_0-r),
\]

则在myopic-off区，最小未来权重为

\[
\beta_{min}=\frac{r-m}{H},
\]

其中`H>0`且严格要求`beta>beta_min`；若`H=0`则无信息翻转区。

## 4. 完整坐标与网格用途

解析式覆盖连续参数空间。另运行一个有限有理网格作为实现核对，不作为参数分布或真实场景比例：

- `theta_L in {0.1,0.2,0.3,0.4}`；
- `theta_H in {0.6,0.7,0.8,0.9}`；
- `pi,r in {0.1,...,0.9}`；
- `beta in {0.25,0.5,0.75,1}`。

“内部见证”仅指`theta_L,theta_H,pi,r,beta`均位于闭区间`[0.2,0.8]`，用于排除正区只靠0/1端点的解释；该定义不是工业非极端标准。

## 5. 强方法与判定

1. 无任何信息翻转单元：`STOP_NO_TWO_EPOCH_INFORMATION_VALUE`；
2. 只有参数端点、`beta=1`或`r=0`附近存在：`THEORY_ONLY_EXTREME_INFORMATION_VALUE`；
3. 存在内部信息翻转区，但闭式Bayes指标精确给出动作：`PASS_INFORMATION_VALUE__STOP_TWO_EPOCH_RL_CLAIM`；
4. 本协议不得以多UE或更长时域改写第3项。只有独立来源闭合可靠性动态和规模后，才能另立协议比较UCB/Thompson、信息指数、belief MPC与RL。

## 6. 预算和停止

- 墙钟120秒；训练更新0；随机业务0；
- 全部计算用有理数，保存公式量、完整网格和源文件哈希；
- 检查全概率、Bayes鞅`m=mm_1+(1-m)m_0`和`V_on/V_off`直接枚举一致；
- 不修改M0、W、旧候选或任何确认数据；不按结果追加网格点、折扣、成本或第三期。

