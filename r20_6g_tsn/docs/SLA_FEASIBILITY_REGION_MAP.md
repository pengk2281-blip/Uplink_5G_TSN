# Stage 8C-4J：SLA可行域与RL学习区诊断

课题：《面向6G-TSN混合流的虚拟队列引导强化学习调度研究》。
G1～G7保持true，G8=false。没有policy更新、训练seed/episode、参数搜索或认证集语义访问。
本轮是事先登记的业务负载扫描，不是Prospective V3。旧V2、83场景、H/Z/Y/O、业务合同、内核及checkpoint不变。

## 余量、概率范围和证书

记 $S_i^\pi$ 为期望按期数，$m_i^\pi=1-S_i^\pi/N_i$，$u_i^\pi=E[U_i]/T$。

$$\Gamma(\pi)=\min\left\{\min_{i\in\mathcal F}\frac{\epsilon_i-m_i^\pi}{\epsilon_i},
\min_{i\in A}\frac{\eta_i-u_i^\pi}{\eta_i}\right\}.$$

每项均为无量纲的SLA容忍预算余量，**不是无线空闲率**。B不存在time项。
Γ_L在声明的ACK因果树凸混合见证族内优化，是可实现下界；Γ_U来自必要联合服务外界，
不是全系统随机SLA可行域的完整闭式距离。见证权重是为配置预先固定的常数；
执行只根据当前已到包及已发生ACK选择，不查询未来trace。
存在配置专用因果见证，不意味着已找到统一未知激活配置的在线策略。

F：Γ_L>0.1；B：0≤Γ_L≤0.1；I：有效外界排除目标；不能证明则Unresolved。
本次12 F、4 B、35 I，无Unresolved。四个B的Γ_U也≤0.1，故不是只凭保守见证误称边界。
分类针对固定iid p=.1的**期望有限窗**，不保证每次实现、不等于无限期队列稳定或标准合规。

## 网格

1280ms；A=0/1/2，B=0/1/2/3，排除空点；三个arrival相位
aligned0、aligned1024 ticks、class-separated(A0ms/B1ms)。33常开点。
另在B=3时，让最后B在[320,480)ms或[320,640)ms激活，共18点，总51。
业务period/deadline/epsilon/eta、无线时序、HARQ、CQF、pTB与最大尝试均未改。
有限周期会话具有业务解释；它的终止/未来到达不会送给规则observer。

## 独立外界与内界

- 每cohort具有同一组1或2个合法UL；不同cohort不共享UL，逐项断言。
- 理想共同容量与ACK因果树的期望服务顶点分开。不能拼接逐流独立最大值。
- 有反馈才能在第二机会区分ACK服务其他包/NACK重传；CQF合法交付时刻逐包检查。
- 相邻UL间距大于CQF周期；本网格没有额外下游并发容量收益可利用。
- Class A强化必要条件：$E[U_i]\ge p^2L_i[E[M_i]-2]^+$。
  内部连续两失期至少造成一段L的强制不可用；这些段不相交，前尾两包保守省略。
  该界采用冻结receiver合同：只有timely delivery恢复，late delivery不恢复availability状态。
  $L_i=T_i+d_{min}-D_i-1$，单位ticks，正常49919、错过第一UL时60415。
- A-first/retry见证的availability采用4I独立receiver验证的renewal上界。
- B联合服务凸混合LP只计算容量。浮点解转有理权重，重新精确验算非负性、和为1、全部SLA。
- I不是由某条启发式跑差判定，必须有联合容量必要条件的反证。

## 典型点

F：两B同相位，Γ_L=.5；一A与两B分离相位，Γ_L约.16877；
两常开B+160ms短B，Γ_L=4/17；加错峰A后约.16877。
B：一A一B同相位，Γ_L=.05、Γ_U≈.09290；短B持续320ms时Γ_L=Γ_U=0。
I：三常开B同相位；两A同相位；A相位1024失去首传/重传余量；A与多B重叠超出必要服务能力。

## 全网格

|配置|生成数|区域|Γ_L|Γ_U|
|---|---|---|---:|---:|
|4j-A0B1-aligned0-continuous|{'B0': 320}|F|0.950000|0.950000|
|4j-A0B1-aligned1024-continuous|{'B0': 320}|F|0.500000|0.500000|
|4j-A0B1-class-separated-continuous|{'B0': 320}|F|0.950000|0.950000|
|4j-A0B2-aligned0-continuous|{'B0': 320, 'B1': 320}|F|0.500000|0.500000|
|4j-A0B2-aligned1024-continuous|{'B0': 320, 'B1': 320}|I|—|-1.750000|
|4j-A0B2-class-separated-continuous|{'B0': 320, 'B1': 320}|F|0.500000|0.500000|
|4j-A0B3-aligned0-continuous|{'B0': 320, 'B1': 320, 'B2': 320}|I|—|-1.000000|
|4j-A0B3-aligned1024-continuous|{'B0': 320, 'B1': 320, 'B2': 320}|I|—|-2.500000|
|4j-A0B3-class-separated-continuous|{'B0': 320, 'B1': 320, 'B2': 320}|I|—|-1.000000|
|4j-A1B0-aligned0-continuous|{'A0': 640}|F|0.168766|0.441417|
|4j-A1B0-aligned1024-continuous|{'A0': 640}|I|—|-8.525884|
|4j-A1B0-class-separated-continuous|{'A0': 640}|F|0.168766|0.441417|
|4j-A1B1-aligned0-continuous|{'A0': 640, 'B0': 320}|B|0.050000|0.092896|
|4j-A1B1-aligned1024-continuous|{'A0': 640, 'B0': 320}|I|—|-8.525884|
|4j-A1B1-class-separated-continuous|{'A0': 640, 'B0': 320}|F|0.168766|0.441417|
|4j-A1B2-aligned0-continuous|{'A0': 640, 'B0': 320, 'B1': 320}|I|—|-1.834915|
|4j-A1B2-aligned1024-continuous|{'A0': 640, 'B0': 320, 'B1': 320}|I|—|-8.525884|
|4j-A1B2-class-separated-continuous|{'A0': 640, 'B0': 320, 'B1': 320}|F|0.168766|0.441417|
|4j-A1B3-aligned0-continuous|{'A0': 640, 'B0': 320, 'B1': 320, 'B2': 320}|I|—|-2.528168|
|4j-A1B3-aligned1024-continuous|{'A0': 640, 'B0': 320, 'B1': 320, 'B2': 320}|I|—|-8.525884|
|4j-A1B3-class-separated-continuous|{'A0': 640, 'B0': 320, 'B1': 320, 'B2': 320}|I|—|-1.000000|
|4j-A2B0-aligned0-continuous|{'A0': 640, 'A1': 640}|I|—|-6.870936|
|4j-A2B0-aligned1024-continuous|{'A0': 640, 'A1': 640}|I|—|-52.775152|
|4j-A2B0-class-separated-continuous|{'A0': 640, 'A1': 640}|I|—|-6.870936|
|4j-A2B1-aligned0-continuous|{'A0': 640, 'A1': 640, 'B0': 320}|I|—|-6.870936|
|4j-A2B1-aligned1024-continuous|{'A0': 640, 'A1': 640, 'B0': 320}|I|—|-52.775152|
|4j-A2B1-class-separated-continuous|{'A0': 640, 'A1': 640, 'B0': 320}|I|—|-6.870936|
|4j-A2B2-aligned0-continuous|{'A0': 640, 'A1': 640, 'B0': 320, 'B1': 320}|I|—|-6.870936|
|4j-A2B2-aligned1024-continuous|{'A0': 640, 'A1': 640, 'B0': 320, 'B1': 320}|I|—|-52.775152|
|4j-A2B2-class-separated-continuous|{'A0': 640, 'A1': 640, 'B0': 320, 'B1': 320}|I|—|-6.870936|
|4j-A2B3-aligned0-continuous|{'A0': 640, 'A1': 640, 'B0': 320, 'B1': 320, 'B2': 320}|I|—|-6.870936|
|4j-A2B3-aligned1024-continuous|{'A0': 640, 'A1': 640, 'B0': 320, 'B1': 320, 'B2': 320}|I|—|-52.775152|
|4j-A2B3-class-separated-continuous|{'A0': 640, 'A1': 640, 'B0': 320, 'B1': 320, 'B2': 320}|I|—|-6.870936|
|4j-A0B3-aligned0-480|{'B0': 320, 'B1': 320, 'B2': 40}|F|0.235294|0.235294|
|4j-A0B3-aligned0-640|{'B0': 320, 'B1': 320, 'B2': 80}|B|0.000000|0.000000|
|4j-A0B3-aligned1024-480|{'B0': 320, 'B1': 320, 'B2': 40}|I|—|-1.882353|
|4j-A0B3-aligned1024-640|{'B0': 320, 'B1': 320, 'B2': 80}|I|—|-2.000000|
|4j-A0B3-class-separated-480|{'B0': 320, 'B1': 320, 'B2': 40}|F|0.235294|0.235294|
|4j-A0B3-class-separated-640|{'B0': 320, 'B1': 320, 'B2': 80}|B|0.000000|0.000000|
|4j-A1B3-aligned0-480|{'A0': 640, 'B0': 320, 'B1': 320, 'B2': 40}|I|—|-1.955300|
|4j-A1B3-aligned0-640|{'A0': 640, 'B0': 320, 'B1': 320, 'B2': 80}|I|—|-2.063003|
|4j-A1B3-aligned1024-480|{'A0': 640, 'B0': 320, 'B1': 320, 'B2': 40}|I|—|-8.525884|
|4j-A1B3-aligned1024-640|{'A0': 640, 'B0': 320, 'B1': 320, 'B2': 80}|I|—|-8.525884|
|4j-A1B3-class-separated-480|{'A0': 640, 'B0': 320, 'B1': 320, 'B2': 40}|F|0.168766|0.235294|
|4j-A1B3-class-separated-640|{'A0': 640, 'B0': 320, 'B1': 320, 'B2': 80}|B|0.000000|0.000000|
|4j-A2B3-aligned0-480|{'A0': 640, 'A1': 640, 'B0': 320, 'B1': 320, 'B2': 40}|I|—|-6.870936|
|4j-A2B3-aligned0-640|{'A0': 640, 'A1': 640, 'B0': 320, 'B1': 320, 'B2': 80}|I|—|-6.870936|
|4j-A2B3-aligned1024-480|{'A0': 640, 'A1': 640, 'B0': 320, 'B1': 320, 'B2': 40}|I|—|-52.775152|
|4j-A2B3-aligned1024-640|{'A0': 640, 'A1': 640, 'B0': 320, 'B1': 320, 'B2': 80}|I|—|-52.775152|
|4j-A2B3-class-separated-480|{'A0': 640, 'A1': 640, 'B0': 320, 'B1': 320, 'B2': 40}|I|—|-6.870936|
|4j-A2B3-class-separated-640|{'A0': 640, 'A1': 640, 'B0': 320, 'B1': 320, 'B2': 80}|I|—|-6.870936|

精确有理数据、顶点、权重和每个subset外界见artifacts/stage8c4j/feasibility.json。
低全局占用不等于deadline窗口宽松：空闲UL不能跨deadline补偿同cohort的竞争。
