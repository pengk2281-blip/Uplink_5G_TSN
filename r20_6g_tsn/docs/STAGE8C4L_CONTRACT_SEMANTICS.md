# Stage 8C-4L：长期、有限会话与公开Exposure的语义闭合

这是后继澄清，4K与更早文件/结果不回写。

## 实际合同与评估

| 对象 | 固定含义 | 当前有限评估 | 来源范围 |
|---|---|---|---|
| A average deadline | 长期逐流miss比例目标ε=.1，Z递推 | FLUSH后M_end/N_end；本轮N_end=640仅评估器知道 | research SLA，非标准可靠性指标 |
| A time availability | communication service DOWN时长比例η=10^-4，Y按ticks递推 | U(0,H)/H，H=1280ms；不是包drop比例 | research evaluation target；标准业务值参考[TS22.104 V16.5 §3.1/Table5.2-1/AnnexC.3](https://www.etsi.org/deliver/etsi_ts/122100_122199/122104/16.05.00_60/ts_122104v160500p.pdf)；不宣称达到标准availability |
| B average deadline | 新竞争研究合同ε=.2，Z递推；旧ε=.1历史不变 | 常开320包、短会话40/80包终点比例 | research contract；会话最终量未公开给controller |

当前FlowContract只含class/period/deadline/payload/ε/survival/η/scope，未声明session end或total packet数。period已知不代表业务会一直激活或能够预知activation pattern；不得从packet ID或scenario名称解码40/80。

## 正确关系

固定N_end>0，有限比例SLA与累计净超额≤0等价；**不能否定原Z单flow语义**。反射Z是逐批递推的非负超额债务，可能大于最终累计净超额。其零化足以支持有限约束，但最终约束满足不必要求反射Z正好为0。长期关系要求Z/N→0及N→∞；仅Z/日历时间→0在停止业务上不足。Y亦要求相对于持续time exposure的债务次线性。本项目没有证明新控制律能实现这些稳定条件。

## 不同目标的控制几何

J_Z=ΣZ²/2＋Σ(Y/period)²/2测债务势能；J_E=Σ[p−ε]+测比例超额；J_S=Σ1{p≤ε}测满足流数量。三者可有不同最优动作。Z保留反射欠账，margin保留当前整体信用/超额，S表示结果分母敏感度；S由N确定，因此是合法历史的派生摘要，非新的独立随机信息。它们作为Z单值的补充是非冗余，但不是互相统计独立。

## 时间缺口与有限窗口

P2不取真实未释放receiver状态；watermark至now的U只知区间[0,gap]。窗口是frozen exact O公开calendars推演，只用现存非pending packets。cohort投影能定义可审计PCI，但不能声明它是最终session miss比例的无偏估计。特别是停止流与未来继续流在当前观测完全相同的反例说明：未知未来曝光限制任何纯prefix控制。

如果未来业务真的公告session总量，须另立接口/合同并重新预登记，不允许回读当前终点替代公开字段。本轮不添加该字段、不创建V3、不修改冻结业务。
