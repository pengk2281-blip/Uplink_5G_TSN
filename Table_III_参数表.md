# Table Ⅲ: Simulation Parameters (论文表 Ⅲ 仿真参数表)

本文档严格对照论文 **IEEE TCCN 2026 Table Ⅲ** 原图参数，提供完整中英文参数对照、Markdown 表格、LaTeX 表格源码、结构化 JSON 以及 CSV 格式。

---

## 1. 论文 Table Ⅲ 参数完整对照表 (Markdown 格式)

| # | Parameter (参数名称与数学符号) | Value (数值与单位) | 中文物理/系统含义说明 |
| :-: | :--- | :---: | :--- |
| 1 | **The number of devices $M$** | `10000, 50000` | 仿真终端设备总数（轻载 $10000$ / 重载 $50000$） |
| 2 | **Wireless bandwidth of subcarrier** | `60 kHz` | 子载波无线带宽 ($\Delta f = 15 \times 2^\mu\text{ kHz}$) |
| 3 | **The number of RBs** | `4` | 频域资源块 (Resource Blocks) 数量 |
| 4 | **The number of CTUs** | `64` | 竞争传输单元 (Contention Transmission Units) 总数 |
| 5 | **The transmitting power of each device $P$** | `23 dBm` | 每个终端的发射功率 (约 $200\text{ mW}$) |
| 6 | **Noise power $N_0$** | `-132 dBm` | 背景热噪声功率谱密度总功率 |
| 7 | **Path-loss parameter $\eta$** | `4` | 路径损耗指数 (Path-loss exponent) |
| 8 | **Distance to the BS $d$** | `0-1000 m` | 设备至基站的拓扑分布距离区间 |
| 9 | **Numerology factor $\mu$** | `2` | 5G NR Numerology 参数 ($\mu=2$ 对应 $\Delta f=60\text{ kHz}$) |
| 10 | **Slot number in a subframe** | `8` | 单个子帧内的时隙数 ($2^\mu \times 2 = 8$) |
| 11 | **Subframe duration** | `1 ms` | 单个子帧时长 |
| 12 | **SINR decoding threshold $\gamma_{\mathrm{th}}$** | `-3 dB` | 信号与干噪比 (SINR) 成功解调门限 |
| 13 | **The set of start offset** | `\{1, 2, 3, 4\}` | 起始时隙偏移候选集合 |
| 14 | **Learning rate** | `0.001` | 强化学习学习率 ($\alpha = 10^{-3}$) |
| 15 | **Discount factor $\xi$** | `0.9` | 强化学习折扣因子 |
| 16 | **PPO clip parameter $\epsilon$** | `0.1` | PPO 策略裁剪截断参数 |
| 17 | **Switch flow number capacity $Q_{\mathrm{size}}$** | `3` | TSN 交换机端口转发队列容量 |
| 18 | **Subframe length in a episode $T_{\mathrm{sub}}$** | `1000` | 每个训练回合 (Episode) 包含的子帧数 |
| 19 | **Deadline of emergency stop flow** | `1 ms` | 紧急制动业务 (Emergency Stop) 端到端时延上限 |
| 20 | **Deadline of closed-loop control flow** | `2 ms` | 闭环控制业务 (Closed-loop Control) 端到端时延上限 |
| 21 | **Deadline of level alarm flow** | `5 ms` | 液位报警业务 (Level Alarm) 端到端时延上限 |

---

## 2. 论文 LaTeX 表格源码 (`table`)

```latex
\begin{table}[htbp]
\centering
\caption{Simulation Parameters}
\label{tab:simulation_parameters}
\begin{tabular}{|c|c|}
\hline
\textbf{Parameter} & \textbf{Value} \\ \hline
The number of devices $M$ & 10000, 50000 \\ \hline
Wireless bandwidth of subcarrier & 60 kHz \\ \hline
The number of RBs & 4 \\ \hline
The number of CTUs & 64 \\ \hline
The transmitting power of each device $P$ & 23 dBm \\ \hline
Noise power $N_0$ & -132 dBm \\ \hline
Path-loss parameter $\eta$ & 4 \\ \hline
Distance to the BS $d$ & 0-1000 m \\ \hline
Numerology factor $\mu$ & 2 \\ \hline
Slot number in a subframe & 8 \\ \hline
Subframe duration & 1 ms \\ \hline
SINR decoding threshold $\gamma_{\mathrm{th}}$ & -3 dB \\ \hline
The set of start offset & $\{1, 2, 3, 4\}$ \\ \hline
Learning rate & 0.001 \\ \hline
Discount factor $\xi$ & 0.9 \\ \hline
PPO clip parameter $\epsilon$ & 0.1 \\ \hline
Switch flow number capacity $Q_{\mathrm{size}}$ & 3 \\ \hline
Subframe length in a episode $T_{\mathrm{sub}}$ & 1000 \\ \hline
Deadline of emergency stop flow & 1 ms \\ \hline
Deadline of closed-loop control flow & 2 ms \\ \hline
Deadline of level alarm flow & 5 ms \\ \hline
\end{tabular}
\end{table}
```

---

## 3. CSV 格式源码

```csv
Parameter,Value
The number of devices M,"10000,50000"
Wireless bandwidth of subcarrier,60 kHz
The number of RBs,4
The number of CTUs,64
The transmitting power of each device P,23 dBm
Noise power N0,-132 dBm
Path-loss parameter eta,4
Distance to the BS d,0-1000 m
Numerology factor mu,2
Slot number in a subframe,8
Subframe duration,1 ms
SINR decoding threshold gamma_th,-3 dB
The set of start offset,"{1, 2, 3, 4}"
Learning rate,0.001
Discount factor xi,0.9
PPO clip parameter epsilon,0.1
Switch flow number capacity Q_size,3
Subframe length in a episode T_sub,1000
Deadline of emergency stop flow,1 ms
Deadline of closed-loop control flow,2 ms
Deadline of level alarm flow,5 ms
```
