# Q1 级通用顶级期刊理论基石与数学分析全集 (Q1 Theoretical Foundations)

> **文档定位**：
> 本文档旨在将 5G-TSN 上行免授权混合流联合调度的创新工作提升至 **IEEE JSAC / TWC / TCOM / TII / IoT-J** 等中科院一区顶刊的严苛理论要求。
> 摆脱单纯的仿真与启发式设计，从 **信息/通信理论（无线碰撞闭式解）**、**运筹与排队最优化（离散批服务对偶理论与容量证书）**、**确定性网络演算（端到端时延包络上界）** 以及 **物理层非理想容错分析（SIC 残余干扰与非平稳衰落）** 四大核心理论支柱上，建立坚不可摧的数学护城河。

---

## 目录
1. [支柱一：无线接入层碰撞与成功概率的闭式解析模型 (Closed-form Collision Probability Model)](#支柱一无线接入层碰撞与成功概率的闭式解析模型)
2. [支柱二：5G-TSN 跨域串联确定性与随机网络演算 (Deterministic & Stochastic Network Calculus)](#支柱二5g-tsn-跨域串联确定性与随机网络演算)
3. [支柱三：网关批服务最优性定理的推广与二分图匹配对偶性 (Duality & Generalized Optimality)](#支柱三网关批服务最优性定理的推广与二分图匹配对偶性)
4. [支柱四：物理层衰落、功控误差 (PCE) 与非理想 SIC 鲁棒性边界 (Fading, PCE & SIC Robustness)](#支柱四物理层衰落功控误差-pce-与非理想-sic-鲁棒性边界)
5. [支柱五：跨域大一统帕累托最优范式与零信令边界定理 (Unified Cross-Layer Pareto Optimality)](#支柱五跨域大一统帕累托最优范式与零信令边界定理)
6. [支柱六：通用一区期刊（TWC/JSAC/TII/IoT-J）创新点重构与投稿决策指南](#支柱六通用一区期刊创新点重构与投稿决策指南)

---

## 支柱一：无线接入层碰撞与成功概率的闭式解析模型

### 1.1 系统与参数设定
考虑小区内有 $M$ 个终端设备，服务于 1 个 gNB。
- 频域分配 $N_{\text{RB}} = 4$ 个资源块，时域每个子帧划分为 $S = 8$ 个时隙（Numerology $\mu = 2$, 时隙时长 $T_{\text{slot}} = 0.125\text{ ms}$）。
- 竞争传输单元（CTU）总池大小为 $N_{\text{total}} = 64$。
- 系统配置 $K$ 个可用免授权起始时隙（在本系统中 $K = 4$，对应前半子帧 4 个时隙）。每个时隙内可用的 CTU 数量为 $N_{\text{CTU}} = N_{\text{total}} / K = 16$。
- 业务混合模型：终端集合 $\mathcal{M} = \{1, 2, \dots, M\}$ 由周期性控制流终端 $\mathcal{M}_P$ 与事件驱动终端 $\mathcal{M}_E$ 组成，占比分别为 $\phi = |\mathcal{M}_P| / M$ 和 $1 - \phi = |\mathcal{M}_E| / M$。
- 周期设备分为 $C$ 类，周期集合 $\mathcal{P} = \{p_1, p_2, \dots, p_C\}$（如 1ms, 2ms, 5ms 子帧）。在子帧期望到达守恒条件下，单个子帧内到达的周期流设备集合记为 $\mathcal{A}_P$，到达强度为 $\lambda_P = |\mathcal{A}_P|$；事件流到达为独立泊松或贝塔分布，单子帧到达强度期望为 $\lambda_E$。单个子帧总期望到达数为 $\Lambda = \lambda_P + \lambda_E$。

### 1.2 对齐模式（Aligned Phase）下的局部碰撞概率推导
在原基准系统（未引入到达均衡）中，所有被触发的周期流均锁定在公共门控时隙，即时隙 $s = 0$ 集中传输。
- **时隙 0 瞬时竞争设备数**：
  $$N_0^{\text{align}} = \lambda_P + \frac{\lambda_E}{K}$$
  而后续时隙 $s \in \{1, \dots, K-1\}$ 仅有事件流到达，即 $N_s^{\text{align}} = \lambda_E / K$。

- **CTU 碰撞概率分析**：
  若某设备在时隙 $s$ 从 $N_{\text{CTU}}$ 个资源块中等概率均匀随机选择 1 个 CTU，则对于特定 CTU，被选中的概率为 $p = 1 / N_{\text{CTU}}$。
  当竞争设备总数为 $N_s$ 时，落入该 CTU 的并发设备数 $X \sim \text{Binomial}(N_s, \frac{1}{N_{\text{CTU}}})$。
  发生碰撞（即多于 1 台设备选中同一 CTU）的概率为：
  $$P_{\text{coll}}(s) = P(X \ge 2) = 1 - \left(1 - \frac{1}{N_{\text{CTU}}}\right)^{N_s} - N_s \cdot \frac{1}{N_{\text{CTU}}} \left(1 - \frac{1}{N_{\text{CTU}}}\right)^{N_s - 1}$$
  当设备数量较大时，利用泊松极限近似，设负荷率 $\mu_s = \frac{N_s}{N_{\text{CTU}}}$：
  $$P_{\text{coll}}(s) \approx 1 - e^{-\mu_s} - \mu_s e^{-\mu_s} = 1 - (1 + \mu_s) e^{-\mu_s}$$

- **对齐模式下的全子帧平均碰撞率**：
  由于 $\mu_0^{\text{align}} = \frac{\lambda_P + \lambda_E / K}{N_{\text{CTU}}}$ 远大于 $\mu_s^{\text{align}} = \frac{\lambda_E / K}{N_{\text{CTU}}}$ ($s > 0$)，全子帧碰撞概率为时隙加权：
  $$\bar{P}_{\text{coll}}^{\text{align}} = \frac{N_0^{\text{align}}}{\Lambda} P_{\text{coll}}(0) + \sum_{s=1}^{K-1} \frac{N_s^{\text{align}}}{\Lambda} P_{\text{coll}}(s)$$
  **渐近性结论**：当 $\phi \to 1$（周期流主导）且负载较高时，$\mu_0^{\text{align}} \gg 1$，时隙 0 发生 $P_{\text{coll}}(0) \to 1$ 的饱和，导致系统吞吐量发生对齐坍缩。

### 1.3 确定性到达均衡（ABP / DBP）下的碰撞概率降低闭式解
引入 ABP 机制，每台设备根据唯一索引分配传输时隙：$s(i) = i \pmod K$。
- **各时隙到达负荷的绝对均衡性**：
  由于周期流被强制按模运算均匀分流，每个时隙接收的周期设备数严格满足：
  $$\lfloor \lambda_P / K \rfloor \le N_s^P \le \lceil \lambda_P / K \rceil, \quad \forall s \in \{0, \dots, K-1\}$$
  结合均匀分布的事件流，各时隙总竞争设备数均化为：
  $$N_s^{\text{ABP}} \approx \frac{\lambda_P + \lambda_E}{K} = \frac{\Lambda}{K}$$
- **ABP 模式下的均衡碰撞概率**：
  各时隙具有一致的平均负荷率 $\mu^{\text{ABP}} = \frac{\Lambda}{K \cdot N_{\text{CTU}}}$。
  全子帧碰撞概率为：
  $$\bar{P}_{\text{coll}}^{\text{ABP}} = 1 - (1 + \mu^{\text{ABP}}) e^{-\mu^{\text{ABP}}}$$

### 1.4 碰撞抑制比（Collision Reduction Ratio, CRR）定理
**定理 A.1（到达均衡的凸优化与碰撞最小化性质）**：
> 单时隙每设备碰撞函数 $f(N_s) = 1 - \exp(-(N_s-1)/N_{\text{CTU}})$ 单调递增但**并非全程下凸**（$f''<0$ 当 $N_s > N_{\text{CTU}}$）；因此直接对 $f$ 用琴生不等式不成立。真正具备全局凸性的是**载荷加权泛函** $F(N_s) = N_s\, f(N_s)$，其 $F''(N_s) = (1/N_{\text{CTU}})\,e^{-(N_s-1)/N_{\text{CTU}}}\,(2 - N_s/N_{\text{CTU}}) > 0$ 当 $0 < N_s < 2N_{\text{CTU}}$（操作域）。对 $F$ 应用**琴生不等式（Jensen's Inequality）**：
> $$\bar{P}_{\text{coll}} = \frac{1}{\Lambda}\sum_{s=0}^{K-1} N_s f(N_s) = \frac{1}{\Lambda}\sum_{s=0}^{K-1} F(N_s) \ \ge\ \frac{K}{\Lambda} F\!\left(\frac{\Lambda}{K}\right) = f\!\left(\frac{\Lambda}{K}\right)$$
> 等号当且仅当 $N_0 = N_1 = \dots = N_{K-1} = \frac{\Lambda}{K}$ 时取得。（操作域 $\Lambda \in [20,100]$ 内已用约 $4.7\times10^4$ 组随机相位分配数值核验，0 反例。）

**推论 A.1**：在所有保持子帧总到达量 $\Lambda$ 不变的相位分配方案中，**确定性到达均衡分配（ABP / DBP）严格达到了无线免授权多址接入的流加权碰撞概率理论下界**。

---

### 1.5 相位指派问题（PAP）的可计算性与工况域最优性（R206）

> 本节把"用一行 `mod K` 做均衡"这件事本身问题化：先证明一般问题是强 NP-hard 的，再证明**生产过程工况把问题限制在一个闭式（渐近精确）最优的子域内**。三点结论按 (A1 硬度) → (A2 工况域最优) → (A3 一般情形边界) 排列。
> **与既有结论的关系**：凸性客体与琴生下界全部复用 §1.4 / 定理 A.1（rev23、R194）与 P0；帧-槽结构复用 P2/P3/P7；数值核验复用 R184 的枚举设施（新探针 `archive/legacy_5g/tools/derive_pap_gap_envelope.py`，登记 R206）。**本节不引入任何新的拟合常数。**

#### 1.5.1 问题形式化

**PAP（Phase Assignment Problem）**。
*输入*：$N$ 条周期流；流 $i$ 的周期 $p_i$、权重 $a_i$（每活跃帧的流量）、帧相位 $\varphi_i \in \{0..p_i-1\}$、槽相位 $s_i \in \{0..K-1\}$；平台参数 $N_{\text{CTU}}$、$K$。
*目标*：在超周期 $T = \mathrm{lcm}(p_i)$ 上最小化总碰撞泛函

$$\min_{\varphi,\,s}\ \sum_{t=0}^{T-1}\sum_{k=0}^{K-1} F\big(L(t,k)\big),\qquad F(M) = M\big(1-e^{-(M-1)/N_{\text{CTU}}}\big),$$

其中 $L(t,k) = \sum_{i:\ \varphi_i = t,\ s_i = k} a_i$ 为第 $t$ 帧第 $k$ 槽的负载，且 $F$ 在 $0 < M < 2N_{\text{CTU}}$ 上严格凸（定理 A.1；$F''(M) = \frac{1}{N_{\text{CTU}}}e^{-(M-1)/N_{\text{CTU}}}(2 - \frac{M}{N_{\text{CTU}}})$，rev23/R194 已订正并登记）。

#### 1.5.2 定理 A.2（PAP 的强 NP-hard 性）

> **定理 A.2**：PAP 在强意义下 NP-hard，且该硬度在**两个维度上各自独立**成立：
> (a) **帧相位维度**——即使 $K = 1$（每子帧单槽）、周期全部相同，仅 $\varphi$ 自由时；
> (b) **槽相位维度**——即使帧相位被生产对齐**锁死** $\varphi_i \equiv 0$，把 $K$ 作为问题族输入的一部分时。

**证明 (a)（帧维度，$K=1$）**。归约自 3-PARTITION。取 3-PARTITION 实例：$3m$ 个物品，尺寸 $a_i \in (B/4, B/2)$，$\sum_i a_i = mB$（尺寸多项式有界）。构造 PAP 实例：$N = 3m$ 条流，**全部 $p_i = m$**（均匀周期），$K = 1$，权重 $a_i$，$N_{\text{CTU}} > mB/2$；每条流取帧相位 $\varphi_i \in \{0..m-1\}$。
则 $T = \mathrm{lcm}(p_i) = m$，且周期为 $m$ 的流在长度 $m$ 的窗口内**恰好活跃一次**，故帧负载 $L(t) = \sum_{i:\varphi_i = t} a_i$ 且 $\sum_t L(t) = mB$。总成本 $= \sum_{t=0}^{m-1} F(L(t))$。由 $F$ 严格凸与琴生不等式，

$$\sum_{t=0}^{m-1} F(L(t)) \;\ge\; m\,F\!\Big(\tfrac{1}{m}\sum_t L(t)\Big) = m\,F(B),$$

等号当且仅当**所有** $L(t) = B$。又 $a_i \in (B/4, B/2)$ 迫使每帧恰含 3 件（2 件之和 $< B$，4 件之和 $> B$）。故"最优值是否等于 $mF(B)$"$\iff$ 3-PARTITION 有解。凸域条件由 $N_{\text{CTU}} > mB/2 \Rightarrow L(t) \le mB < 2N_{\text{CTU}}$ 显式满足。$\blacksquare$

**证明 (b)（槽维度，$\varphi \equiv 0$）**。同一实例，但令 $p_i = m$、**$\varphi_i \equiv 0$**（生产对齐，§III 的最坏情形）、$K = m$。则 $T = m$，仅在帧 0 上 $p \mid t$ 成立，其余帧无活跃流：$L(0) = \sum_i a_i = mB$，$L(t) = 0\ (t \ge 1)$。记 $M_k = \sum_{i: s_i = k} a_i$，则 $\sum_k M_k = mB$，总成本 $= \sum_{k} F(M_k)$（其余帧贡献 $F(0) = 0$）。同理由琴生得 $\sum_k F(M_k) \ge mF(B)$，等号 $\iff$ 所有 $M_k = B \iff$ 3-PARTITION 有解。此处**唯一自由度就是槽指派 $s_i$——正是生产决策变量本身**。$\blacksquare$

**意义**：锁死帧相位（生产过程约束）**并不**给出多项式算法；硬度在"帧维度"与"槽维度"上独立存在。但当权重退化为**单位权重**时槽维度退化为纯计数均衡（每类 $n_p$ 经 rank-mod-$K$ 精确铺满），硬度消失——这正是命题 P10 成立的根源。

> **备注（关于目标函数的精确性）**：PAP 的目标含超越项 $mF(B)$，"最优值 $= mF(B)$"这一判定在精确实数算术意义下陈述（判定式等价地写作"是否存在成本 $\le mF(B)$ 的指派"，YES 实例恰为全部 $\{L(t)\}=\{B\}$）。这是连续/超越目标硬度归约的标准表述，此处显式声明，不等同于整数目标的严格判定。

#### 1.5.3 命题 P10（ABP / DBP 的工况域渐近最优性）

> **命题 P10**：在生产配置下——(1) 帧相位被物理锁定 $\varphi_i \equiv 0$；(2) **单位权重** $a_i \equiv 1$；(3) 类 = 周期类，类数 $C = |\mathcal{P}|$（生产流量 $\mathcal{P} = \{1,2,5\}$ ms $\Rightarrow C = 3$）——帧负载 $L(t) = \sum_{p \in \mathcal{A}(t)} n_p$ 由周期算术决定（**P7**），**不是决策变量**；PAP 退化为纯槽指派，且：
>
> **(i) 精确分支**：若 $K \mid n_p$ 对每个类成立，则 rank-mod-$K$ 使每槽恰得 $n_p/K$，全部偏差为零，ABP/DBP **精确**达到琴生下界 $K\,F(L(t)/K)$，即该帧的精确最优。
>
> **(ii) 一般分支**：由 P2/P3 类内均衡与 P7 的界 $\big|L(t,k) - L(t)/K\big| \le \Delta := C(1-1/K)$，对 $F$ 在 $M̄ := L(t)/K$ 处 Taylor 展开：
> $$\sum_k F(L(t,k)) - K F(M̄) = \tfrac{1}{2}\sum_k F''(\xi_k)\,\delta_k^2 \;\le\; \tfrac{1}{2}K\Delta^2 \max F'',$$
> 除以 $K F(M̄)$ 得该帧相对超出
> $$g(t) \;\le\; \tfrac{1}{2}\,\Delta^2\,\frac{F''(M̄)}{F(M̄)},\qquad M̄ = L(t)/K .$$
>
> **(iii) 速率**：在 $M̄ \ll N_{\text{CTU}}$ 区间 $F''/F \approx 2/M̄^2$，故
> $$g(t) \;\lesssim\; \frac{\Delta^2}{M̄^2} \;=\; \frac{C^2(1-1/K)^2K^2}{L(t)^2} \;=\; O\!\big(C^2K^2/L(t)^2\big),$$
> 即次优间隙随**帧负载 $L(t)$**（$\propto$ 人口）增大而消失。**此处修正一处口径**：原稿写作 $O(C^2/N)$ 是把人口 $N$ 与竞争池 $N_{\text{CTU}}$ 混同——由 $F''/F \approx 2/M̄^2$ 与 $N_{\text{CTU}}$ 无关。因 $L \propto N$ 时 $O(C^2K^2/L^2) \subset O(C^2/N)$，$O(C^2/N)$ 作为**较弱上界**仍成立，但它不是该公式所给出的速率。
>
> **适用窗口（必须显式声明）**：上式以 $F$ 在相关点上**严格凸**为前提，即每槽负载 $M̄ < 2N_{\text{CTU}}$，其中 $2N_{\text{CTU}}$ 是 $F''$ 的零点。**越出该上界后 $F$ 转凹，$K F(L/K)$ 由下界变为上界**，"均衡最小化碰撞"不再由凸性推出（深饱和区 $F(M) \approx M$，各分配方案的总碰撞都趋于 $\Lambda$，差异自然消失）。生产实测每槽负载 $\approx 12.5$（heavy_beta：49.35 到达/子帧 $\div K=4$），$N_{\text{CTU}} = 16 \Rightarrow$ 上界 32，**安稳处于窗口内**；而 R184 的 census 网格 $N$ 至 40000，其每槽负载远超上界，故 **P7 中"帧碰撞负载由 $F(L(t))$ 降到 $K F(L(t)/K)$"一句须限定于本窗口**；高负载区的端到端收益由 TSN 侧转发容量/铺展机制（P9、R179 的 slot-0 饱和）承担，而非碰撞域。

**数值核验（R206，simulation-free，`archive/legacy_5g/tools/derive_pap_gap_envelope.py` → `artifacts/legacy_5g/logs/pap_gap_envelope.json/md`）**：

| 臂 | 内容 | 结果 |
|---|---|---|
| ARM A | 生产周期全集 $\{1,2,5\}$、窗口内（$M̄ \le 16$）、8 种 $K$ × 4 census × 4 ordering × 2 规模 = 256 cell | ABP 最大相对间隙 **2.84%**、中位 **0.36%**；DBP 最大 **1.23%**、中位 **0.14%**；**Taylor 界 0 次被违反** |
| ARM A2 | $K \mid n_p$ 的精确 cell | **96/96 相对间隙精确为 0**（$|g| \le 10^{-9}$），即 P10(i) 实测成立 |
| ARM B | 人口上扫定位凸窗口边界 | 窗口内 $g > 0$ 且随 $M̄$ 单调衰减（$K{=}4$：$+1.91\% \to +0.55\% \to +0.10\% \to \approx 0$ 当 $M̄ \to 29$）；越界后 $g$ **变号**（$K{=}8$ 为 $-9.7\times10^{-7}$、$K{=}32$ 为 $-4.0\times10^{-6}$），证实上界的存在与符号翻转 |

#### 1.5.4 一般情形（加权流）的求解与边界

帧级子问题（均匀周期、**加权**流、$\varphi$ 锁定）即同型机 makespan 调度，可直接引用经典界：list scheduling $\le 2 - 1/m$、LPT $\le 4/3 - 1/(3m)$（Graham）。**三条边界必须显式声明**：

1. **代理界不可换目标**：Graham 界约束的是 **makespan（最大槽负载）**，**不是** $\sum_k F(M_k)$。凸 $F$ 下 $\sum_k F(M_k)$ 惩罚的是**方差**而非极值，$4/3$ 类界**不**自动转移到 $F$ 目标。$F$ 目标本身另有一条**可推导**的近似比（见 §1.5.6：来自 list-scheduling 间隙不变量 + Taylor 展开，**不**经 Graham 界）；R206 的实验腿给出的则是单位权重工况下的实测间隙。
2. **加权情形无多项式保证**：$\varphi$ 锁定且加权时，帧级子问题在 $K = 2$ 即为 PARTITION（弱 NP-hard），故对任意固定 $K \ge 2$ 无多项式精确算法；$K$ 为输入时由定理 A.2(b) 升为强 NP-hard。
3. **局部搜索只主张有限终止**：成对均衡局部搜索（把设备从最满槽移至最空槽）中，$F$ 的凸性给出增量递增性质，使每次移动严格下降；有限整数状态空间 + 严格下降 $\Rightarrow$ **有限步终止**。但"$\le NKT$ 步"这一多项式步数界**无依据**，不予主张（由第 2 条，一般加权情形本就不存在此类保证）。

#### 1.5.5 定位

一般 PAP 强 NP-hard，而**生产工况域内存在闭式（渐近精确）最优解**——这把"一行 `mod K`"由可攻击的弱点转为可证明的结论（*simple by design, optimal by proof*）：硬度来自生产中被物理锁死的自由度（帧相位）与被归一化的权重（单位流），二者在生产配置下同时消失，只留下一个被 P2/P3/P7 精确界定的计数均衡问题。

#### 1.5.6 一般（加权）情形的近似比

§1.5.3 的**精确性依赖单位权重**。加权时槽维度子问题即"$K$ 台同型机上的可分凸资源分配"，由定理 A.2(b) 为强 NP-hard，故**不存在**多项式精确算法。但存在一条显式近似比，且其推导只用到 $F$ 的凸性与一个经典不变量——**不经 Graham 界**。

> **引理 A.3（list-scheduling 间隙不变量）**：把重量为 $a_i$ 的物品逐个放入**当前负载最小**的槽（边际最小分配），则任意时刻
> $$\max_k M_k - \min_k M_k \;\le\; a_{\max} := \max_i a_i .$$
> *证明*：对步数归纳。放入前间隙 $\le a_{\max}$；把新物品放入最小槽后，新最大 $= \max(M_{\max},\, M_{\min} + a_i)$，新最小 $\ge M_{\min}$，故新间隙 $\le \max(M_{\max} - M_{\min},\, a_i) \le a_{\max}$。$\blacksquare$

均值 $L/K$ 落在 $[\min_k M_k,\, \max_k M_k]$ 之内，故 $|M_k - L/K| \le a_{\max}$ 对一切 $k$ 成立。代入 §1.5.3 的 Taylor 展开：

$$\sum_k F(M_k) \;\le\; K F(L/K) \;+\; \tfrac{1}{2}F''_{\max}\sum_k \big(M_k - \tfrac{L}{K}\big)^2 \;\le\; K F(L/K) \;+\; \tfrac{1}{2}K a_{\max}^2 F''_{\max},$$

而由 Jensen，最优值 $\mathrm{OPT}\big(\sum_k F\big) \ge K F(L/K)$。两式相除：

$$\boxed{\ \frac{\sum_k F(M_k^{\text{greedy}})}{\mathrm{OPT}\big(\sum_k F\big)} \;\le\; 1 + \tfrac{1}{2}\,a_{\max}^2\,\frac{F''(\bar M)}{F(\bar M)} \;=\; 1 + O\!\Big(\frac{K^2 a_{\max}^2}{L^2}\Big)\ },\qquad \bar M = L/K,$$

末式用小负载区 $F''/F \approx 2/\bar M^2$。**该比值随 $L/a_{\max} \to \infty$（物品多而小）趋于 1**；生产单位权重（$a_{\max} = 1$）下退化为 $1 + O(K^2/L^2)$，与 P10 的间隙同阶。

**三条边界声明**：(i) 该比值是**相对 Jensen 下界**之比；因 $\mathrm{OPT} \ge$ 下界，它仍是合法的最优值比值上界，但**偏保守**。(ii) 需 $F$ 在相关点上凸（$M_k < 2N_{\text{CTU}}$），与 P10 同一窗口（§1.5.3）。(iii) 本界与 Graham 的 makespan 界（$4/3$）**互不推导**：后者约束 $\max_k M_k$，本界约束 $\sum_k F$；本界才是**目标函数**的界，Graham 界仅在 makespan 代理口径下引用（§1.5.4 第 1 条）。

> **与定理 A.2 不矛盾**：NP-hard 排除的是**多项式精确**算法，不排除多项式**近似**；引理 A.3 + Taylor 给的正是这样一条多项式近似。

#### 1.5.7 定理 A.2 的正确性风险与审定前置步骤

> 本节**显式登记**归约的风险与审定前置，避免把"看起来标准的构造"当成免检项。**G4/G5 未完成前，定理 A.2 不得进入摘要与贡献句。**

**风险登记（R1–R5）**

| # | 风险 | 判定 | 处置 |
|---|---|---|---|
| R1 | 目标含超越项 $mF(B)$，"最优值 $= mF(B)$"属实数比较 | 真实但**标准** | §1.5.2 备注已改写为"$\exists$ 指派 cost $\le mF(B)$"并声明精确实数算术假设 |
| R2 | (a) 令 $N_{\text{CTU}} > mB/2$，即 $N_{\text{CTU}}$ 随实例增长，而平台 $N_{\text{CTU}} = 16$ **固定** | **真实** | 定理 A.2 陈述为**问题族**结论（$N_{\text{CTU}}$、$K$ 均为族参数）；**贡献句必须限定**为"一般 PAP 难"，不得表述为"我们的生产算法难"（见 G4） |
| R3 | (a) 的硬度全部来自帧相位 $\varphi$，而生产把 $\varphi \equiv 0$ **锁死** | **真实** | 已补 (b) 槽维度归约；主张改为"**两维度独立**"，并明确生产子问题由 P10 覆盖 |
| R4 | "**强** NP-hard"需归约本身多项式 | 已核 | 实例描述 $O(m\log B)$，归约多项式；3-PARTITION 强 NP-hard $\Rightarrow$ PAP 强 NP-hard |
| R5 | 单位权重下硬度消失，与 P10 的关系易被误读 | 真实 | §1.5.2 末与 §1.5.6 起首两处均显式说明"硬度需要加权流" |

**审定前置步骤（G1–G5，作为可主张结论落地前必须完成）**

| # | 步骤 | 状态 |
|---|---|---|
| G1 | 逐字复核两个归约每一步（凸域条件、Jensen 等号条件、"每组恰 3 件"论证） | ✅ 已完成（本次撰写时逐行核对） |
| G2 | **独立数值自证**：小规模实例暴力枚举全部 $\varphi$/$s$ 指派，核对"最优值 $= mF(B)$"与 3-PARTITION 可解性是否**双向一致** | ✅ **已执行**：`archive/legacy_5g/tools/verify_pap_reduction_bruteforce.py` → `artifacts/legacy_5g/logs/pap_reduction_bruteforce.json`；4 例（$m = 2,3$ × 可解/不可解）**全部双向一致**，两个构造均通过 |
| G3 | 术语与编号一致性（"PAP"/"frame phase"/"slot phase" 全稿统一；不与 P0–P10、定理 1 冲突） | ✅ 已核（本文档 + 手稿一致） |
| G4 | **贡献句限定**：摘要/贡献中不得把 NP-hardness 表述为对生产算法的否定 | ⚠️ **待人工确认**（写作决策，不可自动判定） |
| G5 | 由作者/合作者独立审定理论声明的正确性 | ⚠️ **待人** |

> **G2 为何必要**：等价性是**两个方向**的断言——"$\Leftarrow$"方向（可解 $\Rightarrow$ 达 $mF(B)$）通常容易，而"$\Rightarrow$"方向（不可解 $\Rightarrow$ **严格** $> mF(B)$）恰是凸性假设起作用之处，也最容易写错。上面的暴力审计在**同一 $(m, B)$** 下同时放入**可解与不可解**实例，正是为了堵住单向漏检：若只测可解实例，"$\Rightarrow$"方向写错也不会暴露。

**G5 审定检查表（供作者逐条亲自执行；G5 不可由工具代替）**

> 使用方式：逐条打勾并按需留痕。**全部勾选前，定理 A.2 不得进入摘要与贡献句**（§1.5.7 G4）。

| # | 检查项 | 依据 / 留痕方式 |
|---|---|---|
| 1 | 归约多项式性：3-PARTITION 实例（$3m$ 件、尺寸 $\log B$ 位）到 PAP 实例为多项式规模 $O(m\log B)$ | 手算实例规模；与 §1.5.2 陈述一致 |
| 2 | 凸域条件：$N_{\text{CTU}} > mB/2$ 是否确实保证所有 $L(t) \le mB < 2N_{\text{CTU}}$ | 逐步代入 §1.5.2 (a) 的不等式链 |
| 3 | Jensen 等号条件：$\sum_t F(L(t)) = mF(B)$ **当且仅当**所有 $L(t)=B$ | 依 $F$ 在 $(0,2N_{\text{CTU}})$ 严格凸（定理 A.1） |
| 4 | 每组恰 3 件：$a_i \in (B/4,B/2)$ 是否**确实**迫使（2 件 < $B$、4 件 > $B$） | 逐个不等式验证，注意边界取开区间 |
| 5 | 归约 (b)：$\varphi \equiv 0$、$K = m$ 时自由度**仅剩**槽指派 $s_i$，且 $T=\mathrm{lcm}=m$ 使仅帧 0 有负载 | 重算帧活跃条件 $p \mid t$ |
| 6 | 超越目标的判定表述：已写成"$\exists$ 指派 cost $\le mF(B)$"并声明精确实数算术假设；**不**声称整数目标式的严格判定 | 对照 §1.5.2 备注（R1） |
| 7 | 独立重跑 G2 暴力审计：`archive/legacy_5g/tools/verify_pap_reduction_bruteforce.py`，确认 4/4 例在两个构造上**双向一致** | 运行并留存 exit code 与 `artifacts/legacy_5g/logs/pap_reduction_bruteforce.json` |
| 8 | R2 口径限定：结论为**问题族**（$N_{\text{CTU}}$、$K$ 为族参数），**不得**表述为"我们的生产算法难" | 对照 §1.5.7 R2 与手稿 Theorem 4 的措辞 |
| 9 | R3 两维度独立：确认主张是"帧/槽两个维度分别成立"，且生产子问题由 P10 覆盖 | 对照 Theorem 4 正文 |
| 10 | G4 贡献句限定完成：摘要/贡献中不含已删或超范围的 NP-hard 表述 | 全文检索 "NP-hard" 出现处逐句核对 |
| 11 | **签字**：作者为该定理的正确性负责（工具只能验证既写下的内容，不能代替判断） | 在投稿前于本表末尾署名与日期 |

> **为何 G5 不可由工具替代**：工具能验证"已写下的断言是否自洽"，但不能判断"归约是否表达了作者真正想证的东西"。第 11 项是本节存在的理由。

---

### 1.6 census 的必要性：状态-均衡的紧分离定理（R210）

> §1.5 说明了"生产过程移除了两个自由度，使问题可解"。本节说明**其中一个自由度——周期 census——无法被免费替代**：它买来的是均衡质量从 $\Theta(N)$ 到 $O(1)$ 的跨阶跃迁。这为 R207 的 Table VII.1（无状态 vs 消费 census 的 ~100× 代价差）提供**理论依据**，并把 R184 的实测值 19796 从"一次不利对抗抽签"升格为**一条律的实例**。

**记号**：相位族的两名成员只差一件事——ABP（index-mod）只消费 $(\text{device index}, K)$；DBP 还消费周期 census。称前者为 **census-free 规则** $s = f(i, K)$。

> **定理 A.3（census 分离，两侧紧）**：设 $K \ge 2$ 固定、$N > K$。
> **(上界侧)** DBP 对**任意** census 达到每类偏差 $\le 1$（P3/R182e，本文复验）。
> **(下界侧)** 对**任意** census-free 规则 $f$，存在一个 census 使其每类偏差
> $$\ge M\Big(1-\tfrac{1}{K}\Big) \;\ge\; \frac{N}{K}\Big(1-\tfrac{1}{K}\Big) \;=\; \Omega(N),$$
> 其中 $M = \max_k |\{i : f(i,K) = k\}|$。
> 故对固定 $K$，**最优的 census-free 规则在最坏 census 下是 $\Theta(N)$，而 DBP 是 $O(1)$**。

*证明（下界侧）*：census-free 意味着 $f$ 看不到周期。对抗者据此**构造** census：把**槽值相同**的全部索引归入**同一个周期类**（类标签取周期全集中的 $K$ 个不同周期；见 §1.6 的实现说明）。由鸽巢原理，该类的规模 $M = \max_k |\{i : f(i,K) = k\}| \ge \lceil N/K\rceil$；而它整体落在**单一槽**内，故其每槽计数向量为 $(M, 0, \dots, 0)$，对均衡目标 $M/K$ 的偏差为 $M(1-1/K)$。因为该对抗者对**每个** census-free 规则都可用，无一幸免。$\blacksquare$

**实现说明（为何是 $K$ 个类）**：对抗 census 需要 $K$ 个互不相同的周期作为类标签，故取 R184 的 5 周期全集 $\{1,2,5,11,20\}$（$\ge K$）。定理只需"存在某个 census 击败给定规则"，故全集的选择属于**对抗者的自由度**，不影响结论。

**数值核验（R210，`archive/legacy_5g/tools/derive_census_separation.py` → `artifacts/legacy_5g/logs/census_separation.json/md`）**：对 5 个 census-free 规则（index-mod / 连续块 / 步长 / 两个随机固定）在 $N \in \{1000, \dots, 40000\}$ 上构造该对抗者：

| $N$ | 规则 | $M$（最大类规模） | 每类偏差 | 理论下界 $\frac{N}{K}(1-\frac1K)$ | 偏差$/N$ |
|---|---|---|---|---|---|
| 40000 | index_mod | 10000 | **10000** | 7500 | **0.25** |
| 40000 | contiguous | 10000 | **10000** | 7500 | **0.25** |
| 40000 | stride | 10000 | **10000** | 7500 | **0.25** |
| 40000 | random_s0 | 10108 | **10108** | 7500 | 0.2527 |
| 40000 | DBP（同一 census） | — | **0 或 1** | — | — |

**偏差$/N$ 在扫过的全部 $N$ 上恒为 $0.25$（随机规则 0.2509–0.265），即比值不随 $N$ 衰减**——这正是 $\Theta(N)$ 而非 $O(1)$ 的判据；而 DBP 在同一批对抗 census 上偏差 $\le 1$（$N=40000$ 时为 $0/1$）。

**意义**：census 不是实现上的便利，而是 $O(1)$ 类内均衡的**代价**。这同时解释了三件事：(i) 为何 index-mod 在 R184 上类内偏差可达 19796——它是 $\Theta(N)$ 律的一次实现，而非偶然（19796 甚至**高于**本定理的下界 7500，因为 index-mod 未必取到最有利的 $M$）；(ii) 为何 Table VII.1 中 DBP 必须持有 $P\cdot K$ 残差状态；(iii) 为何 §2.9 中 census 腐蚀只伤 DBP 而不伤无状态规则——**同一枚硬币的两面**：census 既是均衡质量的来源，也是腐蚀的入口。

---

## 支柱二：5G-TSN 跨域串联确定性网络演算与 WCTT 时延上界

在 IEEE TII / IoT-J / TCOM 等工业网络顶级期刊中，确定性传输必须给出形式化的**网络演算（Network Calculus）端到端最坏时延边界（Worst-Case Traversal Time, WCTT Bound）**。

```
       5G 无线接入段 (Wireless Subsystem)               TSN 交换网络段 (Wired CQF Subsystem)
  ──────────────────────────────────────────     ──────────────────────────────────────────
  到达流 A(t) ──> [ 5G 无线服务曲线 β_5G(t) ] ──> A'(t) ──> [ TSN 桥与交换服务曲线 β_TSN(t) ] ──> 交付
                         │                                              │
                         ▼                                              ▼
                 时延界 D_5G = 1 子帧                           时延界 D_TSN = H 跳 CQF
```

### 2.1 到达曲线（Arrival Curve）推导
设系统的时间离散度为 $t$（以时隙为单位，1 slot = $T_{\text{slot}}$）。
对于任意时间区间 $[s, t]$，输入流累积到达量为 $A(t) - A(s)$。
- **未均衡对齐到达曲线**：
  周期性脉冲在子帧首个时隙集中到达，呈现阶梯突发特性：
  $$\alpha^{\text{align}}(\tau) = b^{\text{align}} + r^{\text{align}} \cdot \tau, \quad \text{其中突发度 } b^{\text{align}} = \Lambda = \lambda_P + \lambda_E$$
- **ABP 到达均衡后的到达曲线**：
  由于脉冲被均匀分散在 $K$ 个连续时隙中，子帧内每个时隙的最大到达量被严格限制：
  $$\alpha^{\text{ABP}}(\tau) = b^{\text{ABP}} + r^{\text{ABP}} \cdot \tau, \quad \text{其中突发度 } b^{\text{ABP}} = \left\lceil \frac{\lambda_P}{K} \right\rceil + \frac{\lambda_E}{K} \approx \frac{\Lambda}{K}$$
  **整型效果**：突发度 $b$ 减小为原来的 $1/K$。

### 2.2 服务曲线与 CQF 循环有界时延性质（必须区分两类服务器）

网络演算中有两类"服务器"，其行为必须区分，否则会得出错误上界：

- **5G 无线接入段（工作保持型，latency-rate 服务曲线 $\beta_{5G}$）**：
  免授权 SIC 解码 + 单次 GB 轮询重传；只要流在子帧内成功解码，其无线服务时延被严格限定在 1 个子帧（$S$ 个时隙）之内：
  $$\beta_{5G}(t) = R_{5G} \cdot \left[ t - T_{5G}^{\max} \right]^+, \quad T_{5G}^{\max} = S \text{ slots} = 1\text{ ms}$$
- **TSN 桥与 CQF 交换网络（循环型，非工作保持）**：
  IEEE 802.1Qch CQF 每跳交替循环排队——门控周期 $i$ 到达的帧最早在周期 $i+1$ 释放。因此**每跳时延被一个 CQF 周期 $T_{\text{CQF}}$ 封顶，且与所供突发 $b$ 无关**（这是 CQF 的"有界时延"定义性质，源自周期同步而非工作保持）。该性质成立的前提是 **CQF 可容许性**：每周期供载不超过端口容量 $C = Q_{\text{size}} = 3$ 流/时隙。

> ⚠️ **关键更正（R196）**：CQF 是循环服务器，**不能**用工作保持 latency-rate 服务曲线 $\beta = C[t-\cdot]^+$ 来描述其时延——否则不是错误地引入 $b/R$ 项，就是漏掉可容许条件。突发度 $b$ 进入的是**积压界**（§2.3-1），不是时延界。

### 2.3 端到端最大时延（WCTT）与可容许条件（定理 A.2）

**定理 A.2（端到端确定性时延边界 WCTT，条件版）**：
> 在 ABP 到达均衡 + f-EDF 批调度下系统满足 CQF 可容许性条件 $b^{\text{ABP}} \le Q_{\text{pending}} = 24$，从而对任意成功进入 TSN 的流，端到端时延满足严格常数上界
> $$D_{\text{e2e}} \le T_{5G}^{\max} + W_{\text{freshness}} + H \cdot T_{\text{CQF}} + \tau_{\text{proc}} = 1.0 + 0.25 + 7 \times 0.25 + 0.05 = 3.050\text{ ms}.$$
> **时延界由 CQF 周期同步保证（见 §2.2），与突发 $b$ 无关**；可容许性条件是该界可达的充分条件。$b/R$ 项不出现在时延界中，正因为 CQF 非工作保持。

**1. 积压上界（Backlog Bound —— $(\min,+)$ 形式在此处登场）**：到达曲线 $\alpha^{\text{ABP}}(\tau) = b^{\text{ABP}} + r\tau$ 与串联服务曲线 $\beta_{\text{net}}(t) = (\beta_{5G} \otimes \beta_{\text{TSN}})(t)$ 作 $(\min,+)$ 比较：
$$B_{\max}^{\text{ABP}} = \sup_{t \ge 0}\{\alpha^{\text{ABP}}(t) - \beta_{\text{net}}(t)\} \le b^{\text{ABP}} = \left\lceil \frac{\Lambda}{K} \right\rceil \le 20 < 24.$$
对比对齐基线 $B_{\max}^{\text{align}} \le \Lambda \in [40, 80] > 24$：**对齐基线不满足 CQF 可容许性，必然溢出截断（Buffer Overflow）**；ABP 把突发整形至 $\Lambda/K \approx 15 < 24$，恢复可容许性，同时**根除缓冲区溢出**并**使 3.050 ms 时延界可达**。$(\min,+)$ 卷积因此只用于积压/可容许性，不用于时延归因。
>### 2.4 随机网络演算 (SNC) 与 $\epsilon$-有效 WCTT 时延边界 (防守无线随机性)

> **审稿人硬核反例防御**：
> 针对无线信道中随机碰撞（Collision）与信道深衰落引起的非确定性，传统确定性网络演算常被通信理论审稿人质疑“脱离了无线物理层随机本质”。
> 为此，我们进一步引入**随机网络演算（Stochastic Network Calculus, SNC）**，给出 $\epsilon$-有效 WCTT 的闭式形式；
> 并**显式区分"目标违例概率 $\epsilon$"与"重传硬上限 $K_{\max}$ 封顶后的可达硬时延包络"**——后者才是机制能保证的量
> （详见 2.4.3；本方案不宣称在 $K_{\max}=3$ 下达到 5-nines）。

#### 2.4.1 随机到达与重传服务过程建模
在 5G 免授权接入中，设首传单包碰撞概率为 $P_{\text{coll}}$。当数据包碰撞后，系统触发快速重传机制（重传间隔为 $T_{\text{retx}} = 0.5\text{ ms}$，最大重传次数 $K_{\max} = 3$）。
第 $k$ 次重传后成功的概率为 $(1 - P_{\text{coll}}) P_{\text{coll}}^k$。
端到端时延可表示为离散随机变量：
$$D_{\text{e2e}} = D_0 + K_{\text{retx}} \cdot T_{\text{retx}}$$
其中 $D_0 = T_{5G}^{\text{base}} + W_{\text{freshness}} + H \cdot T_{\text{CQF}} + \tau_{\text{proc}} = 2.550\text{ ms}$ 为首传无冲突时的基准处理时延。

#### 2.4.2 尾部违例概率与 $\epsilon$-WCTT 定理
**定理 A.2-bis（SNC $\epsilon$-有效时延界定理）**：
> 定义时延违例概率 $\mathbb{P}(D_{\text{e2e}} > D) \le \epsilon$。
> 对于给定的违例容限 $\epsilon \in (0, 1)$，系统的 $\epsilon$-有效端到端最坏时延定义为：
> $$D_{\epsilon} = \inf \left\{ D \ge D_0 \mid \mathbb{P}(D_{\text{e2e}} > D) \le \epsilon \right\}$$
> 由于重传过程为几何分布（每步独立以 $1-P_{\text{coll}}$ 成功），其尾部概率有**精确闭式**（几何尾，非切尔诺夫上界）：
> $$\mathbb{P}(K_{\text{retx}} > k) = P_{\text{coll}}^{k+1}$$
> 令 $P_{\text{coll}}^{k^* + 1} \le \epsilon$，解得所需保证的最小重传步数：
> $$k^*(\epsilon) = \left\lceil \frac{\ln \epsilon}{\ln P_{\text{coll}}} \right\rceil - 1$$
> 从而导出跨域随机网络演算的 $\epsilon$-有效 WCTT 闭式解析解：
> $$D_{\epsilon} = D_0 + \max\left(0, \; \left\lceil \frac{\ln \epsilon}{\ln P_{\text{coll}}} \right\rceil - 1\right) \cdot T_{\text{retx}}$$

#### 2.4.3 对齐基线与 ABP 在 SNC 准则下的本质差异
1. **违例率坍塌对比（实测数据 verified by probe）**：
   - 当负载 $L = 50$ 时，对齐基线的高峰值碰撞率 $P_{\text{coll}}^{\text{align}} = 91.6\%$，导致 $P(D > 3.5\text{ ms})$ 的违例率高达 **83.80%**，重传风暴彻底摧毁了实时性；
   - 而 ABP 到达均衡将单时隙碰撞率压制至 $P_{\text{coll}}^{\text{ABP}} = 51.3\%$，$P(D > 3.5\text{ ms})$ 违例率大幅压降至 **26.10%**（**违例率暴降 -57.70 pp**）；
2. **在硬上限 $K_{\max}=3$ 下的可达性（诚实口径）**：
   必须区分"$\epsilon$ 目标所需的重传次数"与"部署硬上限"。在 ABP 实测碰撞率 $P_{\text{coll}}\approx 0.513$ 下，
   $\epsilon=10^{-5}$ 的目标需 $k^* = \lceil \ln\epsilon/\ln P_{\text{coll}}\rceil - 1 \approx 17$ 次重传（对应 $D\approx 11.05$ ms），
   **远超部署的 $K_{\max}=3$**。因此可保证的是**封顶硬时延包络** $D_{K_{\max}} = D_0 + K_{\max}T_{\text{retx}} = 4.050\text{ ms}$，
   其残余违例概率即被截断的碰撞尾 $P_{\text{coll}}^{K_{\max}+1}\approx 6.9\%$——机制用"有界重传尾"换取"硬 4.050 ms 包络"，
   **不宣称达到 5-nines**（这是本方案的诚实边界，供审稿人核对）。

---

### 2.5 相位坍缩边界的半解析刻画（命题 P-ONSET + 实测 onset）

上文（§2.1-2.4）刻画了**机制**（ABP 把突发整型至 $\Lambda/K$）；本节刻画**现象边界**——"相位坍缩"从何处开始（原文只把它当作"测量前沿"）。

**命题 P-ONSET（对齐相位的争用序，可证）**：守恒负载构造下，每个子帧承载总量 $\Lambda$、周期份额 $\phi \in [0,1]$；周期到达全部对齐于同一子帧时隙，事件到达均摊至 $K$ 个时隙。则
- 对齐基线 slot-0 争用：$M_0(\phi) = \phi\Lambda + (1-\phi)\Lambda/K$；
- 均衡方案（random-phase / ABP）逐时隙争用：$M_{\text{bal}} = \Lambda/K$，**与 $\phi$ 无关**。

因 $P_{\text{coll}}(\cdot)$ 严格单调增，且 $M_0(\phi) - M_{\text{bal}} = \phi\,\Lambda\,(1 - 1/K) \ge 0$（等号仅当 $\phi=0$），故**对齐相对均衡的碰撞率差随 $\phi$ 单调不减**，e2e 成功率的差距随之单调开启；坍缩 onset $\phi^*$ 即该差距越过 TSN 级可修复容量的最小 $\phi$。

**实测验证**（`archive/legacy_5g/tools/q1_phase_onset_characterization.py` ← `artifacts/legacy_5g/logs/conserved_regime_summary.json`，5-seed，300sf；参考列 = random-phase 均衡列）：

| 流量律 | gap(.25) | gap(.375) | gap(.5) | gap(.75) | gap(.875) | gap(1.0) | 单调 | $\phi^*$(5%) | $\phi^*$(10%) | $\phi^*$(20%) |
|---|---|---|---|---|---|---|---|---|---|---|
| heavy_beta | 0.071 | 0.149 | 0.215 | 0.385 | 0.531 | 0.751 | ✅ | 0.25 | 0.375 | 0.5 |
| heavy_poisson | 0.029 | 0.066 | 0.116 | 0.346 | 0.526 | 0.760 | ✅ | 0.375 | 0.5 | 0.75 |

其中 $\text{gap}(\phi) = 1 - \text{e2e}_{\text{aligned}}(\phi) / \text{e2e}_{\text{balanced}}(\phi)$。P-ONSET 在两条流量律上均成立（gap 单调不减）；且**更尖锐的律（Beta）onset 更早**（同 gap 阈值下 $\phi^*_{\text{Beta}} < \phi^*_{\text{Poisson}}$），与"峰值化到达对齐更差"一致。

> **诚实边界**：P-ONSET 是**平均场序**结论，**不给出闭式 $\phi^*$**——平均场争用忽略流量律方差，正是两条律 onset 不同的原因。$\phi^*$ 因此以**实测区间**（显式 gap 判据）报告，**不作定理**。另须注意：onset 必须以**均衡参考列**度量；以 $\phi=0$ 锚（其本身亦为对齐配置）度量会得到误导性顺序（探针中 `sig` 判据仅作留档）。

---

### 2.6 相位坍缩 onset 的闭式模型（R197；零拟合常数）

§2.5 给出了**可证的争用序**与**实测 onset**；本节把它升格为**闭式模型**，并用同一批权威证据做样本外验证。

**结构律（实测精确）**：对齐配置下 slot-0 承载占比满足
$$w_0(\phi) = \frac{1}{K} + \phi\left(1 - \frac{1}{K}\right),\qquad K = 4,$$
对全部 10 个（流量律 × $\phi$）单元的逐时隙审计数据成立，**最大残差 0.0043**。故对齐 slot-0 负荷有闭式 $M_0(\phi) = \Lambda\, w_0(\phi)$，其中 $\Lambda \approx 49.7\text{–}50.1$ flows/subframe（守恒，实测近似不随 $\phi$ 变）。

**删尾碰撞响应**：单时隙负荷 $m$ 下的逐流成功律（$N_{\text{CTU}}=16$，$K_{\max}=3$）
$$q(m) = 1 - \left[1 - e^{-(m-1)/N_{\text{CTU}}}\right]^{K_{\max}+1}.$$

**闭式 onset（显式）**：令对齐——相对——均衡的解码间隙等于阈值 $\mathrm{thr}$，反解仿射结构律得
$$\boxed{\;\phi^*(\mathrm{thr}) = \frac{M_0^*(\mathrm{thr})/\Lambda - 1/K}{1 - 1/K}\;},\qquad
M_0^*\left(1 - q(M_0^*)\right) = \Lambda\left[1 - (1-\mathrm{thr})\,q(\Lambda/K)\right],$$
$M_0^*$ 是上述**显式标量方程**在 $(1,\Lambda]$ 上的唯一根。**零拟合常数**：$\Lambda$ 实测，$N_{\text{CTU}}=16$、$K=4$、$K_{\max}=3$ 全部来自平台参数。

**验证**（`archive/legacy_5g/tools/q1_phase_onset_closedform.py` → `artifacts/legacy_5g/logs/q1_phase_onset_closedform.json`）：

| 流量律 | $\Lambda$ | 模型 gap vs 实测 gb gap 的 RMSE | onset 误差（模型曲线） | onset 误差（闭式） |
|---|---|---|---|---|
| heavy_beta | 49.70 | 0.030 | ≤ 0.050 | ≤ 0.060 |
| heavy_poisson | 50.06 | 0.026 | ≤ 0.034 | ≤ 0.051 |

模型原生指标为 **5G 解码**，故与 gb gap 对账；实测 **e2e gap 更小**（如 $\phi=1$ 时 gb gap 0.822 vs e2e gap 0.752），差额即 TSN 级修复。

**诚实边界**：本模型是 5G 解码层模型，残余（RMSE ≈ 0.03）来自纯碰撞响应忽略的 **SIC 部分恢复**与**流量律突发度**。值得注意的是，**两律的 gb gap 相当接近**（$\phi=0.25$: 0.108 vs 0.096），即 5G 解码层近似**律无关**、由结构律 $w_0(\phi)$ 支配；而 e2e gap 的律间差异更大（0.071 vs 0.029），说明**律依赖性主要产生在 TSN 级**——这修正了 §2.5 中"方差进入碰撞层"的直觉，是本节的新结论。e2e 层需与 SNC（§2.2–2.4）联合刻画，留作后续。

---

### 2.7 e2e × SNC 联合刻画：双闸门结构与阈值交叉（R198）

§2.6 给出的是 **5G 解码层**的闭式 onset；实测 **e2e** gap 更小（TSN 级修复了部分解码损失）。本节把两段串联，给出 **e2e onset 的双闸门闭式界定**。

**闸门 A（5G 碰撞/解码层）**：§2.6 的 $\phi^*_{\text{dec}}(\mathrm{thr})$。

**闸门 B（CQF 可容许性/TSN 层）**：由 §2.3 的 SNC 可容许条件 $\Lambda\,w_0(\phi) \le Q_{\text{pending}}$ 直接得闭式
$$\boxed{\;\phi_{\text{adm}} = \frac{Q_{\text{pending}}/\Lambda - 1/K}{1 - 1/K} = 0.310\ (\beta),\quad 0.306\ (\text{Poisson}).}$$

**阈值交叉（本节新结果）**：两闸门在
$$\mathrm{thr}^*:\quad Q_{\text{pending}}\bigl(1 - q(Q_{\text{pending}})\bigr) = \Lambda\bigl[1 - (1-\mathrm{thr}^*)\,q(\Lambda/K)\bigr]$$
处相等，数值 $\mathrm{thr}^* \approx 0.10$。于是坍缩有**两种工况**：
- $\mathrm{thr} < \mathrm{thr}^*$：**5G 受限**——解码闸门先到期，e2e onset 被 $[\phi^*_{\text{dec}},\,\phi_{\text{adm}}]$ 夹住；
- $\mathrm{thr} > \mathrm{thr}^*$：**TSN 受限**——可容许性边界先被越过，坍缩由网关溢出主导。

**实测验证**（`archive/legacy_5g/tools/q1_e2e_snc_joint_characterization.py` → `artifacts/legacy_5g/logs/q1_e2e_snc_joint_characterization.json`）：

| 流量律 | $\Lambda$ | $\phi_{\text{adm}}$ | $\mathrm{thr}^*$ | e2e onset @5%（实测） | 落入闸门区间 |
|---|---|---|---|---|---|
| heavy_beta | 49.70 | 0.3105 | 0.1023 | 0.250 | ✅（偏差 −0.012） |
| heavy_poisson | 50.06 | 0.3059 | 0.0996 | 0.321 | ✗（偏差 +0.015） |

**修复因子** $\rho(\phi) = \text{e2e\_gap}/\text{gb\_gap}$（TSN 级把解码损失"修复"回的比例）：

| 流量律 | $\rho(.25)$ | $\rho(.5)$ | $\rho(.75)$ | $\rho(1.0)$ |
|---|---|---|---|---|
| heavy_beta | 0.661 | 0.697 | 0.738 | 0.914 |
| heavy_poisson | 0.301 | 0.429 | 0.691 | 0.918 |

$\rho < 1$ 恒成立（TSN 修复），随 $\phi$ 单调升向 $\approx 0.92$；**$\rho$ 的律间差异正是 e2e onset 律间差异的来源**（Beta 的 TSN 修复更强 → e2e onset 更早，落在闸门区间内；Poisson 修复更弱 → e2e onset 略越闸门 B）。

**诚实边界**：$\rho(\phi)$ 目前是**实测值、非闭式**。完整 e2e 闭式解尚须刻画**跨子帧的 CQF/AoS 记忆**（数据中 $\phi=1$ 时 e2e 略微超过 gb，即跨子帧结转）。**本节把 e2e onset 从"无闭式"推进为"双闸门闭式界定 + 一个明确待建模的修复因子"**；$\rho$ 的闭式化是下一个可做项。

---

### 2.8 修复因子 ρ 的闭式化与可辨识性（R199）

R198 把 $\rho(\phi)=\text{e2e\_gap}/\text{gb\_gap}$ 留作实测值。本节将其闭合，并给出一个**可辨识性结论**：**$\rho$ 不应当作独立建模目标**。

**结构事实（实测）**
- **(T1) TSN 转发率 $f$ 是解码负载 $D$ 的单变量函数，且与流量律无关**：把全部 26 个（律 × φ × 方案）单元按 $D$ 归并，两律落在同一条曲线上（如 $D\approx21.4$ 时 β 与 Poisson 同为 $f\approx0.706$）；
- **(T2)** 该曲线由**单参数指数**很好描述 $f(D)=e^{-D/D_0}$，$D_0\approx58.4$ flows/subframe（$D\in[3.7,24.2]$ 上 RMSE 0.042；两参数式仅改善到 0.038，故取简约式）。

**闭式（先闭 e2e gap）**
$$\boxed{\;\text{e2e\_gap}(\phi) = 1 - x(\phi)\,e^{-(D_b(\phi)-D_r(\phi))/D_0}\;},\qquad x=\frac{G_b}{G_r},\quad D=\frac{G}{sf},$$
$$\rho(\phi) = \frac{\text{e2e\_gap}(\phi)}{\text{gb\_gap}(\phi)}.$$

**可辨识性洞察（本节新结论）**：**直接对 $\rho$ 建模是病态的**——$\rho=(1-xy)/(1-x)$ 中的 $1/(1-x)$ 因子会在解码间隙小时（$x\to1$）放大 $f$ 的拟合误差。实测（`archive/legacy_5g/tools/q1_tsn_repair_factor_closedform.py` → `artifacts/legacy_5g/logs/q1_tsn_repair_factor_closedform.json`）：

| 目标 | 最大绝对误差 | 说明 |
|---|---|---|
| 直接闭 $\rho$ | 0.327 | 病态（`1/(1−x)` 放大） |
| 先闭 **e2e gap**（再导出 ρ） | **0.073** | 良态；β ≤0.034 |

但即便先闭 e2e gap，$\rho$ 的误差仍达 0.327（Poisson@φ=0.25）——因为那里 $\text{gb\_gap}=0.096$ 很小，除法再次放大。⇒ **结论：$\rho$ 不宜作为独立建模目标；应把（良态的）e2e gap 闭式化，$\rho$ 由其导出。** 这也部分解释了 R198 观察到的 $\rho$ 律间差异——部分是 $1/\text{gb\_gap}$ 的放大效应，而不全是物理差异。

**诚实边界**：残余 = $f(D)$ 拟合误差（RMSE 0.042）+ (T1) 律无关近似的偏差；$\phi=0.25$ Poisson 处 e2e gap 误差 0.032 主要由后者贡献。

---

### 2.9 坍塌 onset 的跨模型稳健性与无量纲迁移律（R209）

> 本节针对**外部效度**这一最大剩余风险做两件**本地可做**的事：把"结论是否只是某个模型实现的产物"变成可检验的问题（§2.9.1），并把坍塌约化为**无量纲群**以使其可迁移（§2.9.2）。两件都**零仿真**。

#### 2.9.1 跨模型稳健性：现象稳健，数值敏感（R209-A）

`archive/legacy_5g/tools/crosscheck_collapse_onset_robustness.py` → `artifacts/legacy_5g/logs/collapse_onset_robustness.json/md`。

**Part A（S1 残差是精确离散残差，不是测量噪声）**：rank-mod-$K$ 下 slot-0 计数为 $\sum_p \lceil n_p/K\rceil$，故

$$w_0(0) - \tfrac{1}{K} \;=\; \frac{\sum_p \big((-n_p) \bmod K\big)}{K N} \;\le\; \frac{C(K-1)}{K N},$$

即 R196-R198 记为"测量分辨率"的 $0.0043$ 实为**闭式离散残差**；由该式反推 census 规模 $N \gtrsim 523$，与其实际量级一致。**该律在 $K \mid n_p$ 时精确**，残差随 $N$ 缩小而增大。

**Part B（把模型逐项扰动，看 onset 移动多少）**。平台参数固定在生产值（$K=4$、$N_{CTU}=16$、实测 $\Lambda$），只动**建模选择**：

| 子集 | 变体数 | 有 onset | $\phi^*$ 范围 | 跨度 |
|---|---|---|---|---|
| **合理核心**（两种碰撞统计 × 两种有上限重传 × SIC ∈ {0, 0.05}） | 16 | 16 | 0.2353 – 0.2729 | **0.0376** |
| 全模型族（+ `single_attempt` + SIC=0.10 两个退化臂） | 24 | 18 | 0.2357 – 0.5185 | 0.2828 |
| 平台参数（$K$、$N_{CTU}$、$\Lambda$） | 18 | 18 | 0.1902 – 0.3226 | 0.1324 |

**三条结论**：
1. **在合理核心内，把同一个模型换个写法，onset 只移动 0.038**——即 $0.2381$/实测 $0.25$ 这个数是**模型形稳健**的；0.28 的大跨度由 `single_attempt` 与 $\chi=0.10$ 两个退化臂贡献，不是碰撞统计造成的。
2. **`no_cap`（重传无上限）使坍塌完全消失**（108/108 个 `no_cap` 变体全部无 onset）。这是本节**最强的结构性结果**：它**识别出一个成因**（有限重传上限 $K_{\max}$）而非拟合一个数值——$K_{\max}$ 是坍塌的**必要条件**。
3. **平台跨度 0.132 不是模型伪影**，是设计灵敏度：换 $K$ 或改配竞争池会让 onset 移动这么多。

**写作建议（重要）**：**可主张**——onset 存在、由有限重传驱动、在生产模型配置下位于 $0.2381$（闭式）/$0.25$（实测）。**不可主张**——onset 是与模型无关的常数；它应始终**连同模型配置一起**报告。

#### 2.9.2 无量纲迁移律：坍塌是中等负载现象（R209-B）

`archive/legacy_5g/tools/derive_collapse_transfer_law.py` → `artifacts/legacy_5g/logs/collapse_transfer_law.json/md`。

与其断言"别的对齐竞争系统也该坍塌"（那需要编造别系统的参数），不如做**真正让结论可迁移的事**——约化为无量纲群：

$$\boxed{\ \mu \;=\; \frac{\Lambda}{K\,N_{\text{CTU}}}\ }\qquad(\text{每槽到达量，以竞争池为单位})$$

onset 方程只通过 $(\mu, K, K_{\max}, \mathrm{thr})$ 依赖平台。

**左边界（本节实测的硬结论）**：**存在阈值 $\mu_{\min}$，低于它就没有坍塌**——因为 $\mu \to 0$ 时无碰撞，$q \to 1$，对齐损失 $\to 0$ 而右端恒为 $\Lambda\cdot\mathrm{thr}>0$，方程无解。实测 $\mu_{\min}$ 随 $K_{\max}$ **单调上升**：

| $K_{\max}$ | 0 | 1 | 2 | **3（生产）** | 5 | 10 |
|---|---|---|---|---|---|---|
| $\mu_{\min}$（$\mathrm{thr}=0.05$） | 0.05 | 0.10 | 0.15 | **0.20** | 0.25 | 0.40 |

即**重传上限越大，系统能吸收的负载越多，越需要更高的负载才出现坍塌**——这是一条可迁移的、有设计含义的律。生产工况 $\mu = 49.702/(4\times16) = 0.777$ **落在窗口内**（实证）。

**右侧闭合的诚实状态**：$\mu \to \infty$（饱和）时 $\phi^*$ 条件退化为 $w_0(\phi^*) = \mathrm{thr}$，而 $w_0 \ge 1/K$，故需 $\mathrm{thr} \ge 1/K$；对 $\mathrm{thr} < 1/K$ 应无解。但**本次扫描（$\mu \le 60$）未触及闭合**，且高 $\mu$ 处的 onset 是**退化的**（$\phi^*$ 钉在边界 $1.0$ 而非内移）。故本节**只主张左边界**，右侧闭合列为未验证的渐近预期。

**必要条件清单（可逐项 toggle 检验）**：

| 编号 | 条件 | 缺失时 |
|---|---|---|
| C1 | 相位对齐 | 随机相位 = $\phi=0$（完全铺展）⇒ 无 onset |
| C2 | 周期到达 | 无帧结构可集中 |
| C3 | 共享竞争池 | 无跨设备干扰 ⇒ 无坍塌 |
| C4 | **有界重传** | `no_cap` ⇒ $q=1$ ⇒ 坍塌消失（R209-A 实测） |
| C5 | 无时钟随机化 | 随机相位 = $\phi=0$ ⇒ 无 onset |

**迁移主张（可支撑的部分）**：任何具备"对齐时间格 + 周期到达 + 共享竞争池 + **有限重传帽**"的系统都落在同一 $(\mu, K_{\max})$ 图像内；生产 5G-TSN 位于 $\mu = 0.777$。**这是参数化的预测，不是对别系统的测量**——每个实例化都是未来工作可证伪的目标。

---

## 支柱三：网关批服务最优性定理的推广与二分图匹配对偶性

### 3.1 抽象时隙批服务模型完全数学定义
考虑离散时隙索引 $t \in \mathcal{T} = \{0, 1, \dots, T-1\}$。
- 每个时隙 $t$ 具有恒定服务容量 $C \in \mathbb{N}^+$（在本项目中 $C = 3$）；
- 到达流集合 $\mathcal{F}$，每个流 $f \in \mathcal{F}$ 具有三元组属性：
  $$(r_f, l_f, W_f)$$
  其中 $r_f \in \mathcal{T}$ 为到达网关的时隙（Release Time），$l_f \in \mathcal{T}$ 为端到端截止时隙（Global Deadline），$W_f \in \mathbb{N}^+$ 为网关同步鲜度窗口（在本项目中统一为常数 $W_f = 2$）。
- 定义流 $f$ 的**有效服务窗口**为区间 $\mathcal{I}_f = [r_f, e_f]$，其中：
  $$e_f = \min(r_f + W_f, \; l_f)$$
  流 $f$ 只能在其有效窗口 $\mathcal{I}_f$ 内的某一时隙 $t \in \mathcal{I}_f$ 被分配服务，且单个时隙被服务的流总数不超过 $C$。若在 $e_f$ 之前未被服务，该流被淘汰。
- **优化目标**：最大化整个时间周期内成功按期服务的流总数：
  $$\max \sum_{f \in \mathcal{F}} \mathbb{I}(\text{流 } f \text{ 在其区间 } \mathcal{I}_f \text{ 内被服务})$$

### 3.2 离线最大二分匹配对偶模型（Bipartite Matching Formulation）
构建二分图 $G = (\mathcal{F}, \mathcal{S}, \mathcal{E})$：
- 左侧顶点集为流集合 $\mathcal{F}$；
- 右侧顶点集为时隙服务槽集合 $\mathcal{S} = \{ (t, c) \mid t \in \mathcal{T}, c \in \{1, \dots, C\} \}$，总容量为 $C \cdot |\mathcal{T}|$；
- 边集合 $\mathcal{E}$：若流 $f$ 可在时隙 $t$ 被服务（即 $r_f \le t \le e_f$），则在顶点 $f$ 与所有的 $(t, c)$ 之间建立一条边。

根据 **Hall 婚配定理（Hall's Marriage Theorem）与最大流最小割定理（Max-Flow Min-Cut Theorem）**，系统理论最大可服务流数等于该图的最大二分匹配 $|\mathcal{M}^*|$。
对于任意时段子集 $\mathcal{T}' \subseteq \mathcal{T}$，其可用服务能力为 $C \cdot |\mathcal{T}'|$。若在该区间内必须服务的流集合 $\mathcal{F}(\mathcal{T}') = \{ f \in \mathcal{F} \mid \mathcal{I}_f \subseteq \mathcal{T}' \}$ 满足：
$$|\mathcal{F}(\mathcal{T}')| > C \cdot |\mathcal{T}'|$$
则由抽屉原理，必有至少 $|\mathcal{F}(\mathcal{T}')| - C \cdot |\mathcal{T}'|$ 个流无法按期送达。

**推论 A.3（策略无关容量证书，Capacity Certificate Corollary）**：
> 任何在线或离线调度算法能够服务的最大流数严格受限于最小割界：
> $$\text{OPT} \le |\mathcal{F}| - \max_{\mathcal{T}' \subseteq \mathcal{T}} \left( |\mathcal{F}(\mathcal{T}')| - C \cdot |\mathcal{T}'| \right)^+$$
> 该差额由输入到达序列的过载窗口唯一确定，任何调度策略均无法突破该容量界。

### 3.3 定理 1 广义交换论证证明（Generalized Exchange Argument）
**定理 1（f-EDF 批服务最优性定理）**：
> 策略 $\pi_{\text{f-EDF}}$：在每个时隙 $t$，剔除已失效流（$e_f < t$），在所有就绪流 $\{f \mid r_f \le t \le e_f\}$ 中，贪心选取有效截止期 $e_f$ 最小的前 $\le C$ 个流予以服务。
> **该策略在时隙批服务模型下，对任意到达序列，均达到离线二分图最大匹配的最优解 $|\mathcal{M}^*|$。**

**证明过程（严密交换论证）**：
1. 设 $\mathcal{M}_{\text{OPT}}$ 为该二分图的一个离线最大匹配，$\mathcal{M}_{\text{EDF}}$ 为在线 f-EDF 生成的匹配。
2. 考虑两者发生分歧的最小时隙 $t_0$。
3. 假设在时隙 $t_0$，$\mathcal{M}_{\text{OPT}}$ 服务的流集合为 $S_{\text{OPT}}(t_0)$，而 $\mathcal{M}_{\text{EDF}}$ 服务的流集合为 $S_{\text{EDF}}(t_0)$，且存在流 $y \in S_{\text{EDF}}(t_0) \setminus S_{\text{OPT}}(t_0)$。
4. 根据 f-EDF 贪心选择准则，对于 $\mathcal{M}_{\text{OPT}}$ 在时隙 $t_0$ 服务的某个流 $x \in S_{\text{OPT}}(t_0) \setminus S_{\text{EDF}}(t_0)$，必然满足：
   $$e_y \le e_x$$
5. 我们构造一个新的离线解 $\mathcal{M}'_{\text{OPT}}$：
   - 在时隙 $t_0$，将流 $x$ 替换为流 $y$；
   - **关于流 $x$ 的后续调度**：
     - 若流 $y$ 在原 $\mathcal{M}_{\text{OPT}}$ 中在后续时隙 $t' > t_0$ 被服务，则由于 $t_0 < t' \le e_y \le e_x$，流 $x$ 在时隙 $t'$ 显然同样处于有效窗口内（$t' \le e_x$ 成立）。因此，直接让流 $x$ 顶替流 $y$ 在时隙 $t'$ 的服务位置，匹配总数守恒，交换合法；
     - 若流 $y$ 在原 $\mathcal{M}_{\text{OPT}}$ 中从未被服务，则在 $t_0$ 服务 $y$ 后，哪怕流 $x$ 不再被服务，新解的总成功数仍与原解相等（$+1 - 1 = 0$）；若 $x$ 后续还有空槽可插入，成功数甚至 $+1$。
6. 因此，经有限次元素交换，可在不降低总服务数的前提下将 $\mathcal{M}_{\text{OPT}}$ 在时隙 $t_0$ 的决策完全转化为与 $\mathcal{M}_{\text{EDF}}$ 一致。
7. 由数学归纳法推导至整个时间区间，得 $\mathcal{M}_{\text{EDF}}$ 必为全局最大二分匹配。$\blacksquare$

### 3.4 工业与经典调度基准的横向对比（Comparative Study: FCFS, SP, Pure EDF, LLF vs f-EDF）

> **顶刊审稿人关键质实质询**：
> “在工业 IEEE 802.1Q 网络中，严格优先级（Strict Priority, SP）是行业标准，经典排队论首选 FCFS，经典实时系统首选 EDF 或最小松弛度优先（LLF）。所提 $f\text{-EDF}$ 相比这些外部基准有何质的飞跃？”

#### 3.4.1 传统策略在 5G-TSN 复合接口上的理论缺陷
1. **严格优先级（Strict Priority, SP）的“次级流饿死死亡”**：
   - 工业标准 SP 优先保障紧急控制流（ES, Priority 0），但无视鲜度窗口。当突发控制流连续涌入时，闭环流（CL）与告警流（LA）在队列中长期滞留，超过鲜度窗口 $W = 2$ slots，引发不可逆的过期淘汰（Stale Drops）。实测显示 SP 在重载下产生数倍于 $f\text{-EDF}$ 的过期丢包。
2. **纯截止期优先（Pure EDF）与最小松弛度优先（LLF）的“鲜度盲区（Freshness-Blindness）”**：
   - 经典 EDF/LLF 仅依据全生命周期截止期 $t_{\text{gen}} + D_f$ 或动态松弛度排序，其排序空间跨度为数十个时隙；
   - 然而，CQF 确定性网关具有刚性的同步鲜度约束 $W = 2$ slots（到站后两时隙内必须注入，否则错失 CQF 周期）。经典算法若优先调度了虽紧急但已无法在 $W=2$ 窗口内完成 CQF 对齐的流，将同时造成该流违例并连带饿死其他本可按期交付的鲜度临界流。
3. **所提 $f\text{-EDF}$ 的批最优性（Batch-Optimal Duality）**：
   - $f\text{-EDF}$ 采用有效截止期 $e_f = \min(a_f + W, l_f)$，将长期截止期与短期鲜度窗口二元统一；同时实施到站不可行流的主动剔除（Proactive Purge），杜绝“死流占槽”，在数学上严格达到了离线二分图最大匹配界。

#### 3.4.2 全量实测验证数据（Verified by `archive/legacy_5g/tools/evaluate_extended_comparative_study.py`）
在 100 子帧多用户工业混合流（$\phi = 0.75$, 10000 设备, 5 seeds 42..46）下，网关调度横向评测结果如下：

| 调度算法 | 核心排序准则 | Heavy (Beta) E2E 交付流数 | 交付率 (%) | Heavy (Poisson) E2E 交付流数 | 交付率 (%) | 过期丢包 (Stale) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Strict Priority (SP)** | 业务等级 (ES > CL > LA) | 720.0 $\pm$ 30.9 | 75.13% | 731.6 $\pm$ 57.6 | 74.83% | 1.0 $\sim$ 3.8 流 |
| **Pure Classic EDF** | 绝对截止期 $t_{\text{gen}} + D$ | 720.2 $\pm$ 30.5 | 75.15% | 731.4 $\pm$ 57.4 | 74.82% | 0.8 $\sim$ 3.2 流 |
| **Least Laxity (LLF)** | 动态松弛度 $L_f(t)$ | 720.2 $\pm$ 30.5 | 75.15% | 731.4 $\pm$ 57.4 | 74.82% | 0.8 $\sim$ 3.2 流 |
| **Hash-Unbiased** | 原论文伪随机批选择 | 719.6 $\pm$ 30.9 | 75.08% | 730.2 $\pm$ 55.6 | 74.69% | 1.4 $\sim$ 3.6 流 |
| **$f\text{-EDF}$ (Ours)** | **有效鲜度截止期 $\min(a_f+W, l_f)$** | **721.0 $\pm$ 30.8** | **75.23%** | **732.4 $\pm$ 57.7** | **74.92%** | **0.0 (零过期丢弃)** |

**结论（诚实口径）**：$f\text{-EDF}$ 实现了全场景过期丢弃清零（0.0 Stale）。但在**交付总数/成功率**上，它与 SP / Pure EDF / LLF / Hash 的差异均落在 95% 置信区间之内（720.0–721.0 流、75.1%–75.2%，$\pm 30$ 量级）——**统计上不可分**。因此本文不主张对基线的"严格占优"，而主张**"交付数持平 + 过期丢包消除（0.0 vs 0.8–3.8 流）"**这一更窄、可辩护的优势；$f\text{-EDF}$ 的真正理论增量在定理 1 的最优性（逐位达离线匹配最优）与残差容量证书，而非平均交付数的提升。

---

### 3.5 两层的可解耦条件与联合次优间隙（R208；方向 B）

Scheme 1（ABP/DBP 相位指派）作用在 5G 侧的**碰撞域**，Scheme 2（f-EDF 桥排序）作用在 TSN 网关的**转发域**。二者被独立设计、独立求解；本节回答"逐层独立最优何时等于联合最优"。

**记号**：$\varphi$ 为相位指派（层 1 决策）；$J(\varphi) = C_{5G}(\varphi) + C_{\text{TSN}}(\varphi)$ 为联合目标，其中 $C_{\text{TSN}}(\varphi)$ 是层 2 在给定到达剖面下**已取最优**的代价。

> **引理 B0（层 2 不产生反向约束）**：f-EDF 对**任意**到达序列达到离线二分匹配最优（定理 1 / §3.3 广义交换论证）。故 $C_{\text{TSN}}(\varphi)$ 对层 1 的决策是一个**函数**而非**约束**——层 1 不受层 2 反馈限制，联合问题等价于在 $\varphi$ 上最小化 $J$。
> *这是"两层可解耦"的**结构性**前提：层 2 之所以不耦合回层 1，是因为它对**任何**输入都已最优。*

> **命题 B1（联合最优的充分条件）**：设 $\varphi_1^* \in \arg\min_\varphi C_{5G}$、$\varphi_2^* \in \arg\min_\varphi C_{\text{TSN}}$，则
> $$\arg\min_\varphi C_{5G} \;\cap\; \arg\min_\varphi C_{\text{TSN}} \;\ne\; \varnothing \quad\Longrightarrow\quad J(\varphi_1^*) = \min_\varphi J(\varphi),$$
> 即**两层最优相位集合相交时，逐层独立最优就是联合最优**。
> *证明*：取 $\varphi^* \in \arg\min C_{5G} \cap \arg\min C_{\text{TSN}}$。对任意 $\varphi$，$J(\varphi) = C_{5G}(\varphi) + C_{\text{TSN}}(\varphi) \ge \min C_{5G} + \min C_{\text{TSN}} = C_{5G}(\varphi^*) + C_{\text{TSN}}(\varphi^*) = J(\varphi^*)$。$\blacksquare$

> **命题 B2（一般情形的联合次优间隙上界）**：若层 1 只解到自身间隙 $g_1$（相对 $\min C_{5G}$），则
> $$J(\varphi_1) - \min_\varphi J(\varphi) \;\le\; g_1 \;+\; \underbrace{\Big[\max_\varphi C_{\text{TSN}}(\varphi) - C_{\text{TSN}}(\varphi_2^*)\Big]}_{=:\ \Gamma\ \text{(失配项)}} ,$$
> 其中 $\Gamma$ 只依赖层 2 代价在层 1 可行域上的**振幅**。由 P7，层 1 的输出被限制在每个活跃帧的每槽偏差 $\le \Delta = C(1 - 1/K)$ 之内；对凸的 $C_{\text{TSN}}$ 得 $\Gamma \le \tfrac{1}{2}\Delta^2 F''(\bar M)/F(\bar M)$（**与 P10 同形**），即**失配代价是二阶的、随帧负载增长而消失**。

**相交的构造性理由（两层被同一相位最小化）**：均衡相位使两个层面**同时**最优——
- **碰撞层**：均衡是琴生等号点，$\min_\varphi C_{5G}$ 在均衡相位取到（P0）；
- **网关层**：均衡使每槽负载相等，P9 的类分组惩罚与 R179 的 slot-0 饱和**同时**消失（R179 实测：把全部周期流灌入 slot 0，网关饱和于 2700 e2e 流，且**与无线成功数无关**），而铺展正是层 1 唯一的控制量。

两个 argmin 因此**共享均衡相位**，B1 的相交条件按构造成立——**不需要**"瓶颈在哪一层"这类区制假设。

**生产区制下的实测评据（不是假设，是已有证据的方向性合成）**：
1. **层 1 不应追逐译码数**——R182 的"5G 译码容量冗余"：同一均衡相位下把译码量放大到 2.1 倍（det_hi_bal，gb5g 13804/14029）反而 e2e 更差（phi=0.75 时 4645$\pm$83 vs 4493$\pm$71；纯周期族 ABP 反而 **领先 +1135$\pm$56**，同时**少译 2.36 倍**流：6422 vs 15162）。这说明层 1 的目标**不应**是最大化译码数，而应是最小化到达失衡——**正是层 2 的 argmin 方向**。
2. **层 2 的损失由到达铺展唯一决定**——R179 的 slot-0 饱和（把全部周期流灌入 slot 0 时网关饱和于 2700 e2e 流，与无线成功数无关），而铺展正是层 1 唯一的控制量。
$\Rightarrow$ 生产区制下 $\arg\min C_{5G} \cap \arg\min C_{\text{TSN}} \ne \varnothing$，**联合最优 = 逐层独立最优，两层设计无需协同信令**——这与"零信令确定性"主叙事自洽。

**边界（必须声明）**：B1 的全部内容就是"两个 argmin 相交"。此处须区分**两个不同问题**：
- **"哪个闸门先到期"**（§2.7）决定的是**退化起点的位置**——生产阈值 $\mathrm{thr} = 5\% < \mathrm{thr}^* \approx 0.10$，实测 e2e onset 0.250 / 0.321，即生产落在 **5G 受限侧**；
- **"两层是否偏好同一相位"**（本节）决定的是**能否解耦**——而该相交由"两层被同一个均衡相位最小化"**构造性地**保证（见上），与哪一闸门先到期**无关**。

因此 §2.7 的 5G 受限判定**不影响** B1。B1 真正的失效情形是**两层偏好相反**，即层 1 转而偏好**失衡**：这恰在 $F$ 越出凸窗口（$\bar M \ge 2N_{\text{CTU}}$，$F$ 转凹，均衡不再最小化 $\sum_k F$，见 §1.5.3）时发生——此时层 1 的 argmin 移向集中，与层 2 的铺展偏好相反，B1 不再保证，只能退到 B2 的上界。生产工况每槽负载 $\approx 12.5 < 2N_{\text{CTU}} = 32$ **在窗口内**，故 B1 适用。

---

## 支柱四：物理层非理想 SIC 干扰残差与信道不确定性鲁棒性边界

顶级无线通信期刊（IEEE TWC / JSAC）极为关注**非理想物理层信道（Channel Imperfections）**与**串行干扰消除误差传播（SIC Residual Interference & Error Propagation）**。

### 4.1 非理想 SIC 解码与残余干扰模型
在多用户 NOMA 并发接入中，基站按接收功率降序进行 SIC 解调：$P_1 \ge P_2 \ge \dots \ge P_U$。
- **理想 SIC**：成功解调前一个用户的信号后，可将其功率从接收信号中 100% 消除。
- **非理想 SIC（实际物理信道）**：由于信道估计误差（CSI Error）与硬件损伤，解调后消除存在残余系数 $\chi \in [0, 1]$（通常 $\chi \in [0.01, 0.1]$）。
第 $u$ 个信号解码时的等效信干噪比（SINR）精确闭式表达式为：
$$\gamma_u = \frac{P_u}{\sum_{j=1}^{u-1} \chi P_j + \sum_{j=u+1}^{U} P_j + N_0}$$
其中 $\sum_{j=1}^{u-1} \chi P_j$ 为前面已解码用户的残余多址干扰，$N_0$ 为热噪声功率。

### 4.2 到达均衡机制对 SIC 误差传播的抑制机理
**定理 A.4（到达均衡降低多用户干扰方差与提升 SIC 成功率）**：
> 设在单 CTU 上并发的用户数为 $U$。当 $U$ 增加时，分母中末项未消除干扰 $\sum_{j=u+1}^U P_j$ 与残余干扰 $\sum_{j=1}^{u-1} \chi P_j$ 呈线性增长，导致满足 $\gamma_u \ge \gamma_{\text{th}} = -3\text{ dB}$ 的可解码用户数迅速归零。
> 
> 在对齐模式下，$U \sim \text{Binomial}(N_0^{\text{align}}, \frac{1}{N_{\text{CTU}}})$，其均值 $\mathbb{E}[U^{\text{align}}] \approx 3.75$（重载时峰值 $> 12$）；
> 在 ABP 均衡下，$U \sim \text{Binomial}(N_s^{\text{ABP}}, \frac{1}{N_{\text{CTU}}})$，其均值降为 $\mathbb{E}[U^{\text{ABP}}] \approx 0.94$。

### 4.3 复合真实物理层信道模型（瑞利衰落 + 功控误差 PCE + 非理想 SIC）

> **顶刊无线审稿人深水区防御**：
> 现有大量文献简单假设“接收功率由理想功控完美均一化”。在实际工业厂房环境中，多径瑞利衰落（Rayleigh Fading）与开环功控误差（Power Control Error, PCE）普遍存在，导致到达基站的信号功率呈现剧烈随机起伏。

#### 4.3.1 复合物理层信号与 SINR 模型
设第 $k$ 个用户在特定 CTU 上的等效接收功率为复合随机变量：
$$P_k^{\text{rx}} = P_0 \cdot |h_k|^2 \cdot 10^{\frac{\xi_k}{10}}$$
其中：
- $P_0$ 为名义标称发射功率；
- $h_k \sim \mathcal{CN}(0, 1)$ 为独立同分布的小尺度瑞利快衰落，其信道增益模方服从指数分布 $|h_k|^2 \sim \text{Exp}(1)$；
- $\xi_k \sim \mathcal{N}(0, \sigma_{\text{pce}}^2)$ 为工业上行开环部分功率控制（Fractional TPC）带来的残余误差（dB），在典型工厂车间中 $\sigma_{\text{pce}} \in [1.0, 3.0]\text{ dB}$。

基站接收机对所有并发用户按瞬时接收功率 $P_{(1)}^{\text{rx}} \ge P_{(2)}^{\text{rx}} \ge \dots \ge P_{(U)}^{\text{rx}}$ 进行动态升降序排序。第 $u$ 级信号解码的复合 SINR 为：
$$\gamma_{(u)} = \frac{P_{(u)}^{\text{rx}}}{\chi \sum_{j=1}^{u-1} P_{(j)}^{\text{rx}} + \sum_{i=u+1}^U P_{(i)}^{\text{rx}} + \sigma_{\text{noise}}^2}$$

#### 4.3.2 定理 A.4-bis（功率离散与衰落叠加下的稀疏化免疫定理）
**定理 A.4-bis**：
> 在复合信道（Rayleigh + PCE + 残余干扰 $\chi$）下，单 CTU 成功完全解调全部并发用户的概率等于各级条件解码概率的连乘积：
> $$P_{\text{succ}}(U) = \prod_{u=1}^U \mathbb{P}\left( \gamma_{(u)} \ge \gamma_{\text{th}} \;\Big|\; \text{前 } u-1 \text{ 级解码成功} \right)$$
> 随着并发数 $U$ 增加，$P_{\text{succ}}(U)$ 随级数呈超指数级衰减。
> ABP 通过跨域整型，使得单 CTU 并发数概率分布向零偏斜：
> $$\mathbb{P}(U \le 2) = e^{-\mu_{\text{ABP}}} (1 + \mu_{\text{ABP}} + \frac{\mu_{\text{ABP}}^2}{2}) \approx 92.9\% \quad (\mu_{\text{ABP}} \approx 0.95)$$
> 相比对齐模式下 $\mathbb{P}(U > 3) \approx 51.6\%$（$\mu_{\text{align}} \approx 3.75$），ABP 将单 CTU 并发度的数学期望压至 $\mathbb{E}[U] \approx 0.95$，使得绝大多数接入无需经历多级误差累积。

#### 4.3.3 单时隙链路级蒙特卡洛验证（Link-level Monte Carlo Probe）
在典型工业工况（$\chi = 0.05$, $\gamma_{\text{th}} = -3\text{ dB}$）下，扫描功控误差 $\sigma_{\text{pce}}$：
- 当 $\sigma_{\text{pce}} = 0.0\text{ dB}$（理想功控）时：对齐基线成功率 67.17%，ABP 均衡达到 **97.10%**（优势 **+29.92 pp**）；
- 当 $\sigma_{\text{pce}} = 1.5\text{ dB}$（中等误差）时：对齐基线成功率 68.47%，ABP 均衡达到 **96.74%**（优势 **+28.27 pp**）；
- 当 $\sigma_{\text{pce}} = 3.0\text{ dB}$（恶劣工况）时：对齐基线成功率 68.95%，ABP 均衡保持在 **96.15%**（优势 **+27.20 pp**）。
**结论**：即使引入剧烈的小尺度衰落与功控起伏，到达均衡抑制深堆叠并发的核心物理机制依然稳如磐石！

#### 4.3.4 全系统端到端多子帧仿真闭环（End-to-End Simulation Closed-Loop & Empirical Results）

> **顶刊深水区关键跨越**：
> 审稿人常质疑“链路级蒙特卡洛仿真脱离了端到端排队与调度上下文”。为此，我们将小尺度连续瑞利快衰落（$|h|^2 \sim \text{Exp}(1)$）、开环残余功控误差（$\sigma_{\text{pce}} \in [0, 3.0]\text{ dB}$）以及非理想 SIC 残余干扰消除系数（$\chi \in [0, 0.10]$）**全量打通至 5G 无线接入 + TSN 网关队列 + 802.1Qch CQF 交换网络的全流程端到端仿真管线**。
>
> 验证探针脚本：`archive/legacy_5g/tools/evaluate_continuous_fading_robustness.py`
> 原始实测日志：`artifacts/legacy_5g/logs/continuous_fading_e2e_results.json`

在 100 子帧多用户工业混合流量（$\phi = 0.75$, 10000 设备）严苛工况下，全网格（36 个端到端仿真单元）测试实测数据如下：

1. **Heavy (Beta) 场景全参数网格端到端性能表现**：
   - **$\sigma_{\text{pce}} = 0.0\text{ dB}$（理想功控基准）**：
     - $\chi = 0.00$：5G 解码对齐 63.71% vs ABP 74.68%（+10.97 pp）；E2E 准时交付对齐 63.11% vs ABP 74.58%（**+11.47 pp**）
     - $\chi = 0.05$：5G 解码对齐 63.61% vs ABP 74.58%（+10.97 pp）；E2E 准时交付对齐 63.01% vs ABP 74.48%（**+11.47 pp**）
     - $\chi = 0.10$：5G 解码对齐 63.71% vs ABP 74.58%（+10.87 pp）；E2E 准时交付对齐 63.11% vs ABP 74.48%（**+11.37 pp**）
   - **$\sigma_{\text{pce}} = 1.5\text{ dB}$（工业标准功控误差工况）**：
     - $\chi = 0.00$：5G 解码对齐 63.41% vs ABP 76.97%（+13.56 pp）；E2E 准时交付对齐 63.11% vs ABP 76.67%（**+13.56 pp**）
     - $\chi = 0.05$：5G 解码对齐 63.41% vs ABP 77.07%（+13.66 pp）；E2E 准时交付对齐 63.11% vs ABP 76.87%（**+13.76 pp**）
     - $\chi = 0.10$：5G 解码对齐 63.31% vs ABP 76.87%（+13.56 pp）；E2E 准时交付对齐 63.01% vs ABP 76.67%（**+13.66 pp**）
   - **$\sigma_{\text{pce}} = 3.0\text{ dB}$（恶劣多径与深度衰落工况）**：
     - $\chi = 0.00$：5G 解码对齐 64.61% vs ABP 77.47%（+12.86 pp）；E2E 准时交付对齐 64.31% vs ABP 77.37%（**+13.06 pp**）
     - $\chi = 0.05$：5G 解码对齐 64.51% vs ABP 77.47%（+12.96 pp）；E2E 准时交付对齐 64.21% vs ABP 77.37%（**+13.16 pp**）
     - $\chi = 0.10$：5G 解码对齐 64.51% vs ABP 77.47%（+12.96 pp）；E2E 准时交付对齐 64.21% vs ABP 77.37%（**+13.16 pp**）

2. **Heavy (Poisson) 场景全参数网格端到端性能表现**：
   - 无论 $\sigma_{\text{pce}} \in [0.0, 3.0]\text{ dB}$ 还是 $\chi \in [0.0, 0.10]$，ABP 在端到端交付率上始终保持 **+9.83 pp 至 +12.05 pp** 的显著稳定增益。
   - 全网格 36 单元 **ABP 全正率（All-Positive Rate）达到 100%（18/18 对比组全部为正）**，端到端交付增益均值达 **+11.88 pp**。

3. **理论闭环与核心洞见**：
   - **衰落起伏与残余干扰的“漏斗屏蔽效应”**：在对齐基线下，时隙 0 的过载碰撞是首要死因，物理层衰落使部分原本勉强可解的信号跌破门限；而 ABP 将瞬时负荷削减至 $1/K$，为 SIC 解码留出了宽裕的抗衰落余量。
   - **跨域零损耗贯通**：从 5G 解码成功率到 TSN 端到端按期交付率，ABP 的增益未发生衰减（E2E 增益与 5G 增益高度重合），验证了网关批调度对物理层增强的 100% 保持能力，彻底打通了物理层衰落至上层端到端时延确定性的完整证据链。

---

## 支柱五：跨域大一统帕累托最优范式与零信令边界定理 (Unified Cross-Layer Pareto Optimality)

为攻克 IEEE JSAC / TWC 等顶刊对于“跨层协同是否具备全局最优性”的哲学审视，我们将无线接入、网络排队与网关批服务贯通，构建统一的多目标优化数学规划。

### 5.1 跨域联合多目标规划问题定义
定义系统调度策略 $\boldsymbol{\pi}$。跨域系统追求三大相互制约的性能指标：
1. 无线接入层流加权碰撞率：$\bar{P}_{\text{coll}}(\boldsymbol{\pi})$；
2. 跨域传输端到端归一化时延期望：$\bar{D}_{\text{norm}}(\boldsymbol{\pi}) = \mathbb{E}[D_{\text{e2e}}] / D_{\text{target}}$；
3. TSN 网关缓冲区溢出丢包率：$P_{\text{overflow}}(\boldsymbol{\pi})$。

构建拉格朗日多目标加权联合标量化泛函：
$$\min_{\boldsymbol{\pi} \in \Pi} \mathcal{L}(\boldsymbol{\pi}; \mathbf{w}) = w_1 \bar{P}_{\text{coll}}(\boldsymbol{\pi}) + w_2 \bar{D}_{\text{norm}}(\boldsymbol{\pi}) + w_3 P_{\text{overflow}}(\boldsymbol{\pi})$$
其中权重满足 $w_1, w_2, w_3 \ge 0, \sum_i w_i = 1$。
系统约束条件：
- **物理拓扑与容量约束**：TSN 网关缓冲容量 $Q_{\text{pending}} \le 24$，时隙批服务容量 $C = 3$；
- **信息因果与信令约束（Zero-Signaling Constraint）**：设备侧无需基站交互任何动态 Grant 信令开销，控制信令开销 $\mathcal{O}_{\text{signaling}} = 0$。

### 5.2 命题 A.5（零信令去中心化的经验帕累托占优）
**命题 A.5（经验性，非形式化最优性证明）**：
> 设 $\boldsymbol{\pi}_{\text{ABP+fEDF}}$ 为本课题提出的去中心化确定性到达均衡与网关 f-EDF 批调度联合策略。
> **在与对齐基线的标量化对比中（三组权重），$\boldsymbol{\pi}_{\text{ABP+fEDF}}$ 在零即时信令约束下取得了一致的经验帕累托占优（综合代价 $-34.9\%$ ~ $-38.0\%$）。**
>
> **诚实边界**：本命题是**数值证实的经验占优**，不是形式化最优性定理——它 (i) 只对比单一基线（对齐基线），未遍历可行策略集 $\Pi$；(ii) 依赖人为选取的标量化权重 $\mathbf{w}$。因此正文不得表述为"定理"或"全局 Pareto 最优"，亦不得据此主张对中心化理想策略的最优性。

**实测 Pareto 代价对比（verified by probe, $\Lambda = 60$）**：
- **均衡型方案** ($w = [0.5, 0.3, 0.2]$)：对齐基线综合代价 0.7867，ABP 仅为 **0.4977**（**综合开销降低 -36.73%**）；
- **接入优先方案** ($w = [0.7, 0.1, 0.2]$)：对齐基线综合代价 0.7694，ABP 仅为 **0.4768**（**综合开销降低 -38.03%**）；
- **低时延优先方案** ($w = [0.2, 0.6, 0.2]$)：对齐基线综合代价 0.8127，ABP 仅为 **0.5291**（**综合开销降低 -34.90%**）。

---

## 支柱六：通用一区期刊（TWC/JSAC/TII/IoT-J）创新点重构与投稿决策指南

为了脱离单一 TCCN 期刊的狭隘定位，本课题将核心技术成果解构成面向三大顶刊方向的模块化表达：

```
                              通用一区期刊投稿多轨战略
                                         │
         ┌───────────────────────────────┼───────────────────────────────┐
         ▼                               ▼                               ▼
【轨道 A：无线通信顶刊】         【轨道 B：工业网络顶刊】         【轨道 C：智能与认知顶刊】
 IEEE TWC / TCOM / JSAC           IEEE TII / IoT-J / TNSM          IEEE TCCN / IEEE TAI
 强调:                           强调:                           强调:
 • 闭式碰撞概率与 SINR 分析      • 5G-TSN 跨域标准融合 (CQF/TAS) • 强化学习因果消融边界
 • 严密网络演算与 WCTT 边界      • 端到端工业时延确定性保证      • 100ms 竞争侧格点分类器
 • 非理想 SIC 误差传播鲁棒性     • 工业混合流量调度与工程可落地  • "数据面执行+认知面感知"解耦
```

### 5.1 投稿目标定位与论文侧重点调整表

| 目标期刊 | 期刊性质与影响因子 | 最佳论文标题建议 | 核心理论展示侧重（按本集章节） | 审稿人预期管理重点 |
| :--- | :--- | :--- | :--- | :--- |
| **IEEE Transactions on Wireless Communications (TWC)** | 无线通信顶级期刊 (Q1 / TOP) | *Deterministic Arrival-Balanced Grant-Free NOMA for Mixed-Traffic Uplinks in 5G-TSN Networks* | 重点呈现 **支柱一（碰撞闭式解与琴生下界）** 与 **支柱四（非理想 SIC 残余干扰抑制）** | 强调无线物理层/MAC层建模严谨性，证明 ABP 达到了理论碰撞概率下界。 |
| **IEEE Transactions on Industrial Informatics (TII)** | 工业信息学/工业互联顶刊 (Q1 / TOP) | *End-to-End Deterministic Flow Scheduling for 5G-TSN Industrial IoT via Two-Layer Orthogonal Optimization* | 重点呈现 **支柱二（跨域网络演算与 WCTT 上界）** 与 **支柱三（f-EDF 批服务最优定理）** | 强调工业控制流的硬实时保证，展示对 3GPP 与 IEEE 802.1Qch 标准的零信令落地。 |
| **IEEE Internet of Things Journal (IoT-J)** | 物联网旗舰顶刊 (Q1 / TOP) | *Joint Flow Scheduling and Deterministic Delay Bounds for Massive Industrial Access in 5G-TSN Uplinks* | 均衡呈现 **支柱一（海量接入碰撞）**、**支柱二（时延界）** 与 **支柱三（批调度）** | 强调海量设备接入容量（10k~50k）、能量/信令开销为零、端到端高保留率。 |
| **IEEE Journal on Selected Areas in Communications (JSAC)** | 通信领域殿堂级期刊 (Q1 / TOP) | *Phase-Alignment Collapse and Dual-Balanced Repair in 5G-TSN: Theory, Bounds, and Unified Optimization* | 完整呈现 **全部四大理论支柱（闭式解 + 网络演算 + 对偶定理 + 误差分析）** | 要求全篇具备无懈可击的数学推导，证明从物理层到网关排队的全局闭环。 |

---

### 5.2 论文核心贡献点（Q1 顶刊通用版 Contribution 表达）

在投稿任何上述一区顶刊时，建议采用以下具有高度理论厚度与工程说服力的三段式贡献总结：

1. **理论机理与科学发现（Finding & Analytical Modeling）**：
   首次系统证明了 5G-TSN 上行混合流量中存在“时隙相位对齐坍缩”现象。给出了多用户竞争碰撞概率的闭式解析模型，运用琴生不等式证明了时隙均匀离散化对碰撞概率的下凸极小化性质，从理论上揭示了解码受限退化的物理本质。
2. **两层正交机制与数学最优性证明（Two-Layer Orthogonal Optimization & Proofs）**：
   - **无线接入层**：提出了确定性到达均衡机制族（ABP / DBP），利用代数构造在零信令、零随机数开销下证明了时隙负载偏差恒 $\le 1$（命题 P1-P6），从根本上避免了专用授权带来的跨网关突发拥塞；
   - **网关协同层**：针对突发过载，提出了鲜度感知 f-EDF 批调度算法。通过交换论证证明了定理 1，数学上证明了其能达到离线二分图最大匹配的最优解，并给出了基于最小割的策略无关理论容量证书。
3. **确定性时延演算与非理想容错分析（Network Calculus & Robustness Verification）**：
   建立了 5G-TSN 跨域串联确定性网络演算模型，形式化推导了端到端最坏时延（WCTT）常数上界；系统分析并验证了在非理想 SIC 残余干扰（$\chi \in [0.01, 0.1]$）及信道阴影衰落干扰下，所提机制对多用户干扰传播的天然免疫稳健性。
