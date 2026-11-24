# Stage 8C-4K 预登记：曝光敏感度与FNT因果窗口调查

课题保持《面向6G-TSN混合流的虚拟队列引导强化学习调度研究》。本文件在4K新结果生成前登记。

## 冻结边界

G1～G7=true、G8=false。4J全部证据、合同、1280 ms轨迹、G4、H、Z/Y、exact O、旧policy/checkpoint不变。
不生成V3，不更新policy，不增加训练episode/seed，不语义读取认证集。离线CRN标签与在线observer严格隔离。

## 调查框

仅使用4J已经认定的7个严格SLA-FNT点（3F、4B）；全部2560个UL窗口/点做公共状态普查。
根轨迹为冻结B4在既有CRN0上的完整轨迹。候选框为至少两个H合法动作的所有窗口，不要求scalar G接近。
每窗口按SHA256(id|tick|4K-wide-v1)前64位小于2^64/8独立确定抽样，概率1/8，无结果依赖补样或根数上限。
全部合法动作枚举，因而覆盖structured top1/top2、margin、sensitivity及O保护选择；记录O向量支配与scalar gap。
每根沿用4J的CRN0/1/2；保留根之前已经开始的尝试（包括尚未解码），只替换根动作，统一B4续策略至完整FLUSH。
CRN0原动作必须恢复4J原始全部业务终点。调查不是总体DAW普查；明确报样本、确认下界、HT估计和未标注上界。

## 数学与唯一诊断规则

current N/M是已释放deadline报告分母/分子。N_contract只有业务合同显式预告总量时才合法；当前所有flow均无该字段。
S1/S2/S3推导见STAGE8C4K_SENSITIVITY_DERIVATION.md。不修改Z递推，不把敏感度称为新VQ。
唯一新增规则B6从冻结当前曝光d=N+q的势函数L=ΣZ²/(2d)+Σ(Y/T)²/2的一阶漂移推导：
G6(a)=Σ Z_i ΔO^X_ai/d_i − Σ_A Y_i ΔO^U_ai/T_i²。
q为当前public observation内、deadline尚未进入已释放watermark的已生成packet数；d=max(1,N+q)。
这是曝光条件化控制系数，不是normalized-Z队列；原Z/Y完整保留。d在根动作比较中冻结，不能当成精确长期比率/threshold优化。
B6与B1/B2/B4/B5在相同7点、相同3条既有CRN运行，共21个新增完整规则回放。无系数搜索。

## 因果判据（标签生成前冻结）

向量终点：on-time ratio、average positive SLA excess、satisfied flow ratio、worst miss、time excess（无A为N/A）。
ALW沿用4J：某个同一替代动作在3CRN中至少一项约束改善≥0.001，其余约束均不恶化，on-time下降≤0.01。
DAW进一步要求每条CRN总on-time包数变化绝对值≤1，且上述分布性约束稳定改善；availability不得恶化。
same-throughput DAW要求三条CRN总按期包数均完全相同。
确认密度DER=count/全部decision；DER_multi=count/全部多动作窗口；HT=count×8/分母只是概率样本估计，不是总体精确值。
重复门槛：同一可解释冲突类型至少8个DAW、至少2配置且含F；不将I区纳入。
简单规则单根解决比例：B6或B5选择本根已认证DAW动作的比例；不把其视为完整策略因果收益。
规则稳定改善：3CRN worst/excess均不恶化且至少一项严格改善，on-time损失≤1pp，availability不恶化；逐flow边界变化完整列出。
Startup lag标签：有限B首次≥2合法竞争后8个已释放结果内未获得相对常开候选的最大raw-Z优先，且首次最大Z时私有会话已经过去≥一半。
同时报告更宽的“早期未获最大Z”与全部时序，不通过此操作定义证明普遍启动迟滞。

## 可预测性与准入

仅做固定可解释比较器的leave-one-configuration-out诊断（margin、Z、S1、G、G6、retry、slack）。
训练配置以外测试，stable-sign子集精确率需≥70%且高于训练多数基线10pp；同时报告balanced accuracy、样本量、各fold。
不以动作相关性推导因果；CRN稳定标签仍限3条随机磁带和冻结续策略，不是显著性认证。
Route S须敏感度规则跨配置稳定改善、数学/因果合法；Route R还须简单规则未解决的重复DAW、预测通过、Scale有证据。
本轮无论结果如何不建V3、不训练policy；G8保持false。
