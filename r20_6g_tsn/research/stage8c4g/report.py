"""Build auditable research documents from fixed artifacts; no model fit."""
from .common import *

def doc(name,text):
    p=ROOT/'docs'/name
    if p.exists():raise FileExistsError(name+' already written')
    p.write_text(text.strip()+'\n',encoding='utf-8')

def pct(x):return '不可用（分母为0）' if x is None else f'{x*100:.2f}%'

def main():
    c=read(OUT/'comparison.json');a=read(OUT/'audit.json');s=read(OUT/'structure_audit.json');p=read(OUT/'complexity.json')
    scaling=read(OUT/'scaling_calendar_optimized.json')['rows'];timing=read(OUT/'timing_calendar_optimized.json')['results'];h=read(OUT/'hybrid_audit.json');mi=read(OUT/'model_integrity.json')
    tab='\n'.join(f"|{r['flows']}|{r['depth']}|{r['reference_ns']['median']/1e6:.3f}|{r['optimized_ns']['median']/1e6:.3f}|{r['speedup']:.2f}×|{r['branches']}|" for r in scaling if r['attempts']==2)
    cats='\n'.join(f"|{k}|{v*100:.2f}%|" for k,v in p['category_fraction'].items())
    time_table='\n'.join(f"|{r['target']}|{r['reference_ns']['mean']/1e6:.4f}|{r['optimized_ns']['mean']/1e6:.4f}|{r['hybrid_ns']['mean']/1e6:.4f}|{r['hybrid_saving_vs_optimized']*100:.2f}%|" for r in timing)
    doc('OPPORTUNITY_EXACT_COMPLEXITY_PROFILE.md',f'''
# 联合机会精确算法：Stage 8C-4G成本闭合

## 结论与计时口径

计算路径属于C-O2：存在无损精确算法加速，学习近似未通过。保持原四机会、
最多八候选、十六已知活跃packet范围；六机会仅为诊断扩展，不修改生产合同。
727个已有/合成状态及24个扩展配置，X/U/差值/H/mask均为Fraction完全一致。
新算法在research目录，未替换历史production、checkpoint或G4。

所有主计时同一CPU、Torch一线程、batch=1、预热一次；扩展五次、开发三次中位数。
内存独立测量。开发总平均为逐状态中位数的平均；没有将不同F/horizon口径混写。
旧第一版profile保留，当前使用带calendar_optimized后缀结果；第一版内部profile
曾在tracemalloc下采集，因此不用其内部比例解释正常运行时间。

## 原算法瓶颈（exclusive cProfile，不重复累加嵌套耗时）

8 flow、6机会、两尝试的分类如下。cProfile会放大时长，不能把其秒数直接解释
为原321ms的组成；比例说明相同工作负载的热点。完整函数/调用数在complexity.json。

|分类|独占时间比例|
|---|---|
{cats}

H的maximum扫描、重复CQF查询、重复Fraction创建与gcd是主要热点。
retry路径判断包含在H扫描；TB状态构造与后续策略迭代另计。
Python builtins/pdu/calendar生成等未强行归到子树，保留runtime_other。
不存在声称精确分离所有Python开销的完美成本模型。

## 无损改进

1. 公开UL日历从当前周期生成；ID、资源和时刻与从零生成后过滤完全相同。
   此问题在长绝对运行时间尤其明显。727状态因果输入也完全相同。
2. 每个日历机会的CQF交付、下一次retry ready及payload容量一次计算。
3. 缓存H(k,packet,attempt,ready,acked)，不再反复完整扫描相同HARQ条件。
4. 保留原follow/forced状态缓存，不宣称本来不存在的相同子树命中。
5. p=r/q时，每层用整数概率分子，idle乘q，终端统一除q^depth。
   这是精确有理数运算重排，没有Monte Carlo或float代替teacher。
6. 所有H_skip=0的终端边界可单独用两分支解析服务及时间积分。

没有实施经验branch剪枝、候选合并、修改续策略或忽略失败分支。
最重状态仍有1070 branches/1071 nodes；缓存和数值重排并没有消除指数扩展。

|F|机会深度|旧精确O ms|优化精确O ms|加速|branches|
|---|---|---|---|---|---|
{tab}

## 完整开发接口与优化exact强基线

包括H/features、解析边界、bounds、graph、模型、residual local推演及fallback。
不是单独forward与完整exact的错位比较。两模型各自配对重新计时。

|模型|旧exact均值ms|优化exact均值ms|完整hybrid均值ms|相对优化exact节省|
|---|---|---|---|---|
{time_table}

hybrid未达到原20%门槛。新精确算法在大状态上明显加速，但4机会8-flow仍毫秒级，
不能宣称真实RAN实时部署。C-O2是计算方法证据，不是policy训练许可。
''')
    doc('OPPORTUNITY_ANALYTIC_BOUNDARY_CATALOG.md','''
# 解析边界目录（Stage 8C-4G）

## 可一般化的边界

令H_now/H_skip在同一公开完整日历上计算，packet必须已生成、feedback已释放。
单包合法路径满足ready、UL容量、feedback+preparation、CQF严格下一gate及deadline。

|边界|严格条件|能够解析的内容|不能据此推断|
|---|---|---|---|
|最后成功机会|H_now>0且H_skip=0|H硬保护；若全部已知packet都如此或不可达，root之后无已知服务|只看root候选不能证明所有未来服务为0|
|最后保留重传余量|H_now=2且H_skip<2|原H tier保护|不能独立求每flow容量后拼接|
|共享最后UL|全部非pending radio packet的H_skip=0|X=初始ACK+(1-p)×被选flow；U用good/bad两branch真实时间积分|不代表所有竞争packet能同时交付|
|CQF截止切分|delivery=nextGate(end+decode+forward)+cycle|deadline<delivery则物理不合法；相等可达|不能把等号归为drop|
|deadline crossing|整数deadline比较、已知事件顺序|合法性与终端known miss时刻|不读取未来TB确定真实miss|
|单合法候选|physical/H mask仅一个true|无需O排序，直接保留H结果|未计算的O向量不能声称与teacher相等|
|严格等待价值|需证明idle优于所有服务动作|本样本域未找到严格idle优势；旧idle_wait是G零权重平局|不能因此普遍删除idle或宣称wait无价值|
|向量dominance|全部X_a>=X_b且全部有效U_a<=U_b|对非负Z/Y，G_a>=G_b|零权重时不是严格唯一赢家；不可比较向量不能按单坐标决定|

## 终端边界是完整向量计算

全部known H_skip=0时，每个root服务动作仅分成功/失败；后续不可能有已知合法
服务。将该分支状态的所有已知deadline、已知first_missed_deadline和及时delivery
按原次序积分到同一end，得到exact U；Class B/unsafe time仍mask。
这里没有把U误设为0，也没有裁掉超出四UL服务窗口但属于已知记账期的deadline。

覆盖：development132/180、teacher16/464、core5/9、supplement0/64。
原4个开发错误全部属于这一一般化边界，并被完全修复。此为解析计算结果，
不是训练改进证据。没有按四个packet ID做patch。

终端边界下send相对idle不降低其他flow的服务，且本flow及时恢复不增加U；
在适用域可建立weak dominance。当前H允许的packet-vs-packet通常不可比较，
因此不能把dominance包装成一种普遍高债务排序。

## 操作性分解与边界限制

local：隔离单flow、相同calendar/end/forced root和固定H-EDF续策略的向量。
boundary：满足上述终端条件时用完整解析向量减local，否则为0。
interaction：exact-local-boundary。每个状态重建恒等式成立，没有重复计数。
初始ACK和时间baseline已经包含在local，不再额外相加。

这是一种明确定义的、依赖续策略的分解，非唯一物理归因，也不是Shapley值。
local本身以小规模单流精确推演获得，并非所有状态都有无成本闭式表达；其成本
已进入residual的完整接口。identity成立不等于residual更容易学习。
''')
    modeltab='\n'.join(f"|{m['target']}|{pct(m['externality']['sign_accuracy'])}|{pct(m['externality']['detection_recall'])}|{m['externality']['magnitude_MAE']:.5f}|{pct(m['externality']['zero_change_false_response'])}|" for m in a['models'])
    doc('OPPORTUNITY_INTERACTION_GRAPH.md',f'''
# 因果跨流机会图与干预核查

## 图定义

节点是flow，包必须已生成、非pending、仍有尝试次数。每flow收集同一窗口内
满足ready、capacity、CQF/deadline的公开UL占用envelope。集合交集非空则建立
无向direct边；使用连通闭包保留通过第三flow传递的影响。
包括后续retry可能占用的公开机会；不使用未来失败、arrival、DP Q或true O建边。
本冻结域相邻无线产出已排除CQF并发，不能人为制造TSN拥塞边。

图是potential-interaction上界，不保证每一边在每一根动作上实际有影响。
727状态、4405个有向根动作/其他flow坐标比较：真外部性{s['graph_positive']}，
false negative={s['graph_false_negative']}，false positive={s['graph_false_positive']}。
recall=100%，precision={pct(a['graph_precision'])}。
大量保守连接不能称为准确影响图；也不能据此声称已证明任意域无漏边。
在本固定无exogenous CQF、逐flow终端会计及固定续策略下，互不连通的UL资源
集合支持无服务外部性的结构推理；扩展gate/background后必须重审。

## 预登记第三流干预

两组三流geometry，每组固定A/B packet、Z/Y与公共根动作，仅改变C的ready、
attempt或deadline机会关系。8个干预；先生成标签后单独评估，未纳入拟合。
不是从真O反推输入图。共10个非零服务变化坐标，time通道在这些Class B状态
不可用，不伪造availability准确率。

|模型|非零方向正确率|检测recall|变化幅度MAE packet|真零变化的错误响应率|
|---|---|---|---|---|
{modeltab}

没有模型达到90%方向门槛。数值响应不能替代正确外部性方向。
存在pooling响应≠精确因果解耦；pairwise消息也不自动保真。
优化exact在这些坐标保持Fraction真值，近似未认证。

模型保留共享flow encoder、图消息求和和公共EDF优先级，没有flow编号特征；
排列测试通过。编号变化若改变真实EDF tie priority就不是同一物理控制问题，
本测试仅置换flow数组，保留semantic packet priority。
''')
    rows=[]
    for rec in c['results']:
        for domain,v in rec['corpora'].items():
            rows.append(f"|{rec['target']}|{domain}|{pct(v['overall']['top1'])}|{pct(v['strata']['nontrivial']['top1'])}|{pct(v['strata']['opportunity_sensitive']['top1'])}|{pct(v['strata']['high_regret']['top1'])}|{pct(v['pairwise_accuracy'])}|{v['X_MAE']:.5f}|{str(v['U_T_MAE']) if v['U_T_MAE'] is None else format(v['U_T_MAE'],'.5f')}|")
    near='\n'.join(f"|{rec['target']}|{domain}|{v['strata']['near_tie']['n']}|{pct(v['strata']['near_tie']['top1'])}|{pct(v['strata']['near_tie']['top2'])}|{v['strata']['near_tie']['mean_regret']}|{v['strata']['near_tie']['gap_normalized_regret']}|" for rec in c['results'] for domain,v in rec['corpora'].items())
    doc('STRUCTURE_PRESERVING_O_APPROXIMATION.md',f'''
# 结构保真O近似：有界监督尝试与结论

## 固定比较

相同5970参数：shared per-flow encoder16、pairwise message16、求和、decoder32。
不使用Transformer，输入不含Z/Y/未来truth。输出X,U/T，再以真实当前VQ计算G。
Full与residual完全同预算：240次full-batch Adam .002、seed42、一CPU线程。
22次分组CV fit及2次final diagnostic fit；没有追加policy episode或模型搜索。
两任务都排除解析终端状态进行拟合，并用相同完整解析向量还原。
development留trace-family，teacher五geometry fold；重复物理状态换债务不拆分。
calibration来自training侧分组，不能被解释成正式held-out认证。

|target|domain|overall|nontrivial|O-sensitive|high-regret state top1|pairwise|X MAE|U/T MAE|
|---|---|---|---|---|---|---|---|---|
{chr(10).join(rows)}

Development的O-sensitive分母为0，不是100%通过；21个nontrivial不能代表所有
复杂联合竞争。Teacher有145个nontrivial和8个O-sensitive，严格门槛仍未达成。
high-regret state top1不同于“实际选错造成regret>.1比例”，后者另在JSON保存。

Residual坐标误差较小，但开发/teacher排序、外部性幅度并没有一致变好。
不能保留“解析+残差一定更容易学习”论断；只保留已证明的终端边界结构。
未因此再次调整网络或优化器。

## Near-tie：预登记gap<=.05，不在结果后调整

|target|domain|n|top1|top2|mean G regret|positive-gap normalized regret|
|---|---|---|---|---|---|---|
{near}

teacher近tie均值损失约.00603、最大.009 packet-equivalent G；这不是实际交付包数
或长期SLA性能的差值。低top1可伴随很小regret，但不能因此移除原预登记ranking门槛。

## 机制与fallback

原4个开发错误被解析域完全修复；近似本体core只有7/9，C1三包反例仍选错。
H最后retry保护由mask保留，不允许近似解除。
三级：H唯一动作/完整解析/合法interval证书 → 模型 → 优化exact。
trigger只用当前输入、预测gap、training calibration；不使用true error/gap。
开发exact fallback16/180=8.89%，teacher168/464=36.21%；剩余多动作由解析边界处理。
不存在学习层独立接受的hard状态，因此hybrid100%不能解释为近似成功。
开发residual一个>.1错误被fallback覆盖；core C1也被exact覆盖。

完整hybrid相对优化exact更慢：full增加31.39%，residual增加56.78%。
原初版计时及后续calendar改进分别保留，采用改进后的强基线，不挑有利口径。

## 最终定位

**C-O2：近似失败，但精确O有无损算法加速。** C-O1=No-Go。
不训练policy、不生成V2、不读取held-out。本轮只生成监督诊断权重，不是RL证据。
O仍具有方法/分析价值；近似失败不能推出VQ语义失败。
若后续决定采用优化exact，须先正式冻结exact接口与计算预算，再另行讨论训练；
不能用C-O2绕过当前C-O训练门槛。
''')
    doc('OPPORTUNITY_APPROXIMATION_SAFETY_BOUNDS.md','''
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
''')
    doc('STAGE8C4G_EXECUTION_INDEX.md','''
# Stage 8C-4G执行索引 / 历史Stage8C索引追加说明

历史STAGE8C_EXECUTION_INDEX.md属于保护集合，原文件保持原哈希。
本文件是用户所要求更新的显式后继补充，不回写历史验收依据。

1. STAGE8C4G_PROTOCOL.md：运行前预登记；entry.json绑定10032份历史文件。
2. OPPORTUNITY_EXACT_COMPLEXITY_PROFILE.md：热点、无损加速、完整效率。
3. OPPORTUNITY_ANALYTIC_BOUNDARY_CATALOG.md：解析域、操作性分解。
4. OPPORTUNITY_INTERACTION_GRAPH.md：保守图、干预、方向否证。
5. STRUCTURE_PRESERVING_O_APPROXIMATION.md：匹配full/residual分组监督。
6. OPPORTUNITY_APPROXIMATION_SAFETY_BOUNDS.md：数学/统计/经验强度。
7. artifacts/stage8c4g/review.json与evidence_manifest.json：正式本轮核查及绑定。

重放顺序：common → data → learning → profile → audit → complexity →
profile --calendar → hybrid_audit → test_run → report → review。
learning包含24次预登记监督fit；不要为重放报告重复执行learning。
所有数据都是原开发、原teacher或合成mechanism，非V2性能trace。
纯监督权重文件明确为diagnostic，不得进入G8或调度性能checkpoint。

工程修正记录：

- 初始isolated处理把local_queue_packets误读成列表，已修正为保留只读计数；无fit发生。
- 新八流单测缺少八个z fixture参数，修复fixture而非生产算法。
- profile发现从零重复生成calendar，加入无损current-cycle生成；没有重拟合。
- 第一版profile内部时钟处于tracemalloc测量，后继版移到memory probe之前；两版保留。

结论：C-O2；C-O1=No-Go；G1～G7持续，G8=false。
下一次policy训练/V2生成未授权，held-out未使用。题目保持不变。
第二创新点仍为“异构VQ+deadline可达性+联合服务机会结构化引导”的研究表述；
可以新增精确计算加速和近似失败边界，不能写轻量网络已通过或RL性能显著提升。
''')

if __name__=='__main__':main()
