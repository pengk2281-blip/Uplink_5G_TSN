from __future__ import annotations

import re
from pathlib import Path
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt

ROOT = Path(r'C:\Users\KPP\Desktop\复现\Uplink_5G_TSN')
WORK = ROOT / '开题汇报'
OUT = WORK / '学校模板定稿'
OUT.mkdir(parents=True, exist_ok=True)
PROPOSAL_TEMPLATE = Path(r'C:\Users\KPP\Desktop\1710105829_202642716378_研究生学位（毕业）论文开题报告2026.4.13.docx')
REVIEW_TEMPLATE = Path(r'C:\Users\KPP\Desktop\1710105829_2026427163724_研究生学位（毕业）论文文献综述2026.4.13.docx')

EXTRA_REFS = '''
[26] Zhao J, Wang T, Yang Z, et al. Deterministic Flow Scheduling in 5G-TSN for IIoT: A Learning-Based Adaptive MCG-GF-NOMA Approach[C]//IEEE/CIC International Conference on Communications in China. 2025: 1–6. DOI: 10.1109/ICCC65529.2025.11148637.
[27] Liu Y, Deng Y, Elkashlan M, et al. Optimization of Grant-Free NOMA With Multiple Configured-Grants for mURLLC[J]. IEEE Journal on Selected Areas in Communications, 2022, 40(4): 1222–1236. DOI: 10.1109/JSAC.2022.3143264.
[28] Liu Y, Deng Y, Elkashlan M, et al. Analyzing Grant-Free Access for URLLC Service[J]. IEEE Journal on Selected Areas in Communications, 2021, 39(3): 741–755. DOI: 10.1109/JSAC.2020.3018822.
[29] Huang Y, Wang S, Zhang X, et al. Flexible Cyclic Queuing and Forwarding for Time-Sensitive Software-Defined Networks[J]. IEEE Transactions on Network and Service Management, 2023, 20(1): 533–546. DOI: 10.1109/TNSM.2022.3198171.
[30] Zhang T, Wang J, Hu X S, et al. Real-Time Flow Scheduling in Industrial 5G New Radio[C]//IEEE Real-Time Systems Symposium. 2023: 371–384. DOI: 10.1109/RTSS59052.2023.00039.
[31] Zhang T, Hu X S, Han S. Contention-Free Configured Grant Scheduling for 5G URLLC Traffic[C]//ACM/IEEE Design Automation Conference. 2023: 1–6. DOI: 10.1109/DAC56929.2023.10247842.
[32] Lucas-Estañ M C, Larrañaga A, Gozalvez J, et al. Configured Grant Scheduling for the Support of TSN Traffic in 5G and Beyond Industrial Networks[C]//IEEE Vehicular Technology Conference Fall. 2023: 1–5. DOI: 10.1109/VTC2023-Fall60731.2023.10333523.
[33] Hu P, Chen Y, Pan L, et al. Multi-User Delay-Constrained Scheduling With Deep Recurrent Reinforcement Learning[J]. IEEE/ACM Transactions on Networking, 2024, 32(3): 2344–2359. DOI: 10.1109/TNET.2024.3359911.
[34] Ren J, Zhang W, Wang H, et al. Deterministic Cognition: Cross-Domain Flow Scheduling for Time-Sensitive Networks[J]. IEEE Transactions on Cognitive Communications and Networking, 2024, 10(4): 1481–1495. DOI: 10.1109/TCCN.2024.3362469.
[35] Ren J, Zhang W, Wang H, et al. Toward Deterministic Wide-Area Networks via Deadline-Aware Routing and Scheduling[J]. IEEE Transactions on Networking, 2025, 33(4): 1762–1778. DOI: 10.1109/TON.2025.3546678.
[36] Popovski P, Nielsen J J, Stefanovic C, et al. Wireless Access for Ultra-Reliable Low-Latency Communication: Principles and Building Blocks[J]. IEEE Network, 2018, 32(2): 16–23. DOI: 10.1109/MNET.2018.1700258.
[37] Nasrallah A, Thyagaturu A S, Alharbi Z, et al. Ultra-Low Latency (ULL) Networks: The IEEE TSN and IETF DetNet Standards and Related 5G ULL Research[J]. IEEE Communications Surveys & Tutorials, 2019, 21(1): 88–145. DOI: 10.1109/COMST.2018.2869350.
[38] Zhao L, Pop P, Steinhorst S. Quantitative Performance Comparison of Various Traffic Shapers in Time-Sensitive Networking[J]. IEEE Transactions on Network and Service Management, 2022, 19(3): 2899–2928. DOI: 10.1109/TNSM.2022.3180160.
[39] Schulman J, Wolski F, Dhariwal P, et al. Proximal Policy Optimization Algorithms[EB/OL]. arXiv:1707.06347, 2017.
[40] Neely M J. Stochastic Network Optimization with Application to Communication and Queueing Systems[M]. San Rafael: Morgan & Claypool, 2010. DOI: 10.2200/S00271ED1V01Y201006CNT007.
'''.strip()

PROP_AUGMENT = {
    '### 2.1 融合架构及无线侧接入': '''
配置授权和免授权不应被概括为相互替代的单一技术。Popovski 等从 URLLC 接入机制出发讨论了传输及时性与可靠性的基本约束[36]；Liu 等分别分析免授权 HARQ 的潜在接入失败和多配置授权免授权 NOMA 的资源配置[27,28]。Zhang 等在工业 5G NR 中构建具有实时可调度性要求的排程模型[30]，又用 SMT 与图方法处理周期 URLLC 的无冲突配置授权[31]；Lucas-Estañ 等依据周期、大小和到达时间协调 TSN 流的配置授权[32]。这些方法说明，在充分获知周期与相位时，应优先以规划方案作为参照。本文讨论共享免授权资源的合理性，须由事件到达不确定、逐次配置受限等明确条件支持，而不能把免授权本身写成更优协议。
''',
    '### 2.2 跨域调度与学习型方法': '''
FDRS 的队列矩阵按链路与未来服务槽表达 CQF 占用，基站局部智能体使用该矩阵及待注入流特征选择注入时移；其 DRQN/QMIX 决策和越界惩罚已经把下游队列推演纳入学习过程[10]。Zhao 等的联合方法以多配置授权资源配置为主要无线动作，结合 AoS、PSFP 和 CMA-PPO 处理端到端时效[11]。DecAge 还通过虚拟 CQF 推演与对偶惩罚处理下游约束[8]。三者的信息集、动作和反馈并不相同；仅用本课题的标量积压与其性能数值对比，不能证明新建模有效。只有在相同可见信息下发现报文释放槽、最后可服务槽与业务期限提供了既有矩阵或 AoS 未能区分的失期信息，建模增量才有根据。

学习方法的比较也需要控制反馈结构。Hu 等针对部分可观测的多用户时延约束调度，已把迟延敏感队列、拉格朗日对偶与递归强化学习结合[33]；Schulman 等的 PPO 为策略更新提供通用求解框架[39]。因此，本课题不能以“RL 结合队列”作为方法创新。拟考察的差异在于：局部预测误差随负载或未知入队变化时，如何先校准可靠性，再只用决策时可获得的特征调整解码确认后结算的辅助反馈，并检验它是否改变 MCG 决策及按期交付。固定权重惩罚和可适配的对偶反馈必须充分调优后进入比较。
''',
    '### 2.3 网关转发与混合流服务': '''
CQF 的柔性周期设计[29]和各类 TSN 整形器的定量比较[38]提示，队列容量、周期长度、门控与释放相位可能对期限可行性产生不同影响。跨域确定性调度研究通过周期映射、队列衔接和微突发控制分析了相邻域间的服务关系[34]，广域网截止期感知调度则进一步表明，非周期流的及时交付依赖明确的截止期与容量条件[35]。上述结论不直接给出本文单网关模型的保证；它们为选择最小反例、容量敏感性和离线上界提供分析方法。
'''
}

REVIEW_AUGMENT = {
    '## 二、融合架构与端到端时效度量': '''
从标准机制到端到端评价，文献中常见三种不同的“确定性”含义：在已知业务集合上求得无冲突配置、对随机业务给出概率性违反界，以及在给定到达样本上最大化按期完成数。Nasrallah 等对 TSN、DetNet 与 5G 低时延研究的梳理表明，协议层级与保证形式需要分别说明[37]。Ren 等面向跨域微突发建立周期映射和队列衔接模型[34]，又在广域非周期业务中依据 deadline curve 研究可满足性[35]。两类研究所需的网络可观测性和控制权不同，不能把一类场景中的界值直接用于本文基站只掌握本地解码历史的设置。

在同一报文时间线上，设生成时刻、无线确认时刻、网关释放槽、最终转发时刻分别为独立记录项。无线成功率反映第一阶段，网关按期率还受批次容量与释放相位影响。若只对已成功交付报文计算尾时延，过期丢弃的报文会从样本中消失；因此总体按期交付率应以生成报文数为分母，另报告无线失包与网关失期分解。这一评价选择也决定研究问题的边界：本文关心“局部决策是否有助于最终按期到达”，并不声称能够在所有未知流量下提供严格确定性保证。
''',
    '## 三、无线接入：配置授权、免授权与混合业务': '''
Popovski 等较早指出，URLLC 的可靠性与低时延需要同时考虑接入方式、重复和资源预留[36]。Liu 等对免授权 HARQ 建立时空分析框架，表明不同重复方式的适用性随时限变化[28]；其后对多配置授权免授权 NOMA 的研究把授权起始槽、重复次数和竞争资源放入同一配置问题，并以学习算法求解[27]。这说明“免授权资源可学习配置”已有充分先例。本文若沿用多配置授权作为动作，其增量只能来自局部下游风险信息和反馈结构，而非 MCG-GF-NOMA 本身。

工业 5G 的已知周期调度则形成另一组强参照。Zhang 等用时频空资源的两阶段排程处理实时流可调度性，并允许受信道变化影响的流在线调整[30]；他们在配置授权研究中以 SMT 求精确解、以图着色加速无冲突分配[31]。Lucas-Estañ 等将 TSN 流的报文大小、周期和到达信息用于 5G 授权位置规划[32]。这些工作在周期性和先验信息充分时具有明确优势。若周期流与事件流共享免授权接入，须区分“确实缺少到达先验”和“仅为仿真方便而不使用先验”。研究中应设置周期流单独运行和混合运行两类情形，避免把已知可规划的部分人为变成未知。

无线可靠性与下游排队还存在方向不一致的可能：更多报文成功解码会增加网关同槽入队量，当容量不足时可能提高网关失期数。此现象不等于无线改进没有价值，而是说明评价必须记录两段损失及总到达预算。对周期相位集中、事件突发和空口资源竞争分别控制，才能判断损失是由接入失败还是注入形态引起。
''',
    '## 四、跨域联合调度与强化学习': '''
与本文最接近的 FDRS 不只是“以队列矩阵描述状态”的启发式。其每个基站维护链路×未来时隙的 CQF 资源占用矩阵，局部 DRQN 根据待注入流特征及本地矩阵选择逐流注入时移，集中训练时由 QMIX 组合局部价值，奖励同时考虑按期流数与队列越界[10]。该矩阵已有前瞻占用含义，且进入长期折扣回报学习。本文拟定的报文级局部状态若只增加几个队列计数，不能构成实质增量；必须检验在相同信息集下，释放槽、最后可服务槽与业务期限是否提供额外的失期判别能力，并说明这种能力在未知入队时如何退化。

Zhao 等对上行 5G-TSN 的研究同样已包含强化学习，而非待由本文替换的确定性规则。该工作用 MCG 子帧结构分配空口资源，以 AoS 描述到达透明桥的流鲜度，并通过 CMA-PPO 处理非凸且非平稳的配置问题[11]。其后续 MCG-GF-NOMA 工作继续讨论学习型配置与截止期内完成数[26]。因此，“把联合优化交给 PPO”与“加入鲜度变量”都不足以与其区分。本课题的候选差异在于报文级下游服务风险是否能在基站本地确认历史中被有效估计，以及误差感知反馈能否在同一 MCG 动作与相同策略结构下带来独立收益。

DecAge 的虚拟 CQF 推演和对偶约束反馈[8]进一步收紧了方法边界。Hu 等对部分可观测、动态约束环境采用递归 RL，并结合迟延敏感队列与拉格朗日对偶[33]；PPO 的裁剪目标本身是通用优化工具[39]，队列稳定与长期约束之间的关系也有成熟理论框架[40]。故“虚拟队列引导 RL”需先澄清队列的数学语义：本文当前设想是由已确认报文驱动的网关影子重放，而非对长期约束违反量累积的 Lyapunov 虚拟队列。若不提供约束债务更新和稳定性论证，就不应声称长期约束保证。可以研究的是预测误差如何影响辅助信号可靠性，以及反馈权重如何在可见信息下改变决策。

对上述三项近邻研究，完整算法的外部性能比较与同族机制比较应分开。FDRS 控制注入时移，Zhao 等与本文候选方法控制 MCG 资源，DecAge还涉及采样或配置偏移；动作不同导致数值排名难以归因。机制比较宜固定本文仿真中的业务到达、信道轨迹、MCG 动作、策略网络和训练预算，只替换可适配的 FDRS 式时空占用特征、AoS/期限特征、报文级影子状态以及辅助反馈形式。若某一近邻无法忠实移植，应注明“机制级适配基线”，不称作原文复现。
''',
    '## 五、TSN 网关批服务与混合流排序': '''
Huang 等提出的柔性 CQF 通过可变时隙与增量排程适应动态流[29]；Zhao 等定量比较 TAS、ATS、CBS 等整形器及组合形式的延迟、积压和抖动界[38]。这两类工作说明，服务规律的选择会改变可达区域，但并不能单独证明某一种网关排序对本文混合流最优。应先固定采用何种 CQF/PSFP 服务规则，再把服务时隙容量、释放槽和最终应用截止期对应起来；不同协议机制的评价若混入同一实验，难以解释影子预测误差来自何处。

批服务中的最小反例比单纯增加负载曲线更能说明机制。两组报文可具有相同总积压，却因释放槽与截止期分布不同而有不同的可按期服务数；同一基站历史在有、无其他入口背景流时也可对应不同的网关占用。这些反例限定了局部状态的可辨识性。若未知背景流无可信上界，确定性的逐包风险上界可能退化为平凡界；此时应报告校准与区分能力，而非推导无条件保证。
''',
    '## 六、综合评述与拟研究方向': '''
根据上述比较，两个候选贡献存在先后依赖。第一项是状态问题：局部历史和已知服务规则能否生成相对 FDRS 时空矩阵、AoS/期限状态及 DecAge 虚拟 CQF 推演更有判别力的报文级风险表示。检验顺序应从无背景流和准确服务模型开始，建立对齐正确性；再加入未知入队、容量波动及转送时延偏差，报告错误校准、排序退化和最小反例。若既有状态在同信息条件下已经充分表达失期信息，模型创新必须降级为任务适配。

第二项是反馈问题：只有在第一项出现可信的信息增量后，才讨论预测可靠性对辅助学习信号的作用。具体可在训练轨迹估计不同负载或可见状态下的预测误差，用独立验证集确定可靠性到反馈权重的映射，并在每次解码确认后结算；本批次未来网关结果不能提前进入动作或权重。与固定权重惩罚、队列越界惩罚、无辅助反馈及可适配约束反馈相比，需观察策略动作是否改变、端到端按期交付是否可重复改善。若权重随工况变化却只增加调参自由度，或在预留轨迹上没有独立收益，则不宜作为方法创新。

网关最大匹配上界、失期原因分解和参数敏感性属于研究验证与机制解释。只有在形成可证明的新界、阈值或一般化规律时，分析才可能成为第三项独立贡献；开题阶段将其列作支撑两项候选创新的分析任务更为审慎。研究应允许负结果：预测准确未改变行动、更多无线成功造成更高网关拥塞，以及未知入队使局部估计不可辨识，均是界定方法适用范围所必需的证据。
'''
}

def insert_after_heading(md: str, mapping: dict[str, str]) -> str:
    for heading, extra in mapping.items():
        pos = md.find(heading)
        if pos < 0:
            raise ValueError(f'missing heading: {heading}')
        line_end = md.find('\n', pos)
        md = md[:line_end + 1] + '\n' + extra.strip() + '\n' + md[line_end + 1:]
    return md

def add_references(md: str) -> str:
    assert md.count('## 参考文献') == 1
    return md.rstrip() + '\n\n' + EXTRA_REFS + '\n'

proposal = (WORK / '研究生开题报告_双创新版_20260928.md').read_text(encoding='utf-8')
review = (WORK / '5G-TSN混合流调度文献综述_双创新版_20260928.md').read_text(encoding='utf-8')
proposal = insert_after_heading(proposal, PROP_AUGMENT)
review = insert_after_heading(review, REVIEW_AUGMENT)
proposal = proposal.replace(
    '以端到端按期交付率为主要终点，通过预测校准、同族消融和网关离线可达值分析检验两项设想。',
    '以端到端按期交付率为主要终点，先与 FDRS 的队列矩阵、DecAge 的虚拟 CQF 推演及联合流调度中的 AoS 状态作信息对照，检验报文级表示是否具有增量；再固定观测、动作与训练预算，比较无辅助反馈、固定惩罚和可靠性调节反馈。研究将考察未知入队、服务容量变化和转送时延失配对两项设想的影响，并以网关离线可达值解释不可挽回的容量损失。若状态没有额外判别信息或反馈未产生独立收益，则据此界定方法的适用范围。'
)
proposal = proposal.replace(
    '该时间戳队列的误差不能直接沿用上述简单不等式，而应通过预测校准实验衡量。',
    '该时间戳队列的误差不能直接沿用上述简单不等式，而应通过预测校准实验衡量。本文所称虚拟队列是已确认报文驱动的网关影子重演，并非对约束违反量累积更新的 Lyapunov 虚拟队列，因此不据此声称长期约束保证。'
)
review = review.replace('2023 年末至 2026 年已正式发表的相关期刊与会议论文 25 篇', '近五年正式发表的相关论文为主体，并辅以少量奠基文献，共 40 项')
review = review.replace('正式发表稿核对题录', '正式发表稿核对题录；文献既包括 5G-TSN 直接相关研究，也包括必要的无线接入、队列分析和 TSN 整形研究')
proposal = add_references(proposal)
review = add_references(review)

(OUT / '开题报告_学校模板版_双创新_内容.md').write_text(proposal, encoding='utf-8')
(OUT / '文献综述_学校模板版_双创新_内容.md').write_text(review, encoding='utf-8')

def set_font(run, size=12, bold=False, name='宋体'):
    run.font.name = name
    run.font.size = Pt(size)
    run.bold = bold
    rp = run._element.get_or_add_rPr()
    rf = rp.rFonts
    if rf is None:
        rf = OxmlElement('w:rFonts')
        rp.insert(0, rf)
    rf.set(qn('w:eastAsia'), name)

def put_inline(p, text, size=12, bold=False):
    for i, chunk in enumerate(re.split(r'(\*\*.*?\*\*)', text)):
        if not chunk:
            continue
        emph = chunk.startswith('**') and chunk.endswith('**')
        chunk = chunk[2:-2] if emph else chunk
        set_font(p.add_run(chunk), size=size, bold=bold or emph)

EQ = {
    r'$$P_s=\frac{1}{|F|}\sum_{f\in F}\mathbf{1}\{c_f\le d_f\}.$$': 'Pₛ = (1/|F|) Σ(f∈F) 1{c_f ≤ d_f}',
    r'$$B_{t+1}=[B_t+a_t+x_t-C]_+.$$': 'Bₜ₊₁ = [Bₜ + aₜ + xₜ − C]₊',
    r'$$R_{t+1}=[R_t+a_t-C]_+.$$': 'Rₜ₊₁ = [Rₜ + aₜ − C]₊',
    r'$$I=P_{11}-P_{10}-P_{01}+P_{00}.$$': 'I = P₁₁ − P₁₀ − P₀₁ + P₀₀',
}

def add_md_line(parent, line, first=False, review_mode=False):
    if first and hasattr(parent, 'paragraphs') and parent.paragraphs:
        p = parent.paragraphs[0]
    else:
        p = parent.add_paragraph()
    if line.startswith('### '):
        p.paragraph_format.space_before = Pt(7)
        p.paragraph_format.space_after = Pt(3)
        p.paragraph_format.keep_with_next = True
        put_inline(p, line[4:], bold=True)
    elif line.startswith('## '):
        p.paragraph_format.space_before = Pt(9)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        put_inline(p, line[3:], bold=True)
    elif line.startswith('[') and re.match(r'^\[\d+\]', line):
        p.paragraph_format.left_indent = Pt(18)
        p.paragraph_format.first_line_indent = Pt(-18)
        p.paragraph_format.space_after = Pt(0)
        put_inline(p, line, size=9 if review_mode else 9.5)
        p.paragraph_format.line_spacing = 1.0
        return p
    elif line in EQ:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(4)
        put_inline(p, EQ[line], size=11)
    else:
        p.paragraph_format.first_line_indent = Pt(24)
        p.paragraph_format.space_after = Pt(4)
        put_inline(p, line)
    p.paragraph_format.line_spacing = 1.3 if review_mode else 1.4
    return p

def md_lines(md):
    return [line.strip() for line in md.splitlines() if line.strip()]

def section(md, begin, end):
    a = md.index(begin)
    b = md.index(end, a) if end else len(md)
    return md[a:b].strip()

def append_markdown(parent, md, first=False, review_mode=False):
    lines = md_lines(md)
    in_table = False
    table_lines = []
    used_first = False
    for line in lines:
        if line.startswith('|'):
            in_table = True
            table_lines.append(line)
            continue
        if in_table:
            write_table(parent, table_lines)
            table_lines = []
            in_table = False
        add_md_line(parent, line, first=first and not used_first, review_mode=review_mode)
        used_first = True
    if table_lines:
        write_table(parent, table_lines)

def write_table(parent, lines):
    rows = [re.split(r'\s*\|\s*', s.strip('| ')) for s in lines]
    rows = [r for r in rows if not all(re.fullmatch(r'[-: ]+', c or '') for c in r)]
    if not rows:
        return
    table = parent.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = 'Table Grid'
    for i, vals in enumerate(rows):
        for j, val in enumerate(vals):
            p = table.cell(i, j).paragraphs[0]
            p.paragraph_format.space_after = Pt(1)
            p.paragraph_format.line_spacing = 1.15
            put_inline(p, val, size=9, bold=i == 0)

prop_doc = Document(PROPOSAL_TEMPLATE)
for paragraph in prop_doc.paragraphs:
    if '二〇二六年四月' in paragraph.text:
        for run in paragraph.runs:
            run.text = run.text.replace('四', '九')
prop_doc.tables[0].rows[1].cells[-1].paragraphs[0].add_run('Virtual-Queue-Guided Reinforcement Learning Scheduling for Mixed Flows in 5G-TSN Networks')
abstract = section(proposal, '## 摘要', '**关键词：**').split('\n', 1)[1].strip()
assert len(abstract) < 800, len(abstract)
p = prop_doc.tables[0].rows[3].cells[-1].paragraphs[0]
put_inline(p, abstract, size=12)
put_inline(prop_doc.tables[0].rows[4].cells[-1].paragraphs[0], '5G-TSN/混合时效流/免授权上行/虚拟队列/强化学习')
put_inline(prop_doc.tables[0].rows[5].cells[-1].paragraphs[0], '5G-TSN/Mixed time-critical traffic/Grant-free uplink/Virtual queue/Reinforcement learning')

prop_sections = [
    section(proposal, '## 一、选题依据与研究意义', '## 三、研究目标与关键问题'),
    section(proposal, '## 三、研究目标与关键问题', '## 六、前期研究基础与可行性') + '\n\n' + section(proposal, '## 八、研究风险与边界', '## 参考文献'),
    section(proposal, '## 六、前期研究基础与可行性', '## 八、研究风险与边界'),
]
refs = section(proposal, '## 参考文献', None)
prop_sections[0] += '\n\n' + refs
for ti, content in zip((1,2,3), prop_sections):
    cell = prop_doc.tables[ti].rows[1].cells[0]
    # The blank school form reserves a full writing page in each cell. Once
    # filled, let the content determine row height so continuation pages do
    # not acquire an empty reserved page after the final paragraph.
    prop_doc.tables[ti].rows[1].height = None
    append_markdown(cell, content, first=True, review_mode=False)

schedule = [
    ('2026.10—2026.11', '核对 FDRS、Joint Flow Scheduling 和 DecAge 的模型；明确统一时间线及信息集', '完成模型与基线规格'),
    ('2026.12—2027.01', '构建报文级局部虚拟状态，完成时间对齐和最小反例检验', '形成状态定义与核验记录'),
    ('2027.02—2027.03', '分析未知入队、容量和转送时延失配下的预测校准与适用边界', '完成第一项候选贡献验证'),
    ('2027.04—2027.05', '设计可靠性估计与解码确认后结算的辅助反馈，完成同族消融', '形成方法及多种子结果'),
    ('2027.06—2027.07', '开展混合负载、相位和突发度实验；比较外部与机制级基线', '完成端到端性能评价'),
    ('2027.08', '计算网关离线可达值并分解失期来源，整理失败工况', '明确方法适用范围'),
    ('2027.09—2027.10', '撰写学位论文并依据导师意见修改', '形成论文初稿'),
    ('2027.11—2027.12', '完成论文定稿、预答辩与答辩准备', '提交学位论文'),
]
for ri, vals in enumerate(schedule, start=2):
    row = prop_doc.tables[4].rows[ri]
    for j, value in enumerate(vals):
        p = row.cells[j].paragraphs[0]
        p.clear()
        put_inline(p, value, size=10.5)
        p.paragraph_format.line_spacing = 1.25
expected = prop_doc.tables[4].rows[11].cells[0].paragraphs[0]
expected.clear()
put_inline(expected, '形成可复核的混合流系统模型与局部报文状态；完成预测校准、反馈消融及端到端按期交付评价；形成硕士学位论文，并视研究结果整理学术论文。上述结果均以实际验证为准。', size=11)
prop_doc.save(OUT / '研究生开题报告_学校模板_双创新定稿.docx')

rev_doc = Document(REVIEW_TEMPLATE)
for paragraph in rev_doc.paragraphs:
    if '二〇二六年四月' in paragraph.text:
        for run in paragraph.runs:
            run.text = run.text.replace('四', '九')
for i, value in {8:'彭坤鹏',9:'陆以勤',10:'202521012763',11:'电子与信息学院',12:'电子与信息'}.items():
    rev_doc.paragraphs[i].runs[-1].text = '    ' + value
degree_symbols = rev_doc.paragraphs[13]._p.xpath('.//w:sym')
assert len(degree_symbols) == 2
degree_symbols[1].set(qn('w:char'), 'F052')
for p in list(rev_doc.paragraphs[36:]):
    p._element.getparent().remove(p._element)

title = '5G-TSN 混合时效流上行调度中的局部风险建模与学习反馈研究综述'
p = rev_doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(7)
put_inline(p, title, size=18, bold=True)
p = rev_doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_after = Pt(11)
put_inline(p, '彭坤鹏', size=14, bold=True)
rev_abstract = section(review, '## 摘要', '**关键词：**').split('\n',1)[1].strip()
assert len(rev_abstract) < 500, len(rev_abstract)
p = rev_doc.add_paragraph()
p.paragraph_format.line_spacing = 1.5
put_inline(p, '摘要：', bold=True)
put_inline(p, rev_abstract)
p = rev_doc.add_paragraph()
p.paragraph_format.space_after = Pt(8)
put_inline(p, '关键词：', bold=True)
put_inline(p, '5G-TSN；混合流；免授权接入；虚拟队列；强化学习')
review_body = section(review, '## 一、引言与文献范围', None)
append_markdown(rev_doc, review_body, review_mode=True)
rev_doc.save(OUT / '文献综述_学校模板_双创新定稿.docx')

print('proposal_chars', len(proposal), 'review_chars', len(review), 'references', len(re.findall(r'^\[\d+\]', review, flags=re.M)))
print('proposal_out', OUT / '研究生开题报告_学校模板_双创新定稿.docx')
print('review_out', OUT / '文献综述_学校模板_双创新定稿.docx')
