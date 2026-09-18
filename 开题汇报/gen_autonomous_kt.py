# -*- coding: utf-8 -*-
"""自主设计版开题 PPT（28 页）：背景 → 问题与目标（前置）→ 现状 → 方案（重点）→ 可行性 → 基础 → 成果与进度 → 文献。

设计纪律（沿用本项目已验证的经验）：
  · 配色统一（深蓝主色/浅底卡片/灰蓝描边/浅黄强调）；字体思源黑体；
  · 每页一个职责；卡片一行不超过 4 张；正文 20–22px 且单行 ≤ 44 字，避免换行溢出；
  · 颜色值一律加引号（DSL 解析器要求）。
"""
import io, os

OUT = r'C:\Users\KPP\Desktop\复现\Uplink_5G_TSN\开题汇报\kt_v2'
TITLE = '面向 5G-TSN 混合流的虚拟队列引导强化学习调度研究'
TOTAL = 28
BLUE, DARK, TXT, SUB = '#1E4FA8', '#0E3F8C', '#1A2230', '#5A6473'
BOX, BD, GREEN, YELLOW, RED = '#F2F6FC', '#CBD6E4', '#EAF3DE', '#FDF6E3', '#FDECEA'


def esc(s):
    return s.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def head(title, sub):
    return ("<Box style={{ height: 88, display: 'flex', flexDirection: 'row', alignItems: 'center', "
            "justifyContent: 'space-between', borderBottom: '4px solid %s', marginBottom: 24 }}>"
            "<Text style={{ fontSize: 36, fontWeight: 'bold', color: '%s' }}>%s</Text>"
            "<Text style={{ fontSize: 20, color: '%s' }}>%s</Text></Box>"
            % (BLUE, DARK, esc(title), SUB, esc(sub)))


def foot(n):
    return ("<Box style={{ height: 34, display: 'flex', flexDirection: 'row', alignItems: 'center', "
            "justifyContent: 'space-between' }}><Text style={{ fontSize: 20, color: '%s' }}>%s</Text>"
            "<Text style={{ fontSize: 22, fontWeight: 'bold', color: '%s' }}>%d / %d</Text></Box>"
            % (SUB, esc(TITLE), BLUE, n, TOTAL))


def page(n, title, sub, body):
    return ("<Slide style={{ width: 1280, height: 720, backgroundColor: '#FFFFFF', padding: '40px 52px', "
            "display: 'flex', flexDirection: 'column', fontFamily: '思源黑体' }}>"
            + head(title, sub) + body + foot(n) + "</Slide>\n")


def box(inner, h=None, bg=BOX, flex=1):
    hh = ("height: %d, " % h) if h else ""
    return ("<Box style={{ %sbackgroundColor: '%s', border: '1px solid %s', borderRadius: 14, "
            "padding: '18px 24px', flex: %s, display: 'flex', flexDirection: 'column', gap: 8 }}>%s</Box>"
            % (hh, bg, BD, flex, inner))


def bullets(lines, size=21, bg=BOX):
    inner = ''.join("<Text style={{ fontSize: %d, color: '%s' }}>%s</Text>" % (size, TXT, esc(l))
                    for l in lines)
    return box(inner, bg=bg)


def section(no, title, sub):
    inner = ("<Text style={{ fontSize: 30, fontWeight: 'bold', color: '%s' }}>%s</Text>"
             "<Text style={{ fontSize: 22, color: '%s', marginTop: 10 }}>%s</Text>"
             % (DARK, esc(title), TXT, esc(sub)))
    return ("<Box style={{ flex: 1, display: 'flex', flexDirection: 'column', justifyContent: 'center', "
            "backgroundColor: '%s', border: '1px solid %s', borderRadius: 16, padding: '0 48px' }}>%s</Box>"
            % (GREEN, BD, inner))


def cards(pairs, h=170):
    return ("<Box style={{ display: 'flex', flexDirection: 'row', gap: 16, height: %d }}>%s</Box>"
            % (h, ''.join(box("<Text style={{ fontSize: 23, fontWeight: 'bold', color: '%s' }}>%s</Text>"
                              "<Text style={{ fontSize: 20, color: '%s' }}>%s</Text>"
                              % (DARK, esc(t), TXT, esc(b))) for t, b in pairs)))


def rows(header, data, widths, h=None, fsz=20):
    out = []
    if header:
        cells = ''.join("<Text style={{ fontSize: %d, fontWeight: 'bold', color: '%s', flex: %d }}>%s</Text>"
                        % (fsz, DARK, w, esc(c)) for c, w in zip(header, widths))
        out.append("<Box style={{ display: 'flex', flexDirection: 'row', gap: 12, padding: '6px 24px' }}>%s</Box>" % cells)
    for r in data:
        cells = ''.join("<Text style={{ fontSize: %d, color: '%s', flex: %d }}>%s</Text>"
                        % (fsz, TXT, w, esc(c)) for c, w in zip(r, widths))
        out.append(box("<Box style={{ display: 'flex', flexDirection: 'row', gap: 12 }}>%s</Box>" % cells,
                       h=h, bg='#FFFFFF'))
    return "<Box style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>%s</Box>" % ''.join(out)


P = []
# ── 1 封面 ──
P.append("<Slide style={{ width: 1280, height: 720, backgroundColor: '#FFFFFF', padding: '40px 52px', display: 'flex', "
         "flexDirection: 'column', alignItems: 'center', justifyContent: 'center', fontFamily: '思源黑体' }}>"
         "<Text style={{ fontSize: 20, color: '%s' }}>硕士学位论文开题报告</Text>" % SUB
         + "<Text style={{ fontSize: 40, fontWeight: 'bold', color: '%s', marginTop: 18 }}>%s</Text>" % (DARK, TITLE)
         + "<Box style={{ height: 4, width: 420, backgroundColor: '%s', marginTop: 22, marginBottom: 30 }}></Box>" % BLUE
         + "<Text style={{ fontSize: 22, color: '%s' }}>汇报人：（请填写姓名）　指导老师：潘伟锵</Text>" % TXT
         + "<Text style={{ fontSize: 22, color: '%s', marginTop: 10 }}>学院：电子与信息学院　专业：电子信息</Text>" % TXT
         + "<Text style={{ fontSize: 20, color: '%s', marginTop: 24 }}>2026 年 9 月</Text>" % SUB
         + "</Slide>\n")

# ── 2 目录 ──
P.append(page(2, '目录', 'CONTENTS', cards([
    ('一 · 研究背景与意义', '工业混合流的确定性要求；为什么现在做'),
    ('二 · 研究问题与目标', '两前提 → 决策视野失配 → 三问；目标与主线'),
    ('三 · 国内外研究现状', '四条路线 → 三个缺口 → 热点与聚焦'),
    ('四 · 研究方法与技术路线', '总目标与骨架；三项内容；为何能解决问题'),
], h=170) + '<Box style={{ height: 16 }}></Box>' + cards([
    ('五 · 可行性分析', '理论可行性（依据与先例）；技术可行性'),
    ('六 · 研究基础', '部分复现与前期推导：能力证明'),
    ('七 · 预期成果与进度', '交付形态；阶段、里程碑与裁剪规则'),
    ('八 · 参考文献', '标准、靶标、最近邻与理论依据'),
], h=170)))

# ── 3-5 背景 ──
P.append(page(3, '一、研究背景与意义', '为什么这件事值得做', section(
    '一', '研究背景与意义',
    '工业上行的业务构成正在变化，而确定性要求是端到端的；这一节说明这两点为什么把问题推到了台前。')))
P.append(page(4, '工业混合流的端到端确定性', '背景之一：业务与要求',
    cards([
        ('周期与事件并发', '控制心跳、周期采样是严格周期的；告警、闭环指令是事件触发的。两类业务在同一上行并发，截止期都在毫秒级。'),
        ('确定性是端到端的', '截止期由无线段与网关段共同消耗：空口按子帧决策，网关按循环排队的批次转发。只优化一段给不出端到端结论。'),
        ('集成方式已定型', '3GPP 自 R16 起把 5G 系统集成为 TSN 的逻辑网桥，免授权接入已规模部署——问题不在架构，而在方法。'),
    ], h=250) + '<Box style={{ height: 14 }}></Box>' + bullets([
        '意义：混合流让"按周期规划、按事件兜底"的传统分工失效，而端到端确定性又要求两段一起看。',
    ], size=21, bg=YELLOW)))
P.append(page(5, '为什么现在做', '背景之二：两段时间尺度',
    bullets([
        '免授权接入本意是省掉逐流配置，代价是网络侧不再掌握每条流的资源与相位参数；',
        '空口以子帧为步长做决定，而它引发的网关排队后果要数毫秒后才显现；',
        '于是出现一处结构性的错配：做决策时能看见的时间窗口，比后果显现的尺度更短。',
        '混合流的并发让这处错配从"可以近似忽略"变成"必须正面回答"——这就是本课题的出发点。',
    ], size=21) + '<Box style={{ height: 12 }}></Box>' + bullets([
        '一句话：既是工程上已经发生的变化（免授权＋混合流），也是方法上尚未被回答的问题。',
    ], size=21, bg=YELLOW)))

# ── 6-8 问题与目标（前置） ──
P.append(page(6, '二、研究问题与目标', '先立靶子，再讲做法', section(
    '二', '研究问题与目标',
    '先把要解决的问题、做到什么程度、以及主线讲清楚，后面的内容都围绕它展开。')))
P.append(page(7, '要解决的问题', '一个前提，一处错配，三个问题',
    bullets([
        '前提一：免授权接入避免逐流配置资源，代价是网络侧不掌握每条流的资源与相位参数；',
        '前提二：端到端确定性由两段共同消耗；一处错配：一次空口决策引发的排队后果，数毫秒后才显现。',
        '记为「决策视野失配」：决策的观测窗口短于后果的时间尺度。',
    ], size=21) + '<Box style={{ height: 12 }}></Box>' + cards([
        ('Q1 空口侧', '如何把尚未发生的下游排队后果以确定性推演纳入决策？成立与失效条件是什么？'),
        ('Q2 网关侧', '批次服务下以何顺序服务损失最小？最优性与不可恢复残余如何刻画？'),
        ('Q3 收口', '两项机制如何衔接？信息代价逐级多少？边界能否代入自测？'),
    ], h=160)))
P.append(page(8, '研究目标与主线', '提出问题 → 创新点 → 解决',
    bullets([
        '研究目标：在「决策点只能观测或推演本地量」的形态下，刻画端到端确定性的可达水平与失效边界。',
        '成功判据（可核验）：保证可陈述；边界可代入自测；信息代价逐级对照；残余给上界；范围自限。',
    ], size=21, bg=YELLOW) + '<Box style={{ height: 14 }}></Box>' + cards([
        ('提出问题', '网络侧不掌握周期与相位，而混合流让空口决策看不见数毫秒后的排队后果。'),
        ('提出创新点', '空口侧以影子队列推演后果；网关侧以时效感知批排序保底；分层协同与适用边界。'),
        ('如何解决', '推演让决策看见后果；批排序在后果发生后止损；边界刻画说明可信范围。'),
    ], h=210)))

# ── 9-12 现状 ──
P.append(page(9, '三、国内外研究现状', '按技术路线分类梳理', section(
    '三', '国内外研究现状',
    '四条路线各归一句结论：已解决什么、遗留什么；三个缺口直接指向第二章提出的问题。')))
P.append(page(10, '四条技术路线', '内核、已解决、遗留',
    rows(['路线', '方法内核', '已解决', '遗留'],
         [['一 配置授权与相位配置', '半静态周期调度保留资源', '资源保留与确定性基线', '需逐流资源与相位参数；对事件流不适用'],
          ['二 TSN 门控与注入规划', '全局门控＋注入时刻规划', '避免循环排队队列溢出', '需全网流知识'],
          ['三 跨域联合规划', '无线与门控联合优化／概率容忍', '指出跨域接口失配是关键位置', '需跨域全局视图与协调接口'],
          ['四 学习型联合调度', '以强化学习求解联合调度', '在非凸问题上给出可行解', '训练用全局、执行用局部；下游状态靠自身注入量推演，条件未刻画']],
         [2, 3, 3, 5], h=78)))
P.append(page(11, '现状评述：三个缺口', '缺口指向第二章的三问',
    rows(['缺口', '内容', '指向'],
         [['缺口一 · 跨时间尺度', '推演由本决策点自身注入量出发，其成立与失效条件缺少刻画', 'Q1'],
          ['缺口二 · 网关侧', '批次服务下的排序最优性与策略无关的残余上界缺少刻画（既有以启发式基线对照）', 'Q2'],
          ['缺口三 · 分层与代价', '功能分层、信息代价逐级量化与可代入边界缺少刻画', 'Q3']],
         [2, 7, 1], h=112) + '<Box style={{ height: 12 }}></Box>' + bullets([
        '读法：路线四证明这条路可行；本课题回答它何时成立、何时失效。',
    ], size=20, bg=YELLOW)))
P.append(page(12, '热点定位与聚焦', '我在全局中的位置',
    cards([
        ('当前热点', '① 跨域确定性（近年持续活跃）② 免授权海量接入 ③ 学习型资源调度。本课题属于①，并与③直接相接。'),
        ('我的位置', '决策所需信息量最低、时间视野跨帧：不增加信息交换，而扩大决策的时间视野；既有路径多以增加信息换确定性。'),
        ('聚焦声明', '围绕一个主题展开三项内容；不做路由优化、不做真实试验床，相关工作作为支撑而非并列贡献。'),
    ], h=200) + '<Box style={{ height: 14 }}></Box>' + bullets([
        '与原文的关系：继承其架构与评测口径；扩展为混合流；改进为把后果以推演纳入决策；补充网关侧最优性与残余上界。',
    ], size=20, bg=GREEN)))

# ── 13-17 方案（重点） ──
P.append(page(13, '四、研究方法与技术路线', '本部分为汇报重点', section(
    '四', '研究方法与技术路线',
    '先给总目标与概括性路线，再逐项讲清：针对哪个问题、为什么用这个思路、依据是什么、怎么解决、预期结果。')))
P.append(page(14, '总目标与整体思路', '为何能解决问题（三条理论支点）',
    bullets([
        '总目标：把跨时间尺度时效后果引入空口决策，并给出端到端确定性的保底机制；交付形态是成对条件，不是增益数字。',
        '组织原则：分层就地修复——失效发生在哪一时间尺度，就在该尺度的决策点上用它自身可得的量去修。',
    ], size=21, bg=YELLOW) + '<Box style={{ height: 14 }}></Box>' + cards([
        ('排队演化是确定性递推', '入队量由本决策点的动作决定 ⇒ 下游后果可以被本地推演，不需要运行期信令。'),
        ('批内最优＝最大权匹配', '把每槽放行写成二分图，最优分配即最大权匹配 ⇒ 排序的最优可被证明。'),
        ('容量上界可对偶取得', '对匹配取对偶得到与策略无关的上界 ⇒ 不可恢复的残余可以被界定。'),
    ], h=210)))
P.append(page(15, '内容一：虚拟队列引导的学习型决策', '对应 Q1',
    rows(['', '内容'],
         [['针对', '决策以子帧为步长，后果数毫秒后才显现——观测窗口短于后果的时间尺度。'],
          ['思路', '不传输下游状态，而是在决策回路内把排队后果确定性地推演出来（虚拟网关影子队列）。'],
          ['依据', '真实入队可分解为「本决策点可重构的分量」与「不可核算的分量」；反射递推单调且一阶利普希茨，故推演不高估积压。'],
          ['怎么做', '形式化为部分可观测决策问题；定推演的输入、状态更新与一致性条件；折算为训练信号并改造训练回路。'],
          ['预期', '带成立与失效条件的机制：不可核算份额趋近于一时，优点归零。']],
         [1, 6], h=72)))
P.append(page(16, '内容二：网关侧时效感知批排序', '对应 Q2',
    rows(['', '内容'],
         [['针对', '批次服务下一批流同时到达会撑爆队列；以何顺序服务损失最小，缺少最优性刻画。'],
          ['思路与依据', '以「有效到期时刻」（鲜度窗口与截止期折算）作为批内排序键；按最早到期服务使总损失最小的经典结论支撑最优性。'],
          ['理论推导', '把「每槽放行哪些流」写成二分图（流 × 时隙，权为时效损失）⇒ 批内最优分配＝最大权匹配 ⇒ 排序逐格最优。'],
          ['上界与残余', '对匹配取对偶得与策略无关的容量上界；残余分解为容量割＋可改善部分。'],
          ['衔接', '该上界只在推演可用时可达 ⇒ 空口侧推演与网关侧最优性因果绑定。']],
         [1, 6], h=72)))
P.append(page(17, '内容三：分层协同、信息代价与适用边界', '对应 Q3',
    rows(['', '内容'],
         [['针对', '两项机制如何衔接、代价多少、边界在哪，三者都缺少刻画。'],
          ['衔接（可检验）', '因子化对照下交互项可推导为恒等式：等于空口侧重塑到达所引起的排序损失变化。'],
          ['可证伪的符号', '预期交互项非正；若实测为正，说明空口侧重塑加重了排序损失，机制前提被否证。'],
          ['代价与边界', '以信息量为轴做逐级对照；边界写成只含系统参数的判据，第三方代入即可自测。'],
          ['预期', '可代入边界＋信息代价阶梯；若被证伪，按预注册如实报告并降级为工况域内的适用声明。']],
         [1, 6], h=72)))

# ── 18-20 可行性 ──
P.append(page(18, '五、可行性分析', '理论和技术两块，都要有依据', section(
    '五', '可行性分析',
    '两块都要回答：是否已有研究可以支撑？为什么本方法有理由更好？')))
P.append(page(19, '理论可行性', '每一行都落到既有来源',
    rows(['拟论证的命题', '理论依据', '同类可解先例', '为何有理由更好'],
         [['推演可作为不增加信息交换的替代', '排队演化的确定性递推；入队量由本决策点动作决定', '以虚拟量处理长期约束的既有范式', '既有范式面向外生随机过程且不在本地完成；本方法给出条件'],
          ['网关侧排序可达离线最优', '最早到期服务使总损失最小；批服务最优分配即最大权匹配', '截止期调度与指派问题的经典结论', '既有结论面向单链路逐条服务；本课题补策略无关上界'],
          ['残余损失可定性为不可恢复', '容量上界的对偶论证（割与区间可行性条件）', '与策略无关的容量上界方法', '既有工作多把未修好的部分当实验观察；本课题使之可证明'],
          ['适用边界可代入自测', '判据只含对方系统也具备的量，因此可被证伪', '边界参数化的既有做法', '给参数化边界而非单点工况，第三方可自测']],
         [2, 3, 3, 4], h=92)))
P.append(page(20, '技术可行性', '条件、工程量与对照设计',
    rows(['项', '现状', '是否支撑'],
         [['仿真平台', '对靶标方案的部分复现：空口竞争段＋CQF 网关段，可配置相位与设备规模', '支撑'],
          ['参数集与负载模型', '靶标参数集落地；工业周期＋事件混合流分类有据（3GPP 业务类型）', '支撑'],
          ['训练框架', '原文的学习型配置框架可直接复用，只改其观测与训练信号', '支撑'],
          ['网关侧算法', 'O(n log n) 本地排序，不改变注入时刻与门控配置', '支撑'],
          ['规模与工期', '内容一约 120 次训练；内容二约 18 组对照；超支按预登记优先级裁剪', '设计定型时确认']],
         [2, 6, 2], h=76) + '<Box style={{ height: 12 }}></Box>' + bullets([
        '对照设计：与「使用更多信息」的路线在同一实验条件下配对对比；与同族学习方案的单变量对照是「是否引入跨时间尺度推演」。',
    ], size=20, bg=GREEN)))

# ── 21-24 基础与成果进度 ──
P.append(page(21, '六、研究基础', '能力证明，不是贡献', section(
    '六', '研究基础', '对靶标方案的部分复现与前期推导——它们证明我做得出来，但不充当创新点。')))
P.append(page(22, '已具备的条件与积累', '平台、判据与前期推导',
    cards([
        ('部分复现', '5G-TSN 上行仿真平台（空口竞争段＋CQF 网关段）与靶标参数集，可复算。'),
        ('可核验的判据体系', '五条成功判据与预注册登记，保证结论无论正负都按同一套标准报告。'),
    ], h=170) + '<Box style={{ height: 16 }}></Box>' + cards([
        ('协议与标准', '熟悉 3GPP TR 38.825 与 IEEE 802.1 系列。'),
        ('文献与最近邻', '完成四条路线调研与最近邻核验（DecAge、FDRS/GF-CQF 等）。'),
        ('前期推导（范围声明）', '影子队列条件与批排序最优性的前期推导，不承担结论。'),
    ], h=160)))
P.append(page(23, '七、预期成果与进度安排', '交付形态与阶段对应', section(
    '七', '预期成果与进度安排', '预期成果以"条件与界"的形式给出；进度按阶段展开，并与三项内容一一对应。')))
P.append(page(24, '预期成果与进度', '规模可判断，超支可裁剪',
    rows(['预期成果', '形态'],
         [['推演的成立与失效条件', '一致性条件、偏差界、失效份额（内容一）'],
          ['排序最优性与残余上界', '逐格最优证明＋与策略无关的容量上界（内容二）'],
          ['可代入边界与代价阶梯', '只含系统参数的判据＋信息代价逐级对照（内容三）']],
         [2, 6], h=64) + '<Box style={{ height: 12 }}></Box>' +
    rows(['阶段', '任务与可交付', '对应'],
         [['T+0 ~ T+3', '混合流负载模型；问题形式化；影子队列输入与更新规则', '内容一（前）'],
          ['T+3 ~ T+6', '训练回路改造；跨工况实验（工况点×种子）；刻画成立与失效条件', '内容一（后）'],
          ['T+6 ~ T+9', '有效到期时刻定义；匹配对偶最优性证明；残余上界', '内容二'],
          ['T+9 ~ T+12', '因子化对照与符号预测；代价对照；可代入边界判据', '内容三'],
          ['T+12 ~ T+15', '补齐实验与对比；撰写并投稿一篇相关论文', '全文'],
          ['T+15 ~ T+21', '学位论文撰写与答辩准备', '全文']],
         [2, 8, 2], h=52, fsz=19)))

# ── 25-27 文献 ──
P.append(page(25, '八、参考文献', '支撑现状与可行性中的每个论断', section(
    '八', '参考文献', '四组：规范与标准 ／ 靶标与最近邻 ／ 能力边界 ／ 调度理论依据。')))
P.append(page(26, '参考文献（一）', '标准、靶标与最近邻',
    bullets([
        '[1] 3GPP. TR 38.825: Study on NR to support non-public network and TSN. 2023.',
        '[2] IEEE Std 802.1Qbv-2015. Enhancements for Scheduled Traffic. IEEE, 2015.',
        '[3] IEEE Std 802.1Qcr-2020. Asynchronous Traffic Shaping. IEEE, 2020.',
        '[4] J. Zhao, et al. A Joint Flow Scheduling Scheme for the Uplink of 5G-TSN in IIoT Systems. IEEE TCCN, 12: 2339–2354, 2026.',
        '[5] J. Zhao, et al. Deterministic Flow Scheduling in 5G-TSN for IIoT: A Learning-Based Adaptive MCG-GF-NOMA Approach. IEEE ICCC 2025: 1–6.',
        '[6] H. Liu, et al. End-to-end Flow Scheduling Optimization for Industrial 5G and TSN Integrated Networks. IEEE GLOBECOM 2024: 1797–1802.',
        '[7] M. Li, et al. DecAge: Decentralized Flow Scheduling for Industrial 5G and TSN Integrated Networks. IEEE TNSE, 11(1): 543–555, 2024.',
    ], size=18)))
P.append(page(27, '参考文献（二）', '能力边界与理论依据',
    bullets([
        '[8] M. Larrañaga-Zumeta, et al. 5G configured grant scheduling for seamless integration with TSN. Computer Communications, 2024.',
        '[9] Y. Zhang, et al. Seamless Scheduling for NFV-Enabled 5G-TSN Network: A Full-Path AoI Based Method. IEEE TII, 2024.',
        '[10] Y. Peng, et al. A Cross-Domain Joint Scheduling Framework for 5G and TSN to Mitigate Latency Jitter. IEEE ICCT 2025.',
        '[11] X. Wang, et al. Joint Optimization of Routing and Scheduling in Cross-Domain Deterministic Networks. IEEE TNSM, 2026.',
        '[12] L. Liu, et al. Sparse Signal Processing for Grant-Free Massive Connectivity. IEEE SPM, 35(5): 88–99, 2018.',
        '[13] C. L. Liu, J. W. Layland. Scheduling Algorithms for Multiprogramming in a Hard-Real-Time Environment. JACM, 1973.',
        '[14] M. L. Dertouzos. Control Robotics: The Procedural Control of Physical Processes. IFIP Congress, 1974.',
    ], size=18)))

# ── 28 致谢 ──
P.append("<Slide style={{ width: 1280, height: 720, backgroundColor: '#FFFFFF', padding: '40px 52px', display: 'flex', "
         "flexDirection: 'column', alignItems: 'center', justifyContent: 'center', fontFamily: '思源黑体' }}>"
         "<Text style={{ fontSize: 46, fontWeight: 'bold', color: '%s' }}>谢谢！</Text>" % DARK
         + "<Text style={{ fontSize: 24, color: '%s', marginTop: 20 }}>恳请各位老师批评指正</Text>" % TXT
         + "<Text style={{ fontSize: 20, color: '%s', marginTop: 32 }}>汇报人：（请填写姓名）　指导老师：潘伟锵</Text>" % SUB
         + "</Slide>\n")

assert len(P) == TOTAL, '页数不符：%d' % len(P)
os.makedirs(OUT, exist_ok=True)
for i, s in enumerate(P, 1):
    io.open(os.path.join(OUT, '%02d.slide' % i), 'w', encoding='utf-8').write(s)
print('  ✓ 已生成 %d 页 DSL → %s' % (len(P), OUT))
