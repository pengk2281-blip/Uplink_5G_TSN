# -*- coding: utf-8 -*-
"""16 页开题答辩 PPT：大字、短句、无标号（数据驱动，避免括号嵌套）。"""
import io, os
OUT = "slides18"; os.makedirs(OUT, exist_ok=True)
TOTAL = 18
FOOT = "5G-TSN 上行相位对齐坍缩的机理与确定性修复机制研究"
BLUE, MID, GREY, DARK, RED = "#0E3F8C", "#1E4FA8", "#5A6473", "#1A2230", "#B3261E"

def T(s, size=22, bold=False, color=DARK):
    b = ", fontWeight: 'bold'" if bold else ""
    return "<Text style={{ fontSize: %d%s, color: '%s' }}>%s</Text>" % (size, b, color, s)

def CARD(topic, lines, flex=1, bg="#F2F6FC", size=22):
    inner = "".join(T(x, size) for x in lines)
    if topic:
        inner = T(topic, 26, True, BLUE) + inner
    return ("<Box style={{ display: 'flex', flexDirection: 'column', backgroundColor: '%s', "
            "border: '1px solid #CBD6E4', borderRadius: 14, padding: '18px 24px', flex: %s }}>%s</Box>"
            % (bg, flex, inner))

def ROW(cards, h=None):
    hh = (", height: %d" % h) if h else ""
    return ("<Box style={{ display: 'flex', flexDirection: 'row', gap: 16%s }}>%s</Box>"
            % (hh, "".join(cards)))

def slide(title, kicker, rows, h=520):
    head = ("<Box style={{ height: 88, display: 'flex', flexDirection: 'row', alignItems: 'center', "
            "justifyContent: 'space-between', borderBottom: '4px solid %s', marginBottom: 24 }}>%s%s</Box>"
            % (MID, T(title, 36, True, BLUE), T(kicker, 22, False, GREY) if kicker else ""))
    bod = ("<Box style={{ height: %d, display: 'flex', flexDirection: 'column', gap: 16 }}>%s</Box>"
           % (h, "".join(rows)))
    return ("<Slide style={{ width: 1280, height: 720, backgroundColor: '#FFFFFF', "
            "padding: '40px 52px', display: 'flex', flexDirection: 'column', fontFamily: '思源黑体' }}>\n"
            + head + bod + "\n</Slide>\n")

def foot(n):
    f = ("<Box style={{ height: 34, display: 'flex', flexDirection: 'row', alignItems: 'center', "
         "justifyContent: 'space-between' }}>%s%s</Box>"
         % (T(FOOT, 20, False, GREY), T("%d / %d" % (n, TOTAL), 22, True, MID)))
    return f

def PAGE(n, title, kicker, rows, h=520):
    return slide(title, kicker, rows, h) [:-len("\n</Slide>\n")] + f"\n{foot(n)}\n</Slide>\n"

P = []
A = P.append

# 01 封面
cov = ("<Box style={{ height: 10, backgroundColor: '%s', borderRadius: 5 }}></Box>" % BLUE
 + ROW([T("【学院】· 硕士学位论文开题报告", 28, True, MID), T("【开题日期】", 24, False, GREY)], 96)
 + "<Box style={{ height: 300, display: 'flex', flexDirection: 'column', justifyContent: 'center', gap: 20 }}>"
 + T("5G-TSN 上行相位对齐坍缩的", 58, True, BLUE) + T("机理与确定性修复机制研究", 58, True, BLUE) + "</Box>"
 + "<Box style={{ height: 2, backgroundColor: '#CBD6E4' }}></Box>"
 + "<Box style={{ height: 170, display: 'flex', flexDirection: 'column', justifyContent: 'center', gap: 14 }}>"
 + ROW([T("汇报人", 28, True, MID), T("【姓名】　　学号：【学号】", 28)])
 + ROW([T("指导教师", 28, True, MID), T("【导师】", 28)])
 + ROW([T("专业方向", 28, True, MID), T("信息与通信工程", 28)]) + "</Box>")
A(("01", slide("", "", [cov])))

# 02 目录
A(("02", PAGE(2, "汇报内容", "目录", [
 ROW([CARD("一、选题背景与意义", ["为什么这个问题值得研究"], size=26)], 132),
 ROW([CARD("二、国内外研究现状", ["前人做到哪一步、还缺什么"], size=26)], 132),
 ROW([CARD("三、研究目标与拟解决的问题", ["要解决什么"], size=26),
      CARD("四、研究内容与技术路线", ["怎么做"], size=26)], 132),
 ROW([CARD("五、四个创新点", ["本课题的贡献"], size=26),
      CARD("五、可行性、基础与进度", ["做得到吗、何时做完"], size=26)], 132),
])))

# 03 背景
A(("03", PAGE(3, "选题背景与意义", "为什么值得研究", [
 CARD("工业现场的业务是混合的", ["控制与采样是严格周期的，告警与指令是事件触发的", "两者都要求毫秒级有界时延"]),
 CARD("上行比下行更难", ["下行调度权在基站", "上行要面对大量设备同时争用有限的竞争资源"]),
 CARD("本课题关注一个被忽略的维度：相位", ["相位 = 设备落在子帧内的哪个时隙",
      "工业现场的周期业务由同一时钟对齐，于是相位被固定为全体对齐"], bg="#FDECEA"),
], h=520)))

# 04 现状（一）
A(("04", PAGE(4, "国内外研究现状（一）：周期传输与资源配置", "按技术路线分类", [
 ROW([CARD("一、周期传输去同步 / 错开",
      ["方法内核：用局部耦合让节点相位彼此分离（DESYNC 型），或对周期传输施加扰动错开（perMAC 型）",
       "已解决：证明了「把周期业务在时间上错开」这一直觉，并给出可分布式实现的规则",
       "遗留：默认相位可以自由调整；对相位被固定为全体对齐的情形没有回答",
       "代表：Degesys 等，IPSN 2007（DESYNC）"], size=22),
      CARD("二、周期业务的资源正交化",
      ["方法内核：把周期业务的偏移与资源分配形式化为求解问题，解出互不冲突的分配（SMT / 图多色）",
       "已解决：在模型内可以做到无碰撞，比「尽量错开」更强",
       "遗留：需要集中求解与配置开销；只解决无线侧冲突，不解决网关到达剖面失衡",
       "代表：Zhang 等，2023（无碰撞配置授权）"], size=22)], 470),
], h=470)))

# 05 现状（二）
A(("05", PAGE(5, "国内外研究现状（二）：接入方式与网关排序", "按技术路线分类", [
 ROW([CARD("三、免授权接入与学习型调度",
      ["方法内核：免授权竞争接入降低调度请求时延；混合流量下用在线学习（多臂老虎机、多智能体强化学习）自选资源",
       "已解决：证明免授权可扩展到密集设备，且混合场景下在线学习可行",
       "遗留：给出的是可达性而非上限，因此无法判断「确定性规则最多能做到多少」",
       "代表：Pase 等 2023（多臂老虎机）；所复现原方案（协同多智能体 PPO）"], size=22),
      CARD("四、TSN / CQF 侧的注入与排序",
      ["方法内核：规划流进入 CQF 的时刻，或调整队列顺序，以提升可调度数",
       "已解决：在给定模型下注入时刻与顺序都是可优化的",
       "遗留：需要改造发送端；对无线突发到达网关之后的在线排序没有覆盖",
       "代表：Lam 与 To（过载下的在线截止期调度）；Wang 与 Wang，IEEE TNSE 2025（注入时刻规划）"], size=22)], 470),
], h=470)))

# 06 现状评述
A(("06", PAGE(6, "研究现状评述：三个缺口", "缺口指向本研究的问题", [
 CARD("缺口一：前提缺口",
      ["四条路线的两条（去同步、正交化）都以「相位可以自由调整」为前提",
       "而工业现场的周期业务由同一时钟对齐，前提并不成立",
       "→ 无人回答：相位被固定为全体对齐时，会发生什么"], bg="#FDECEA", size=23),
 CARD("缺口二：上限缺口",
      ["学习型路线给出可达性，正交化路线给出无碰撞",
       "但都没有给出确定性方案的上限与偏差界",
       "→ 无人回答：确定性构造最好能做到多少"], bg="#FDECEA", size=23),
 CARD("缺口三：位置缺口",
      ["修复机制要么依赖集中式相位表与业务统计信息，要么依赖改造发送端的注入时刻",
       "「不需要集中控制、也不需要统计信息」这一位置无人占据",
       "→ 无人回答：能否让设备自组织达到同一水平"], bg="#FDECEA", size=23),
], h=470)))

# 07 目标与问题
A(("07", PAGE(7, "研究目标与拟解决的问题", "要解决什么", [
 CARD("一句话目标",
      ["说清 5G-TSN 上行「相位对齐坍缩」的机理与解析边界，",
       "并给出零信令、无需集中控制、且逼近物理下界的确定性修复机制"], bg="#EAF2FD", size=23),
 ROW([CARD("拟解决的四个问题",
      ["一、退化中有多少是负载统计误差造成的表观退化，多少是真实的相位坍缩？边界能否解析给出？",
       "二、修复的关键为何是「到达均衡」而非随机化或专用授权？确定性构造的上限在哪里？",
       "三、能否去掉集中式相位表，让设备依靠拥塞观测自组织？",
       "四、网关的服务顺序是否真实有效？残余损失是否不可恢复？"], flex=1.4, size=22),
      CARD("做到什么程度算成功",
      ["退化可以归因分解",
       "边界是闭式的，且在未参与推导的阈值上仍能预测",
       "机制可以证明逼近下界",
       "无集中控制时仍达到同一水平"], size=22)], 300),
], h=470)))

# 研究内容与技术路线
A(("XX", PAGE(0, "研究内容与技术路线", "怎么做", [
 CARD("", ["技术路线：先把现象界定在可复算的解析形式上，再让机制沿解析结论推导得出"],
      bg="#EAF2FD", size=23),
 ROW([CARD("第一步  归因分解",
      ["用负载守恒的业务生成器剔除负载漂移这一干扰因素",
       "把相位当作受控变量系统扫描", "产出：现象与适用域边界"], size=22),
      CARD("第二步  解析刻画",
      ["导出全结构恒等式与起始点闭式",
       "叠加网关可容许性闸门，得跨层双约束边界", "产出：修复的目标形态"], size=22)], 220),
 ROW([CARD("第三步  确定性修复",
      ["把负载均衡化识别为凸极小化的等号点",
       "用单步确定性规则实现，并证明接近下界", "产出：修复构造与最优性链"], size=22),
      CARD("第四步  去中心化",
      ["证明目标只依赖每槽总量，故无需业务统计信息",
       "建立拥塞博弈并证明精确势函数", "产出：无集中控制的均衡方案"], size=22)], 220),
], h=470)))

# 07-10 四个创新点
CARD2 = lambda t, l: CARD(t, l)
A(("09", PAGE(9, "创新点一：说清现象与解析边界", "对应第一个问题", [
 CARD("做法", ["用负载守恒的业务生成器剔除负载漂移这一干扰因素", "再把相位当作受控变量系统扫描"]),
 CARD("依据", ["若负载不守恒，观察到的退化里混着统计误差，任何解释都不可信"]),
 CARD("预期结果", ["给出适用域边界，边界是闭式的、不含拟合常数", "并在未参与推导的阈值上仍能预测"]),
], h=520)))

A(("10", PAGE(10, "创新点二：给出确定性修复机制", "对应第二个问题", [
 CARD("做法", ["把负载均衡化识别为一个凸极小化问题的等号点", "再用一个单步确定性规则把它实现出来"]),
 CARD("依据：为什么简单规则足够", ["凸性给出的是下界，而这个等号点可以被确定性构造精确取到",
      "规则之所以对，不是因为简单，而是因为它正好落在下界上"]),
 CARD("预期结果", ["机制 + 偏差界 + 完整的最优性证明链"]),
], h=520)))

A(("11", PAGE(11, "创新点三：去掉中心控制", "对应第三个问题", [
 CARD("关键观察", ["目标只取决于每个时隙的负载总量，与哪个业务类落在哪个时隙无关",
      "因此设备只需观测拥塞，就能优化真正的目标，不需要业务统计信息"], bg="#EAF2FD"),
 CARD("做法", ["把它写成一个拥塞博弈，证明存在精确势函数", "自私设备逐次改进即收敛到均衡"]),
 CARD("预期结果", ["无需中心控制、无需统计信息", "均衡处每槽负载相差不超过一台设备"]),
], h=520)))

A(("12", PAGE(12, "创新点四：接上网关排序", "对应第四个问题", [
 CARD("做法", ["在每个时隙，对已到达网关的流按有效截止期在线排序", "不去改造发送端的注入时刻"]),
 CARD("依据", ["不触碰发送端即可实现，代价最小", "在单位作业、同步批模型下可以做到离线最优"]),
 CARD("预期结果", ["排序规则 + 最优性证明 + 与策略无关的容量上界",
      "残余损失因此被证明为不可恢复，而非算法缺陷"]),
], h=520)))

# 11 可行性
A(("13", PAGE(13, "可行性分析", "原理上成立、实现上做得到", [
 ROW([CARD("理论可行性", ["凸性工具：琴生不等式（经典工具）", "最优性工具：交换论证、Hall 定理",
      "去中心化工具：Rosenthal 精确势", "均有已发表工作作为支撑"], size=25),
      CARD("技术可行性", ["已有离散事件仿真平台", "已有守恒业务生成器与相位受控变量",
      "全部为 CPU 级数值工作，无算力障碍", "受限于无实测数据，结论限定仿真域"], size=25)], 300),
 CARD("本课题相较前人方法的差别", ["前人给谁最优，本课题进一步给最优值是多少——即下界可达"], bg="#EAF2FD"),
], h=520)))

# 12 研究基础
A(("14", PAGE(14, "研究基础", "我做得出来", [
 ROW([CARD("已具备的条件", ["原方案的高保真复现（多场景、多种子）",
      "守恒混合业务生成器与相位受控变量", "离散事件仿真平台（含物理层与网关）"], size=25),
      CARD("已积累的能力", ["解析推导与数值核验流程已验证", "两类未能成立的修复方案已有记录",
      "学习层适用边界已探明"], size=25)], 290),
 CARD("说明", ["复现工作属于能力证明，不作为创新点"], bg="#EAF2FD"),
], h=520)))

# 13 进度
A(("15", PAGE(15, "进度安排", "开题后 18 个月", [
 ROW([CARD("2026.09 – 2026.12", ["现象与边界完善", "适用域系统化、边界检验"], size=25),
      CARD("2026.12 – 2027.04", ["修复机制完善", "加权情形、与正交化路线对比"], size=25)], 160),
 ROW([CARD("2027.04 – 2027.08", ["去中心化（关键路径）", "收敛速率、成员变更"], size=25, bg="#DCE9F8"),
      CARD("2027.08 – 2027.11", ["网关排序完善", "与注入时刻规划路线对比"], size=25)], 160),
 ROW([CARD("2027.11 – 2028.03", ["汇总成文与答辩准备", "交叉验证、图表定稿、学位论文"], size=25)], 140),
])))

# 14 预期成果
A(("16", PAGE(16, "预期成果", "交付什么", [
 CARD("论文成果", ["拟发表会议论文 1 篇", "主题：去中心化的自选择均衡机制"]),
 CARD("方法成果", ["相位对齐坍缩的解析边界与适用域", "零信令的确定性到达均衡机制族",
      "网关时效感知批排序与容量上界"]),
 CARD("可复现成果", ["仿真平台与守恒业务生成器（代码）", "一套自洽性检查与多种子验证流程"]),
], h=520)))

# 15 总结
A(("17", PAGE(17, "总结", "一条主线", [
 CARD("提出问题", ["相位被协议固定为全体对齐时，它是否决定端到端成败？边界能否解析给出？"]),
 CARD("提出创新点", ["说清现象与边界 → 给出确定性修复 → 去掉中心控制 → 接上网关排序"]),
 CARD("如何解决问题", ["解析结论决定修复目标；凸等号点使简单规则可证接近下界",
      "目标只依赖每槽总量，故去中心化可行；网关侧给出容量上界"]),
 CARD("", ["四个创新点逐一对应四个问题：无游离创新点，也无无主问题"], bg="#FDECEA"),
], h=520)))

# 16 致谢
thx = ("<Box style={{ height: 10, backgroundColor: '%s', borderRadius: 5 }}></Box>" % BLUE
 + "<Box style={{ height: 420, display: 'flex', flexDirection: 'column', justifyContent: 'center', alignItems: 'center', gap: 28 }}>"
 + T("恳请各位老师批评指正", 54, True, BLUE) + T("感谢指导教师与各位评审老师的指导", 30, False, GREY) + "</Box>"
 + "<Box style={{ height: 2, backgroundColor: '#CBD6E4' }}></Box>"
 + "<Box style={{ height: 120, display: 'flex', flexDirection: 'column', justifyContent: 'center', alignItems: 'center', gap: 10 }}>"
 + T("【姓名】　　【专业】", 26) + T("【开题日期】", 24, False, GREY) + "</Box>")
A(("18", slide("", "", [thx])))

import shutil
shutil.rmtree(OUT, ignore_errors=True); os.makedirs(OUT, exist_ok=True)
for i, (n, c) in enumerate(P, 1):
    io.open(os.path.join(OUT, "%02d.slide" % i), "w", encoding="utf-8").write(c)
print("wrote %d slides, numbered 01..%02d by list order" % (len(P), len(P)))
