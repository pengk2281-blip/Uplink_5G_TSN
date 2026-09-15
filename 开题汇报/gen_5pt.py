# -*- coding: utf-8 -*-
"""开题答辩 PPT（五点式）：需求 → 约束 → 缺口 → 拟提出的方法 → 拟验证方式。
文献只作支撑，不出现在思路里。全部按"拟开展/待刻画/待确定"陈述。"""
import io, os
OUT = "slides5pt"
os.makedirs(OUT, exist_ok=True)
TOTAL = 16
FOOT = "面向局部信息约束的 5G-TSN 上行两层确定性调度"
BLUE, MID, GREY, DARK = "#0E3F8C", "#1E4FA8", "#5A6473", "#1A2230"
GREEN, AMBER, REDBG = "#1F6B43", "#8A5D2E", "#FDECEA"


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
            % (MID, T(title, 36, True, BLUE), T(kicker, 20, False, GREY) if kicker else ""))
    bod = ("<Box style={{ height: %d, display: 'flex', flexDirection: 'column', gap: 16 }}>%s</Box>"
           % (h, "".join(rows)))
    return ("<Slide style={{ width: 1280, height: 720, backgroundColor: '#FFFFFF', "
            "padding: '40px 52px', display: 'flex', flexDirection: 'column', fontFamily: '思源黑体' }}>\n"
            + head + bod + "\n</Slide>\n")


def foot(n):
    return ("<Box style={{ height: 34, display: 'flex', flexDirection: 'row', alignItems: 'center', "
            "justifyContent: 'space-between' }}>%s%s</Box>"
            % (T(FOOT, 20, False, GREY), T("%d / %d" % (n, TOTAL), 22, True, MID)))


def PAGE(n, title, kicker, rows, h=520):
    return slide(title, kicker, rows, h)[:-len("\n</Slide>\n")] + "\n" + foot(n) + "\n</Slide>\n"


P = []
A = P.append

# 01 封面
cov = ("<Box style={{ height: 10, backgroundColor: '%s', borderRadius: 5 }}></Box>" % BLUE
 + ROW([T("【学院】· 硕士学位论文开题报告", 28, True, MID), T("【开题日期】", 24, False, GREY)], 96)
 + "<Box style={{ height: 300, display: 'flex', flexDirection: 'column', justifyContent: 'center', gap: 20 }}>"
 + T("面向局部信息约束的", 56, True, BLUE) + T("5G-TSN 上行两层确定性调度", 56, True, BLUE) + "</Box>"
 + "<Box style={{ height: 2, backgroundColor: '#CBD6E4' }}></Box>"
 + "<Box style={{ height: 170, display: 'flex', flexDirection: 'column', justifyContent: 'center', gap: 14 }}>"
 + ROW([T("汇报人", 28, True, MID), T("【姓名】　　学号：【学号】", 28)])
 + ROW([T("指导教师", 28, True, MID), T("【导师】", 28)])
 + ROW([T("专业方向", 28, True, MID), T("信息与通信工程", 28)]) + "</Box>")
A(("01", slide("", "", [cov])))

# 02 目录（五点式）
A(("02", PAGE(2, "汇报内容", "五点式：问题 → 约束 → 缺口 → 方法 → 验证", [
    ROW([CARD("一、需求", ["工业周期与事件混合业务", "要求端到端毫秒级确定性"], 1, "#F2F6FC"),
         CARD("二、约束", ["各决策点只有本地信息", "来源一：架构给定", "来源二：部署选择"], 1, "#F2F6FC")]),
    ROW([CARD("三、缺口", ["现有四条路线", "都以获取全局信息为前提"], 1, "#F2F6FC"),
         CARD("四、拟提出的方法", ["两层确定性调度", "空口相位均衡", "网关截止期/鲜度排序"], 1, "#F2F6FC")]),
    ROW([CARD("五、拟验证方式", ["理论性能界 + 多工况仿真", "按信息量逐级对比基线"], 1, "#F2F6FC"),
         CARD("", ["文献在每一环节作支撑，不充当思路骨架"], 1, "#FDF6E3")]),
], h=480)))

# 03 第一点：需求
A(("03", PAGE(3, "一、需求", "工业周期与事件混合业务的端到端确定性", [
    ROW([CARD("两类业务同时存在", ["周期业务：控制心跳、周期采样", "→ 严格周期到达，截止期毫秒级"], 1),
         CARD("", ["事件业务：告警、闭环指令", "→ 事件触发，同样毫秒级"], 1)]),
    ROW([CARD("为什么必须端到端", ["截止期由无线段传输与网关段转发共同消耗",
                                   "→ 只看空口或只看网关都不够"], 2)]),
    ROW([CARD("为什么是上行", ["下行调度权集中在基站；上行要面对大量设备同时争用有限资源"], 1, "#FDECEA")]),
], h=470)))

# 04 第二点：约束（两个来源）
A(("04", PAGE(4, "二、约束：为什么各决策点只有本地信息", "两个来源，性质不同，论证方式必须分开", [
    ROW([CARD("来源一 · 跨域局部性", ["性质：架构给定", "R16 把 5G 系统抽象为透明逻辑网桥，",
                                      "TSN 侧只能看到网桥两个端口的聚合信息",
                                      "空口内部竞争状态不对外暴露"], 1, "#EAF3DE")]),
    ROW([CARD("来源二 · 空口局部性", ["性质：部署选择（须论证）",
                                      "只要不做逐流配置，它自然成立",
                                      "为什么可以这么选？→ 下一张"], 1, "#FDF6E3")]),
    ROW([CARD("约束的准确表述",
              ["在该部署形态下，各决策点只有本地信息：设备侧＝自身身份＋自身周期；网关侧＝到达时刻＋剩余截止期",
               "不使用：全局相位表、网络侧统计、运行期信令",
               "注意：不做全称断言"], 1, "#F2F6FC")]),
], h=470)))

# 05 第二点依据：不可扩展性四条
A(("05", PAGE(5, "二、约束：为什么「不做逐流配置」是正当选择", "四条依据，全部来自标准与产业一手来源", [
    ROW([CARD("① 标准有硬上限", ["TS 38.331：BWP 内 CG 列表尺寸上限 = 12",
                                 "RAN1 会议文件与专利两处独立佐证"], 1),
         CARD("② 周期是固定的", ["TS 38.331：periodicity 为配置期从闭集选定",
                                 "Ericsson 综述：半确定性到达时不足以模拟业务"], 1)]),
    ROW([CARD("③ 配置导入是工程瓶颈", ["产业白皮书：客户侧业务配置导入困难，难以齐套规模部署"], 1),
         CARD("④ 集中式规划负担重", ["TAS/GCL 类方法计算复杂度高、可扩展性受限；",
                                     "大规模调度下 GCL 计算负担日益加重"], 1)]),
    ROW([CARD("", ["结论：逐流配置不是「不划算」，而是在标准层面装不下、在业务层面跟不上"], 1, "#FDECEA")]),
], h=470)))

# 06 第三点：四条主流路线
A(("06", PAGE(6, "三、缺口：现有四条主流路线", "逐条看它需要什么信息", [
    ROW([CARD("配置授权逐流配置", ["需要：每条流的资源与相位参数"], 1),
         CARD("TSN 全局门控 / 注入规划", ["需要：全网流知识"], 1)]),
    ROW([CARD("跨域联合规划", ["需要：跨域全局视图 + 额外协调接口"], 1),
         CARD("深度强化学习方案", ["需要：实时全局观测 + 训练"], 1)]),
    ROW([CARD("共同点", ["四条路线都建立在「能获取超出本决策点的信息」之上"], 1, "#FDECEA")]),
], h=470)))

# 07 第三点：缺位
A(("07", PAGE(7, "三、缺口：局部信息约束下的方法缺位", "另一侧：随机免授权的退化规律尚不清楚", [
    ROW([CARD("只有本地信息时会发生什么", ["周期业务的到达相位不受控；",
                                            "相位相互对齐时在时隙上叠加堆积，加剧竞争与失败"], 1)]),
    ROW([CARD("但这件事的定量规律尚不清楚", ["退化和相位对齐程度之间的定量关系，待刻画",
                                              "如何把「负载统计波动」与「相位对齐」分离，待解决"], 1, "#FDF6E3")]),
    ROW([CARD("于是形成一个明确的缺位",
              ["在不具备任何一类全局信息时，能否给出可证明的性能保证？边界在哪里？需要付出多少额外信息？"],
              1, "#FDECEA")]),
], h=470)))

# 08 第四点：两层
A(("08", PAGE(8, "四、拟提出的方法：两层确定性调度", "仅依赖本地信息，利用业务周期结构", [
    ROW([CARD("空口层 · 相位均衡", ["把周期业务的到达在时隙上摊平",
                                    "只依赖：设备自身身份 + 自身周期",
                                    "对应失效：相位对齐导致的同槽堆积"], 1, "#EAF3DE")]),
    ROW([CARD("网关层 · 截止期 / 鲜度排序", ["对已到达流按有效到期顺序服务",
                                              "只依赖：到达时刻、剩余截止期、本地时钟",
                                              "对应失效：过载下「到站即失效」的流挤占资源"], 1, "#EAF3DE")]),
    ROW([CARD("两层的协同关系", ["是独立可加还是需联合设计？顺序如何？→ 列为研究内容之一，开题不预设"],
              1, "#FDF6E3")]),
], h=470)))

# 09 第四点：四个研究内容
A(("09", PAGE(9, "四、拟开展的研究内容", "R1–R4", [
    ROW([CARD("R1 退化机理的定量刻画", ["相位对齐程度与退化之间的定量关系；",
                                        "分离「负载波动」与「相位对齐」两种成因"], 1),
         CARD("R2 空口层机制与性能界", ["仅用设备自身信息的确定性规则；",
                                       "能否给出可证明的保证？复杂度如何？"], 1)]),
    ROW([CARD("R3 网关层机制与最优性", ["仅用网关本地状态的排序规则；",
                                        "能否达到或逼近离线最优？残余有无上界？"], 1),
         CARD("R4 两层协同与可分性", ["独立可加还是联合设计？顺序如何？",
                                     "部分部署时收益如何变化？"], 1)]),
], h=470)))

# 10 第四点：技术路线
A(("10", PAGE(10, "四、技术路线", "先把机理界定在可复算的形式上，再让机制沿结论推导出来", [
    ROW([CARD("", ["① 退化机理定量化：守恒负载生成 + 相位作为受控因子，分离表观退化与真实相位效应"], 2)]),
    ROW([CARD("", ["② 空口层：构造仅用设备自身信息的确定性均衡规则，并给出可证明的性能保证"], 2)]),
    ROW([CARD("", ["③ 网关层：构造仅用网关本地状态的排序规则，并给出最优性 / 上界性质"], 2)]),
    ROW([CARD("", ["④ 两层协同关系与部分部署收益曲线"], 2)]),
    ROW([CARD("", ["⑤ 边界与代价：给出适用边界；量化「多付信息」能多买多少；指出买不到的部分"], 2, "#FDF6E3")]),
], h=470)))

# 11 第五点：验证两条线 + 指标
A(("11", PAGE(11, "五、拟验证方式", "理论性能界 + 多工况仿真", [
    ROW([CARD("理论性能界分析", ["对两层机制分别给出性能保证（闭式或定理）",
                                 "并显式声明适用边界"], 1),
         CARD("多工况仿真", ["覆盖不同负载、不同相位对齐程度、",
                             "不同周期组合、不同设备规模与成员变动"], 1)]),
    ROW([CARD("拟使用的指标",
              ["端到端成功交付流数（主指标）｜时延｜可靠性（截止期满足率）",
               "信息新鲜度：工业控制中「准时但过时」与「迟到」同样有害",
               "开销：信令 / 计算 / 配置"], 1)]),
], h=470)))

# 12 第五点：基线阶梯
A(("12", PAGE(12, "五、拟对比的基线", "按「需要多少信息」排列", [
    ROW([CARD("零信息", ["不做任何调度"], 1, "#F2F6FC"),
         CARD("仅本地信息", ["本课题拟提出的两层机制"], 1, "#EAF3DE")]),
    ROW([CARD("少量至中等配置", ["单一配置授权 / 多套配置授权"], 1),
         CARD("逐流参数", ["逐流配置（含相位）"], 1)]),
    ROW([CARD("全网流知识 / 跨域全局视图", ["TSN 全局门控与注入规划 / 跨域联合优化"], 1),
         CARD("实时全局观测 + 训练", ["学习型调度"], 1)]),
    ROW([CARD("", ["只有把「需要更多信息」的方法摆在旁边，才能回答「用更少的信息能到什么程度」"], 1, "#FDF6E3")]),
], h=470)))

# 13 第五点：成功判据
A(("13", PAGE(13, "五、成功判据", "S1–S5", [
    ROW([CARD("S1 可证明", ["性能保证为闭式或定理，而非拟合；在留出条件下仍能预测"], 1, "#EAF3DE"),
         CARD("S2 可迁移", ["判据只含四个量：每槽到达 / 竞争单元 / 重传上限 / 阈值",
                                   "他人在自己系统数三个量即可代入自测"], 1, "#EAF3DE")]),
    ROW([CARD("S3 代价阶梯", ["逐流配置 / 全局规划 / 跨域联合 / 学习各能多买多少"], 1),
         CARD("S4 不可买的部分", ["若有，给出与策略无关的上界"], 1)]),
    ROW([CARD("S5 范围自限", ["结论限定在声明的范围内，不主张外部效度"], 1),
         CARD("", ["判据形式：mu = 每帧到达 / (相位桶数 x 竞争单元数)，超过阈值即落入塌陷域",
                "S1 与 S2 是骨干：只有 S1 能把课题抬到研究问题；只有 S2 能把验证环境窄与适用性窄解耦"],
              1, "#FDECEA")]),
], h=470)))

# 14 研究边界
A(("14", PAGE(14, "研究边界", "三层陈述，性质不同", [
    ROW([CARD("A 架构给定（不可改）", ["跨域可见性止于网桥端口（R16 透明网桥）"], 1, "#EAF3DE")]),
    ROW([CARD("B 本文的部署选择（须论证）",
              ["共享竞争式免授权接入；不做逐流资源与相位配置（部署覆盖率 c = 0）；两域不做联合规划"],
              1, "#FDF6E3")]),
    ROW([CARD("C 排除项（作为对照基线）",
              ["逐流配置 / 专用授权 / 全局门控与注入规划 / 跨域联合优化 / 学习型调度",
               "不进入本文主张，但逐级量化其收益"], 1)]),
    ROW([CARD("另明确不做",
              ["真实试验床与第三方实测；多小区与移动性；协议条文撰写。全部结论限定仿真域"], 1, "#FDECEA")]),
], h=470)))

# 15 进度
A(("15", PAGE(15, "进度安排", "相对开题时点", [
    ROW([CARD("T+0 ~ T+2", ["退化机理定量刻画；实验设计"], 1),
         CARD("T+2 ~ T+5", ["空口层机制与性能界推导"], 1)]),
    ROW([CARD("T+5 ~ T+8", ["网关层机制与最优性论证"], 1),
         CARD("T+8 ~ T+10", ["两层协同与部分部署收益曲线"], 1)]),
    ROW([CARD("T+10 ~ T+12", ["边界与代价的完整量化；论文撰写"], 1),
         CARD("", ["每个阶段都有可核验的交付物"], 1, "#FDF6E3")]),
], h=470)))

# 16 致谢
thx = ("<Box style={{ height: 10, backgroundColor: '%s', borderRadius: 5 }}></Box>" % BLUE
 + "<Box style={{ height: 420, display: 'flex', flexDirection: 'column', justifyContent: 'center', "
   "alignItems: 'center', gap: 28 }}>"
 + T("恳请各位老师批评指正", 54, True, BLUE) + T("感谢指导教师与各位评审老师的指导", 30, False, GREY) + "</Box>"
 + "<Box style={{ height: 2, backgroundColor: '#CBD6E4' }}></Box>"
 + "<Box style={{ height: 120, display: 'flex', flexDirection: 'column', justifyContent: 'center', "
   "alignItems: 'center', gap: 10 }}>"
 + T("【姓名】　　【专业】", 26) + T("【开题日期】", 24, False, GREY) + "</Box>")
A(("16", slide("", "", [thx])))

import shutil
shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(OUT, exist_ok=True)
for i, (n, c) in enumerate(P, 1):
    io.open(os.path.join(OUT, "%02d.slide" % i), "w", encoding="utf-8").write(c)
print("wrote %d slides into %s/" % (len(P), OUT))
