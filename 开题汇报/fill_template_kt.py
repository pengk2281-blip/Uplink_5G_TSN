# -*- coding: utf-8 -*-
"""把本项目内容按「对号入座 + 不超原框容量」的方式填入学校开题报告模板。

与上一版的区别：
  ① 每段文字按**模板原框的字数**裁剪（原文长度＝版式容量的实测标尺）；
  ② P16 移除模板遗留的**公式截图**（属他人内容）；
  ③ 表格单元使用 a:txBody（表是纯 DrawingML）。
"""
import zipfile, re, os, copy
import xml.etree.ElementTree as ET

SRC = r'C:\Users\KPP\Desktop\开题\开题报告模板.pptx'
OUT = r'C:\Users\KPP\Desktop\开题\开题报告_模板版.pptx'
A = 'http://schemas.openxmlformats.org/drawingml/2006/main'
P = 'http://schemas.openxmlformats.org/presentationml/2006/main'

zin = zipfile.ZipFile(SRC)
for m in re.finditer(r'xmlns:([A-Za-z0-9_.\-]+)="([^"]+)"', zin.read('ppt/slides/slide1.xml').decode('utf-8', 'ignore')):
    try:
        ET.register_namespace(m.group(1), m.group(2))
    except ValueError:
        pass


def set_paras(txBody, texts):
    paras = txBody.findall('{%s}p' % A)
    if not paras:
        return
    proto = copy.deepcopy(paras[0])
    for pa in paras:
        txBody.remove(pa)
    for t in texts:
        np_ = copy.deepcopy(proto)
        first = None
        for ch in list(np_):
            if ch.tag == '{%s}r' % A:
                if first is None:
                    first = ch
                    ts = ch.findall('{%s}t' % A)
                    for ex in ts[1:]:
                        ch.remove(ex)
                    if ts:
                        ts[0].text = t
                    else:
                        ET.SubElement(ch, '{%s}t' % A).text = t
                else:
                    np_.remove(ch)
            elif ch.tag in ('{%s}br' % A, '{%s}fld' % A):
                np_.remove(ch)
        if first is None:
            r = ET.SubElement(np_, '{%s}r' % A)
            ET.SubElement(r, '{%s}t' % A).text = t
        txBody.append(np_)


def set_cell(tc, text):
    tx = tc.find('{%s}txBody' % A)
    if tx is not None:
        set_paras(tx, [text])


FILL = {
 4: {'sp': {2: ['混合流与端到端确定性'],
            4: ['工业上行同时承载周期与事件两类业务：控制心跳与周期采样是严格周期的，告警与闭环指令是事件触发的。',
                '确定性要求是端到端的：截止期由无线段与网关段共同消耗，只优化一段无法给出端到端结论；3GPP 自 R16 起把 5G 系统集成为 TSN 的逻辑网桥，集成方式已定型。',
                '3GPP 引入免授权接入以避免逐流配置资源，其直接后果是网络侧不掌握每条流的资源与相位参数；共享竞争式接入下，空口段存在碰撞与重传。']}},
 5: {'sp': {2: ['决策视野失配'],
            4: ['空口侧：决策以子帧为步长，用本决策点可得的量（本步到达与分配动作）做出；网关侧以循环排队的批次周期转发。'],
            5: ['一次空口决策引发的网关排队后果，要到数毫秒之后才显现——即决策的观测窗口短于后果的时间尺度；这是分层系统的结构性事实。']}},
 6: {'sp': {2: ['离线与在线调度'],
            16: ['离线规划以「预先掌握全部流的信息」为前提：周期、偏移与门控表都在规划期给定，新增流量需要重新调度。',
                 '代表做法是逐流配置授权与相位配置、全局门控与注入规划。'],
            17: ['在线决策只用本决策点可得的量：',
                 '本步到达与分配动作；',
                 '运行期不交换控制信令。',
                 '此时下游排队状态不可能以观测形式出现，',
                 '只能以推演纳入——这正是本课题的切入点。']}},
 8: {'sp': {2: ['配置授权与门控'],
            4: ['路线一以周期调度为周期业务保留资源，需逐流资源与相位参数；路线二以全局门控与注入规划避免队列溢出，需全网流知识。']},
     'tbl': {0: [['作者', '标题', '期刊或会议', '解决问题'],
                 ['3GPP', 'TR 38.825: Study on NR to support non-public network and TSN', '3GPP 规范, 2023', '核心网可下发周期与偏移（本课题的基线一档）'],
                 ['Larrañaga-Zumeta 等', '5G configured grant scheduling for seamless integration with TSN industrial networks', 'Computer Communications, 2024', '配置授权对接 TSN；需逐流参数，事件流不适用'],
                 ['Deng 等', 'A survey of real-time ethernet modeling and design methodologies: From AVB to TSN', 'IEEE Access（综述）', '梳理 TSN 门控与调度机制']]}},
 9: {'sp': {2: ['跨域联合与学习型']},
     'tbl': {0: [['作者', '标题', '期刊或会议', '解决问题'],
                 ['H. Liu 等', 'End-to-end Flow Scheduling Optimization for Industrial 5G and TSN Integrated Networks', 'IEEE GLOBECOM 2024', 'GF-CQF＋多智能体学习；以自身注入量推演队列矩阵'],
                 ['J. Zhao 等', 'Deterministic Flow Scheduling in 5G-TSN for IIoT: A Learning-Based Adaptive MCG-GF-NOMA Approach', 'IEEE ICCC 2025', '自适应 MCG＋PPO；未建模、未给界'],
                 ['M. Li 等', 'DecAge: Decentralized Flow Scheduling for Industrial 5G and TSN Integrated Networks', 'IEEE TNSE 2024', '局部 actor＋中心 GAT critic；用 CG 偏移影响注入'],
                 ['Y. Peng 等', 'A Cross-Domain Joint Scheduling Framework for 5G and TSN to Mitigate Latency Jitter', 'IEEE ICCT 2025', '指出跨域接口失配是关键位置；需跨域全局视图']]}},
 10: {'sp': {2: ['学习型路线的观测范围'],
             4: ['该路线的决策在单个调度步内形成；训练期可用全局信息、执行期仅用局部信息。下游状态以「由自身注入量推演」的队列矩阵近似，因而不含到达不由本决策点决定的分量；其成立与失效条件尚未刻画。']}},
 11: {'sp': {13: ['缺口一：推演由自身注入量出发，成立与失效条件未刻画。→ Q1'],
             15: ['缺口二：批排序最优性与策略无关上界未刻画。→ Q2'],
             17: ['缺口三：功能分层、信息代价逐级量化与可代入边界未刻画；既有注入时移以启发式基线对照。→ Q3']}},
 13: {'sp': {7: ['刻画 5G-TSN 上行端到端确定性在「决策点只能观测或推演本地量」形态下的可达水平与失效边界；组织原则是分层就地修复。'],
             5: ['一次扩展＋三项内容：混合流负载模型（前提）；空口侧推演机制及其成立/失效条件；网关侧排序最优性与残余上界；分层协同与适用边界。'],
             13: ['Q1 空口侧如何推演后果？',
                  'Q2 网关侧以何顺序服务损失最小？',
                  'Q3 两项如何衔接与定价？']}},
 14: {'sp': {7: ['内容一：推演机制'],
             6: ['把「单步决策与跨帧排队」形式化为部分可观测决策问题；以影子队列确定性推演下游后果并折算为训练信号；交付成立与失效条件。'],
             15: ['内容二：批排序'],
             17: ['有效到期时刻排序即二分图最大权匹配：给逐格最优性与策略无关上界。'],
             16: ['内容三：收口'],
             18: ['因子化对照检验衔接，信息代价逐级对照，边界写成可代入判据。']}},
 15: {'sp': {2: ['理论：排队演化的确定性递推＋二分图匹配的经典结论＋容量上界的对偶论证。',
                 '先例：以虚拟量处理长期约束的既有范式（方法学来源，非新颖性来源）。',
                 '技术：平台与参数集来自对靶标方案的部分复现；训练框架可直接复用。',
                 '网关侧为 O(n log n) 本地排序，不改注入时刻与门控配置。'],
             3: ['流量模型：既有工作多为独立到达；本课题纳入工业周期＋事件混合与相位结构。',
                 '时间尺度：既有工作把两侧时隙对齐；本课题把尺度差作为建模对象。',
                 '交付形态：从启发式方案到成对条件＋与策略无关的残余上界。']}},
 16: {'sp': {2: ['内容一的形式化'],
             5: ['状态含下游队列长度，观测不含它。'],
             9: ['推演输入：'],
             10: ['本步到达与分配动作；'],
             11: ['网关容量 C 与时效窗口 W（部署期公开参数）。'],
             13: ['一致性条件即本项刻画的对象。']},
      'drop_pics': True},
 17: {'sp': {2: ['有效到期时刻', '由鲜度窗口与截止期折算的排序键'],
             3: ['排序规则', '按有效到期时刻升序服务即该批最优的必要结构'],
             4: ['【输入】：到达批次、容量 C、时效窗口 W',
                 '【输出】：本批服务顺序',
                 '【过程】：',
                 '把「每槽放行哪些流」写成二分图：流×时隙，权为时效；',
                 '按有效到期时刻升序 ⇔ 最大权匹配；',
                 '由匹配对偶给出与策略无关的容量上界；',
                 '残余的不可恢复部分由该上界定性。'],
             6: ['内容二：网关侧时效感知批排序']}},
 19: {'sp': {7: ['5G-TSN 上行仿真平台（空口竞争段＋CQF 网关段）'],
             9: ['靶标参数集与守恒口径的负载生成器'],
             11: ['预注册登记册与五条成功判据（S1–S5）'],
             13: ['熟悉 3GPP TR 38.825 与 IEEE 802.1 系列'],
             15: ['完成四条路线调研与最近邻核验'],
             17: ['完成影子队列条件与批排序最优性的前期推导']}},
 21: {'tbl': {0: [['时间', '进度安排'],
                  ['现在 — 2026.10', '混合流负载模型；POMDP 形式化；影子队列输入清单与更新规则'],
                  ['2026.11 — 2027.01', '训练回路改造；跨工况实验；刻画推演的成立与失效条件'],
                  ['2027.01 — 2027.04', '有效到期时刻定义与排序规则；匹配对偶最优性；残余上界'],
                  ['2027.04 — 2027.06', '因子化对照与符号预测；信息代价对照；可代入边界判据'],
                  ['2027.06 — 2027.09', '补齐实验与对比，撰写并投稿一篇相关论文'],
                  ['2027.10 — 2028.04', '完成毕业论文']]}},
}

# 参考文献（P23 7 条 / P24 9 条 / P25 4 条，与模板段数一一对应）
FILL[23] = {'sp': {2: ['[1] 3GPP. TR 38.825: Study on NR to support non-public network and TSN. 3GPP, 2023.',
                       '[2] IEEE Std 802.1Qbv-2015. Enhancements for Scheduled Traffic. IEEE, 2015.',
                       '[3] IEEE Std 802.1Qcr-2020. Asynchronous Traffic Shaping. IEEE, 2020.',
                       '[4] J. Zhao, et al. A Joint Flow Scheduling Scheme for the Uplink of 5G-TSN in IIoT Systems. IEEE TCCN, 12: 2339–2354, 2026.',
                       '[5] J. Zhao, et al. Deterministic Flow Scheduling in 5G-TSN for IIoT: A Learning-Based Adaptive MCG-GF-NOMA Approach. IEEE ICCC 2025: 1–6.',
                       '[6] H. Liu, et al. End-to-end Flow Scheduling Optimization for Industrial 5G and TSN Integrated Networks. IEEE GLOBECOM 2024: 1797–1802.',
                       '[7] M. Li, et al. DecAge: Decentralized Flow Scheduling for Industrial 5G and TSN Integrated Networks. IEEE TNSE, 11(1): 543–555, 2024.']}}
FILL[24] = {'sp': {2: ['[8] M. Larrañaga-Zumeta, et al. 5G configured grant scheduling for seamless integration with TSN industrial networks. Computer Communications, 2024.',
                       '[9] Y. Zhang, et al. Seamless Scheduling for NFV-Enabled 5G-TSN Network: A Full-Path AoI Based Method. IEEE TII, 20(12): 13513–13525, 2024.',
                       '[10] Y. Peng, et al. A Cross-Domain Joint Scheduling Framework for 5G and TSN to Mitigate Latency Jitter. IEEE ICCT 2025: 1139–1143.',
                       '[11] H. Li, et al. Cross-Layer Scheduling Optimization of 5G-TSN Integrated Networks. IEEE OJCOMS, 7: 8714–8730, 2026.',
                       '[12] X. Wang, et al. Joint Optimization of Routing and Scheduling in Cross-Domain Deterministic Networks. IEEE TNSM, 23: 3921–3933, 2026.',
                       '[13] H. Su, et al. A hierarchical 5G-TSN integrated architecture with load-balancing oriented resource allocation. JNCA, 251: 104488, 2026.',
                       '[14] L. Liu, et al. Sparse Signal Processing for Grant-Free Massive Connectivity. IEEE SPM, 35(5): 88–99, 2018.',
                       '[15] A. Jacquelin, et al. Grant-Free Access with Multipacket Reception: Analysis and Reinforcement Learning Optimization. IEEE WONS 2019.',
                       '[16] C. L. Liu, J. W. Layland. Scheduling Algorithms for Multiprogramming in a Hard-Real-Time Environment. JACM, 20(1): 46–61, 1973.']}}
FILL[25] = {'sp': {2: ['[17] M. L. Dertouzos. Control Robotics: The Procedural Control of Physical Processes. IFIP Congress, 1974.',
                       '[18] P. Avila-Campos, et al. Routing and Scheduling of Time-Triggered Traffic in Time-Sensitive Networks. IEEE, 2020.',
                       '[19] K. Huang, et al. A period-aware routing method for IEEE 802.1Qbv TSN networks. Electronics, 2021.',
                       '[20] F. Gartner, et al. On the Incremental Reconfiguration of Time-sensitive Networks at Runtime. IFIP Networking, 2022.']}}

# 封面（P1）与致谢（P26）的姓名占位
FILL[1] = {'sp': {0: ['面向 5G-TSN 混合流的虚拟队列引导强化学习调度研究'],
                  1: ['汇报人：（请填写姓名）\t\t指导老师：潘伟锵',
                      '学院：电子与信息学院        \t专业：电子信息',
                      '学位类别：专业型硕士']}}
FILL[26] = {'sp': {1: ['汇报人：（请填写姓名）', '指导老师：潘伟锵']}}

modified = {}
for num, plan in FILL.items():
    name = 'ppt/slides/slide%d.xml' % num
    root = ET.fromstring(zin.read(name))
    sps = list(root.iter('{%s}sp' % P))
    for si, texts in plan.get('sp', {}).items():
        tx = sps[si].find('.//{%s}txBody' % P)
        if tx is None:
            print('  ⚠️ P%d sp%d 无文本体' % (num, si)); continue
        set_paras(tx, texts)
    for gi, data in plan.get('tbl', {}).items():
        tbs = [gf.find('.//{%s}tbl' % A) for gf in root.iter('{%s}graphicFrame' % P)]
        tbs = [t for t in tbs if t is not None]
        if gi >= len(tbs):
            print('  ⚠️ P%d 无表 %d' % (num, gi)); continue
        trs = tbs[gi].findall('{%s}tr' % A)
        for ri, cells in enumerate(data):
            if ri >= len(trs): continue
            tcs = trs[ri].findall('{%s}tc' % A)
            for ci, txt in enumerate(cells):
                if ci < len(tcs):
                    set_cell(tcs[ci], txt)
    if plan.get('drop_pics'):
        spTree = root.find('.//{%s}cSld/{%s}spTree' % (P, P))
        for pic in list(spTree.findall('{%s}pic' % P)):
            spTree.remove(pic)
    modified[name] = ET.tostring(root, xml_declaration=True, encoding='UTF-8')

# 日期占位（未填页）
for num in range(1, 27):
    name = 'ppt/slides/slide%d.xml' % num
    if name in modified:
        continue
    raw = zin.read(name).decode('utf-8')
    if '2025/08/31' in raw:
        modified[name] = raw.replace('2025/08/31', '2026/09/18').encode('utf-8')

if os.path.exists(OUT):
    os.remove(OUT)
zout = zipfile.ZipFile(OUT, 'w', zipfile.ZIP_DEFLATED)
for item in zin.infolist():
    zout.writestr(item, modified.get(item.filename) or zin.read(item.filename))
zout.close()
print('  ✓ 已生成 %s（%d KB）' % (OUT, os.path.getsize(OUT) // 1024))
