# -*- coding: utf-8 -*-
"""以「开题报告模板.pptx」的版式为骨架，装入 20 页内容，产出「开题报告_20页.pptx」。

设计原则
--------
① **骨架不动**：只借用模板已有页面（版式、背景、页眉页脚、母版主题、校徽），
   逐页"换血"——替换文本、删除与内容无关的图与标注；**不新建版式**。
② **讲稿进备注页**：用户给的「讲稿」一律写入 PowerPoint 备注（演讲者视图），不上页面。
③ **自有图复用**：从 `开题汇报/开题报告_模板版.pptx` 取出 our_fig5/16/17.png，
   放进模板为图片预留的同一位置（几何完全照搬）。
④ **清场**：页面文字虽被整体替换，仍须删掉师兄的图（image6/15 等）、清元数据与备注残留。

页 ↔ 骨架 映射（源页 → 复用处）
    1  封面          ← slide1
    2  目录(9 项)    ← slide2（克隆 3 个分组，排成 3×3）
    3  背景①        ← slide4（保留 image6 = 通用 TSN 能力图）
    4  背景②        ← slide4（删 image6，换 our_fig5）
    5  现状①(三列)  ← slide14（01/02/03 卡片）
    6  现状②(两栏)  ← slide6
    7  问题与目标    ← slide13
    8  内容总览      ← slide19（左 3 + 右 3）
    9  RC1 动机      ← slide15（左 4 段 + 右 3 段）
   10  RC1 内容      ← slide4（删 image6，换 our_fig16）
   11  RC2           ← slide4（删 image6，换 our_fig17）
   12  RC3           ← slide11（标题 + 三张卡片）
   13  技术路线      ← slide14
   14  可行性·理论   ← slide15
   15  可行性·技术   ← slide6
   16  研究基础      ← slide19
   17  预期成果      ← slide19
   18  进度安排      ← slide21（空页，自建 6×3 表格）
   19  参考文献      ← slide23
   20  致谢          ← slide26
"""
from __future__ import annotations

import copy
import os
import re
import shutil
import zipfile
from pathlib import Path
import xml.etree.ElementTree as ET

A = 'http://schemas.openxmlformats.org/drawingml/2006/main'
P = 'http://schemas.openxmlformats.org/presentationml/2006/main'
R = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
TBL_URI = 'http://schemas.openxmlformats.org/drawingml/2006/table'
CM = 360000

SRC = Path(r'C:\Users\KPP\Desktop\开题\开题报告模板.pptx')
ASSETS = Path(r'C:\Users\KPP\Desktop\复现\Uplink_5G_TSN\开题汇报\开题报告_模板版.pptx')
OUT = Path(r'C:\Users\KPP\Desktop\开题\开题报告_20页.pptx')
DATE = '2026/09/18'
HDR = {
    3: '01 研究背景与意义', 4: '01 研究背景与意义',
    5: '02 国内外研究现状', 6: '02 国内外研究现状',
    7: '03 研究问题与目标',
    8: '04 研究内容与方案设想', 9: '04 研究内容与方案设想', 10: '04 研究内容与方案设想',
    11: '04 研究内容与方案设想', 12: '04 研究内容与方案设想', 13: '04 研究内容与方案设想',
    14: '05 可行性分析', 15: '05 可行性分析',
    16: '06 研究基础',
    17: '07 预期成果与创新点',
    18: '08 进度安排',
    19: '09 参考文献',
}

# 每页用到的自有图：out → 媒体名；以及要删掉的师兄素材
FIG = {4: 'our_fig5.png', 10: 'our_fig16.png', 11: 'our_fig17.png'}
DROP_IMG = {4: ['image6.png'], 10: ['image6.png'], 11: ['image6.png'],
            8: ['image15.jpg'], 16: ['image15.jpg'], 17: ['image15.jpg']}

# (源页, 备注源页或 None) —— 备注源页 None 表示整体克隆一个空白备注页
SPEC = {1: ('slide1.xml', 'notesSlide1.xml'), 2: ('slide2.xml', 'notesSlide2.xml'),
        3: ('slide4.xml', 'notesSlide3.xml'), 4: ('slide4.xml', 'notesSlide3.xml'),
        5: ('slide8.xml', 'notesSlide6.xml'), 6: ('slide6.xml', 'notesSlide5.xml'),
        7: ('slide13.xml', 'notesSlide10.xml'), 8: ('slide19.xml', 'notesSlide15.xml'),
        9: ('slide15.xml', 'notesSlide12.xml'), 10: ('slide4.xml', 'notesSlide3.xml'),
        11: ('slide4.xml', 'notesSlide3.xml'), 12: ('slide11.xml', 'notesSlide9.xml'),
        13: ('slide14.xml', 'notesSlide11.xml'), 14: ('slide15.xml', 'notesSlide12.xml'),
        15: ('slide6.xml', 'notesSlide5.xml'), 16: ('slide19.xml', 'notesSlide15.xml'),
        17: ('slide19.xml', 'notesSlide15.xml'), 18: ('slide21.xml', 'notesSlide16.xml'),
        19: ('slide23.xml', 'notesSlide17.xml'), 20: ('slide26.xml', 'notesSlide13.xml')}

# 需要整体重建的表：(段落行, 各列宽 cm)。模板里 a:tbl 才是表格（p:tbl 查不到！）
#   P5  ← slide8 的文献表页（原 4×4）→ 4×3；P18 ← slide21 的进度表（原 7×2）→ 6×3
TBL = {
    5: ([['方法类别', '特点', '代表性工作'],
         ['静态逐流配置', '确定性好，开销随设备数增长', 'CG、SPS'],
         ['共享免授权固定分配', '开销低，碰撞控制较弱', 'GF-NOMA'],
         ['学习型自适应分配', '自适应，多面向纯事件流', 'CMA-PPO 等']],
        [6.0, 9.0, 15.2]),
    18: ([['阶段', '时间', '主要工作'],
          ['第一阶段', '第 1–3 月', '文献调研、形式化建模、仿真环境完善'],
          ['第二阶段', '第 4–7 月', 'RC1 空口侧虚拟队列引导算法实现与仿真'],
          ['第三阶段', '第 8–10 月', 'RC2 网关侧 f-EDF 性能分析与仿真验证'],
          ['第四阶段', '第 11–13 月', 'RC3 分层消融、信息代价与适用范围探索'],
          ['第五阶段', '第 14–15 月', '论文撰写、实验补全、修改定稿']],
        [5.0, 6.0, 14.0]),
}

# ---------- 文本替换表：(out, 源页锚点, 新段落列表) ----------
# 锚点为**源页实文**的子串（唯一即可）。
TEXT = [
    # ── P1 封面 ──
    (1, '基于负载均衡的时间敏感网络在线调度技术研究',
     ['面向 5G-TSN 混合流的虚拟队列引导强化学习调度研究']),
    (1, '汇报人：严伟豪',
     ['硕士学位论文开题报告',
      '汇报人：〔请填写姓名〕        导师：〔请填写姓名〕',
      '专业：电子信息        学位类别：专业型硕士']),
    # ── P3 背景① ──
    (3, '时间敏感网络',
     ['研究背景：工业确定性通信需求']),
    (3, '随着工业4.0',
     ['智能制造等工业场景对上行业务提出确定性时延与可靠性要求。',
      '3GPP R16 将 5G 定义为 TSN 透明逻辑网桥，实现无线网络与工业网络的融合。',
      '端到端确定性调度是该方向的核心问题之一。']),
    # ── P4 背景② ──
    (4, '时间敏感网络',
     ['研究背景：本课题关注的场景']),
    (4, '随着工业4.0',
     ['接入方式：海量工业设备采用免授权上行接入，基站不逐流配置资源。',
      '业务构成：工业现场同时存在周期采样流（传感器）与事件触发流（报警）。',
      '调度节点：空口侧以子帧为步长分配竞争资源，网关侧按固定周期批处理转发。']),
    # ── P5 现状①（用模板的文献表页，表体整体重建为 4×3） ──
    (5, '经典调度技术', ['研究现状（一）：空口侧调度方法']),
    # ── P6 现状②（两栏） ──
    # ⚠️ 标题带与右栏标题在源页里**同名**（都是「在线调度」）⇒ 必须用第 2 个匹配，
    #    且**先改第 2 个**再改第 1 个，否则前一次改写会让后一次的序号错位。
    (6, '在线调度', ['代表性工作与其建模范围'], 2),
    (6, '在线调度', ['研究现状（二）：跨域协同与代表性工作'], 1),
    (6, '离线调度',
     ['TSN 侧与跨域联合调度']),
    (6, '在线调度方法通过部分指标',
     ['已有研究提出 5G-TSN 联合调度框架，用 CMA-PPO 优化空口配置，'
      '网关侧结合 AoS 排序；该工作以事件触发流为主要建模对象。']),
    (6, '在TSN中，通过GCL来保证',
     ['TSN 侧由 GCL / CQF 提供有线确定性，但依赖预配置门控表；'
      '跨域联合调度工作多假设可交换信息、可逐流配置，在透明网桥架构下部署代价较高。']),
    # ── P7 研究问题与目标 ──
    (7, '研究目标、内容和拟解决的关键问题',
     ['研究问题与目标']),
    (7, '研究目标',
     ['研究目标']),
    (7, '研究内容',
     ['研究问题']),
    (7, '拟解决的关键问题',
     ['研究边界']),
    (7, '如何高效调度新增流量？',
     ['本课题限定于免授权接入、不逐流配置、运行期无跨域动态信令的条件；'
      '不涉及跨域联合优化，也不涉及逐流专用授权配置。']),
    (7, '为了解决动态场景下调度效率以及调度成功率问题',
     ['① 分析单子帧空口决策与跨子帧网关排队之间的耦合关系；',
      '② 拟探索面向混合流的空口侧资源自适应调度方法；',
      '③ 拟设计网关侧时效感知批调度机制，并分析其最优性；',
      '④ 拟初步刻画分层调度的适用范围与信息代价。']),
    (7, '设计合理的评价指标作为负载评判依据',
     ['在免授权接入、不逐流配置、运行期无跨域动态信令的条件下，面向工业周期＋事件混合流，'
      '拟研究空口-网关分层调度机制，探索其对端到端截止期成功流数的改善能力。']),
    # ── P8 研究内容总览 ──
    (8, '已具备的研究条件', ['研究内容']),
    (8, '相关研究工作积累', ['对应目标与方法设想']),
    (8, '实验室已有的高性能工作站、TSN交换机、控制器等设备',
     ['RC1　空口侧虚拟队列引导学习']),
    (8, '已搭建的TSN调度实验环境',
     ['RC2　网关侧时效感知批排序']),
    (8, '现有开源仿真平台OpenTSN、TSNConf、NeSTiNg等',
     ['RC3　分层协同与适用范围']),
    (8, '了解并熟悉了TSN相关协议的内容',
     ['目标 1＋2：拟在训练回路中引入虚拟网关排队信息，探索对端到端性能的改善。'], 1, 1100),
    (8, '调研TSN路由与调度算法的现有研究',
     ['目标 3：拟设计 f-EDF 排序规则，并探索其最优性边界。'], 1, 1100),
    (8, '基于已搭建的实验环境进行了在线调度相关实验',
     ['目标 4：拟通过消融实验与对照分析，初步刻画适用范围。'], 1, 1100),
    # ── P9 RC1 动机 ──
    (9, '可行性分析', ['问题动机']),
    (9, '创新性', ['方法设想']),
    (9, 'Python的networkx、z3等库提供了各种各样的函数',
     ['现有学习型方案的观测空间多为空口局部统计，网关排队状态未显式建模。',
      '端到端奖励信号经多子帧延迟，信用分配存在不确定性。',
      '超时后果在决策时刻尚不可见，观测窗口短于后果的时间尺度。']),
    (9, '多目标优化与权衡',
     ['拟在训练阶段用部署期已知的静态网关参数，确定性地推演排队演化。',
      '将超时后果折算为训练信号；在线推断不增加观测维度。',
      '具体改善效果拟通过仿真实验探索。']),
    # ── P10 RC1 内容 ──
    (10, '时间敏感网络', ['RC1：研究内容与验证思路']),
    (10, '随着工业4.0',
     ['建立端到端跨层时效演化的形式化模型。',
      '设计虚拟网关影子队列的推演机制：只需基站本地可得的解码时间，'
      '加上部署期已知的网关参数，不需要运行期跨域信令。',
      '将排队惩罚信号注入训练回路，改造 RL 训练过程。',
      '验证思路：在不同流量混合比例下，对比改造前后的端到端性能差异；'
      '对照设置采用有 / 无推演信号的配对比较。']),
    # ── P11 RC2 ──
    (11, '时间敏感网络', ['RC2：网关侧批排序与最优性探索']),
    (11, '随着工业4.0',
     ['TSN 网关每槽固定服务一定数量的流，流超出新鲜度约束即被丢弃。',
      '拟设计 f-EDF（新鲜度感知最早到期优先）批内排序规则。',
      '拟通过二分图匹配对偶等理论工具，分析 f-EDF 在给定模型下的性能边界。',
      '拟推导与具体策略无关的残余性能上界。']),
    # ── P12 RC3（三张卡片） ──
    (12, '总结', ['RC3：分层协同与适用范围探索']),
    (12, '存在问题', ['三个待答问题']),
    (12, '离线路由与调度算法不适合应用于流量新增',
     ['功能衔接：拟通过因子化消融，分析空口侧与网关侧改进的交互效应。']),
    (12, '缺乏在新增流冲突时最小化重调度',
     ['信息代价：拟设置不同信息档位的对照组，初步探索性能与信息开销的关系。']),
    (12, '当前流的调度调度结果会影响到后续流量',
     ['适用范围：拟将分层方案的适用条件整理为可代入的判据形式。']),
    # ── P13 技术路线（三列） ──
    (13, '技术路线', ['技术路线概览']),
    (13, '基于最短路径的预路由', ['工业混合流建模与形式化描述']),
    (13, '在离线阶段，根据最短路径计算出',
     ['先完成工业周期＋事件混合流的场景建模与端到端时效演化的形式化描述。'
      '依据：沿用已有的守恒负载生成与端到端评测口径。']),
    (13, '基于的负载均衡的增量调度', ['空口侧与网关侧并行推进']),
    (13, '对于新增流，根据负载大小',
     ['RC1 虚拟队列引导学习与 RC2 时效感知批排序在同一仿真条件下并行推进。'
      '依据：推演仅依赖本地可测量，不改变在线架构；批排序分析可借鉴二分图匹配与排队论的既有工具。']),
    (13, '重调度代价最小化', ['分层仿真验证与边界刻画']),
    (13, '在新增流量无法调度时优先尝试',
     ['RC3 消融对照与适用范围，输出可代入的判据。'
      '依据：训练期注入辅助信号在 reward shaping 等方向已有研究先例，拟探索其在跨层调度场景的适用性。']),
    # ── P14 可行性·理论与方法 ──
    (14, '可行性分析', ['理论层面']),
    (14, '创新性', ['方法层面的已有依据']),
    (14, 'Python的networkx、z3等库提供了各种各样的函数',
     ['虚拟队列推演不增加在线观测维度——仅训练期使用，推断期架构不变。',
      '批排序性能分析可嵌入二分图匹配与网络演算的已有理论框架。',
      '分层分解与因子化消融是系统研究中常用的分析方法。']),
    (14, '多目标优化与权衡',
     ['训练期辅助信号注入：reward shaping、内在动机等领域已有大量研究。',
      '虚拟队列思想：随机网络优化中已有应用。',
      '二分图匹配与调度最优性：运筹学经典结论。']),
    # ── P15 可行性·技术层面（两栏） ──
    (15, '在线调度', ['可扩展性与已有集成'], 2),
    (15, '在线调度', ['可行性分析：技术层面'], 1),
    (15, '离线调度', ['平台与模块']),
    (15, '在线调度方法通过部分指标',
     ['仿真平台模块化，扩展新工况只需配置参数，无需重写核心框架。',
      '强化学习训练框架（PPO / CMA-PPO）已集成。',
      '网关批处理调度模块已建成。']),
    (15, '在TSN中，通过GCL来保证',
     ['免授权接入、资源分配、网关批处理等核心模块均已建成并跑通。',
      '负载生成模块支持周期与事件两类业务的混合配置。',
      '本节为能力说明，不陈述数值结果。']),
    # ── P16 研究基础 ──
    (16, '已具备的研究条件', ['由前期工作获得的条件']),
    (16, '相关研究工作积累', ['相关工作的积累']),
    (16, '实验室已有的高性能工作站、TSN交换机、控制器等设备',
     ['5G-TSN 上行联合调度仿真平台（免授权接入、资源分配、网关批处理）。'], 1, 1100),
    (16, '已搭建的TSN调度实验环境',
     ['周期＋事件混合流负载生成模块。'], 1, 1100),
    (16, '现有开源仿真平台OpenTSN、TSNConf、NeSTiNg等',
     ['强化学习训练框架（PPO / CMA-PPO）已集成。'], 1, 1100),
    (16, '了解并熟悉了TSN相关协议的内容',
     ['文献调研：强化学习调度与 TSN 批处理的基本方法。'], 1, 1100),
    (16, '调研TSN路由与调度算法的现有研究',
     ['熟悉二分图匹配、排队论等理论工具。'], 1, 1100),
    (16, '基于已搭建的实验环境进行了在线调度相关实验',
     ['网关批处理调度模块已建成并跑通。'], 1, 1100),
    # ── P17 预期成果与创新点 ──
    (17, '已具备的研究条件', ['预期成果']),
    (17, '相关研究工作积累', ['主要创新点（拟探索的方向）']),
    (17, '实验室已有的高性能工作站、TSN交换机、控制器等设备',
     ['面向工业混合流的 5G-TSN 分层调度方案一套。'], 1, 1100),
    (17, '已搭建的TSN调度实验环境',
     ['网关侧批排序性能边界的理论分析一份。'], 1, 1100),
    (17, '现有开源仿真平台OpenTSN、TSNConf、NeSTiNg等',
     ['拟申请发明专利 1 项；拟发表会议论文 1 篇。'], 1, 1100),
    (17, '了解并熟悉了TSN相关协议的内容',
     ['虚拟队列引导的训练改进：拟探索将网关排队机理注入 RL 训练回路、在线零开销的可行性。'], 1, 1100),
    (17, '调研TSN路由与调度算法的现有研究',
     ['确定性保底设计：拟设计 f-EDF 批排序规则，并探索其最优性边界。'], 1, 1100),
    (17, '基于已搭建的实验环境进行了在线调度相关实验',
     ['适用范围刻画：拟初步量化分层方案的信息代价与适用条件。'], 1, 1100),
    # ── P19 参考文献 ──
    (19, 'Deng L', [
        '[1] 5G-TSN 上行联合调度代表性工作（CMA-PPO 方向）。',
        '[2] 3GPP TS 23.501. System Architecture for the 5G System.',
        '[3] IEEE 802.1Qch. Cyclic Queuing and Forwarding.',
        '[4] Ng A Y, Harada D, Russell S. Policy Invariance under Reward '
        'Transformations: Theory and Application to Reward Shaping. ICML, 1999.',
        '[5] Neely M J. Stochastic Network Optimization with Application to '
        'Communication and Queueing Systems. Morgan & Claypool, 2010.',
        '[6] 5G-TSN 联合调度相关近作 3–5 篇（含 DecAge、FDRS/GF-CQF 等）。',
    ]),
    # ── P20 致谢 ──
    (20, 'Thanks!', ['感谢导师的悉心指导，感谢答辩委员会的宝贵意见，感谢实验室同学的支持与帮助。']),
    (20, '汇报人：严伟豪', ['汇报人：〔请填写姓名〕        导师：〔请填写姓名〕']),
]

# 备注（讲稿）：out → 段落列表
NOTES = {
    3: ['各位老师好。智能制造场景下，工业设备的上行数据传输对时延和确定性有较高要求。'
        '3GPP R16 标准将 5G 与 TSN 时间敏感网络融合，使 5G 成为工业专网的承载方案。'
        '在这个背景下，如何实现端到端的确定性调度，是当前研究关注的问题之一。'],
    4: ['本课题关注的具体场景是：工业现场有大量设备，不可能逐个配置专用资源，所以采用免授权接入。'
        '这些设备的业务不是单一的——既有周期性的传感器采样，也有随机触发的事件报警。'
        '调度发生在两个节点上：空口侧每个子帧做一次资源分配，TSN 网关按固定周期做批处理转发。'
        '本课题拟在这个场景下研究端到端调度问题。'],
    5: ['空口侧的调度方法大致分三类。第一类是静态逐流配置，给每台设备配专用资源，'
        '确定性好但设备多了开销大。第二类是共享免授权固定分配，大家共用资源池，简单但碰撞控制有限。'
        '第三类是近两年兴起的学习型方法，用强化学习自适应调整竞争资源。'
        '目前这类学习型工作大多面向随机事件流，对周期流的考虑较少。'],
    6: ['跨域这一侧，TSN 本身的确定性调度已经比较成熟，靠预配置门控表。'
        '跨域联合调度的文章不少，但大多假设两边能交换信息、能做逐流配置，'
        '在透明网桥架构下部署代价较高。已有代表性工作用 CMA-PPO 做空口侧自适应。'
        '我们注意到，这类工作主要建模的是事件触发流，对工业现场普遍存在的周期流涉及较少。'],
    7: ['基于上述背景，本课题的研究问题是：在免授权接入、不逐流配置、运行期不交换跨域信令的条件下，'
        '面向工业混合流，研究空口和网关分层的调度机制，探索它对端到端截止期成功交付流数的改善能力。'
        '围绕这个问题，我们设了四个目标：第一，分析空口决策和网关排队之间的耦合关系；'
        '第二，探索空口侧的自适应调度方法；第三，设计网关侧的批调度机制并分析其最优性；'
        '第四，初步刻画这套分层方案的适用范围和信息代价。'],
    8: ['围绕这四个目标，我们设计了三个研究内容。总体思路是：在混合流场景下，探索分层改进的路径。'
        '第一个内容在空口侧，拟在训练回路中引入虚拟网关排队信息，看能不能改善端到端性能。'
        '第二个内容在网关侧，拟设计一个时效感知的批排序规则，并分析它离最优还有多远。'
        '第三个内容在系统层面，拟通过消融和对照分析，初步刻画这套分层方案的适用范围。'],
    9: ['第一个研究内容的动机是这样的。现有的学习型调度方案，智能体观测到的大多是空口侧的局部统计，'
        '网关那边的排队状态没有显式建模。端到端的奖励虽然理论上包含了超时信息，'
        '但延迟跨了好几个子帧，信用分配上有不确定性。'
        '我们的方法设想是：在训练阶段，用部署期已知的网关参数，在本地确定性地推演一下排队演化，'
        '把超时后果折算成训练信号。在线推断的时候不动它，还是原来的观测维度。'
        '具体效果怎么样，我们拟通过仿真实验来探索。'],
    10: ['具体来说，第一步先把空口决策和网关排队的耦合关系形式化地写清楚。'
         '然后设计一个虚拟网关影子队列——它只需要基站本地能拿到的解码时间，'
         '加上部署期就已知的网关参数，不需要运行时跨域信令。'
         '把这个虚拟队列推演出来的超时量，折算成训练奖励的一部分，改造 RL 的训练过程。'
         '验证的时候，我们在不同的周期流占比下，对比改造前后的端到端性能，看这个思路有没有改善效果。'],
    11: ['第二个研究内容在网关侧。TSN 网关是周期性批处理的，每槽固定服务几个流，'
         '流超过新鲜度约束就被丢弃。我们拟设计一个 f-EDF 排序规则——在一批等待的流里，'
         '优先服务那些快到新鲜度截止时间的流。这个规则好不好？好到什么程度？'
         '我们拟通过二分图匹配对偶这些理论工具来分析它的性能边界，看看它离理论最优有多远。'
         '同时也拟推导一个和具体策略无关的性能上界。'],
    12: ['第三个研究内容是系统层面的。空口和网关这两层改了之后，效果是叠加还是有交互？'
         '我们拟通过因子化消融来探索——只改空口、只改网关、两个都改，看交互效应怎么样。'
         '然后我们拟设置几个不同信息档位的对照组，初步看看性能与信息开销之间的关系。'
         '最后，我们拟把这套分层方案的适用条件整理成一个可代入的判据，方便后续研究者参考。'],
    13: ['技术路线概括来说：先建模，然后空口侧和网关侧两条线并行，最后在系统层面做融合验证。'
         '为什么这个思路是值得探索的？有几点依据。第一，虚拟队列推演只用到基站本地能拿到的信息，'
         '不改变在线运行架构。第二，网关侧的批排序性能分析，二分图匹配和排队论都有成熟的理论工具可以借鉴。'
         '第三，在训练期注入辅助信号这个思路，在 reward shaping 等方向已经有不少研究先例，'
         '我们拟探索它在跨层调度场景下的适用性。'],
    14: ['可行性从理论和方法两个层面说。理论上，第一，虚拟队列只在训练期用，在线架构不变。'
         '第二，网关侧的批排序性能分析，可以借鉴二分图匹配和网络演算的已有理论框架。'
         '第三，分层分解和因子化消融是系统研究中常用的分析方法，方法论上是成熟的。'
         '方法层面，训练期注入辅助信号在 reward shaping 领域有大量研究，'
         '虚拟队列思想在随机网络优化中也有应用，二分图匹配的调度最优性是运筹学的经典结论。'
         '这些都为我们的思路提供了参考和依据。'],
    15: ['技术层面，我们已经搭建了 5G-TSN 上行联合调度的仿真平台，'
         '免授权接入、资源分配、网关批处理这些核心模块都已经建成并跑通。'
         '整个仿真平台是模块化的，后面加新的工况只需要配参数，不需要重写核心框架。'
         '强化学习的训练框架也已经集成了。所以技术上，现有基础是支撑后续研究展开的。'],
    16: ['研究基础方面，前期我们完成了一些平台搭建和技术储备工作。'
         '5G-TSN 上行联合调度的仿真平台已经搭好了，核心模块都实现了。混合流的负载生成模块也做好了。'
         '文献调研方面，我们对强化学习调度和 TSN 批处理的基本方法有了系统的了解。'
         '相关的理论工具——二分图匹配、排队论、PPO 训练框架——也都比较熟悉了。'
         '这些为后续研究提供了平台和技术基础。'],
    17: ['预期成果方面，我们希望形成一套面向工业混合流的分层调度方案，'
         '一份网关侧批排序性能边界的理论分析。同时拟申请发明专利 1 项，拟发表会议论文 1 篇。'
         '创新点可以归纳为三个方向：第一，拟探索把网关排队机理注入 RL 训练回路，'
         '在线不增加开销的可行性；第二，拟设计 f-EDF 批排序规则并分析它的最优性边界；'
         '第三，拟初步量化这套分层方案的信息代价和适用条件。'],
    18: ['进度安排上，前三个月做文献调研和建模，中间四个月做第一个研究内容——空口侧的虚拟队列引导算法。'
         '然后三个月做第二个研究内容——网关侧的性能分析和仿真验证。'
         '再用三个月做系统层面的消融和适用范围探索。最后两个月写论文。整体前紧后松，留足写论文的时间。'],
    19: ['以上是本课题的主要参考文献，涵盖了 5G-TSN 联合调度、TSN 标准、'
         '奖励塑形与随机网络优化等方向的基础工作。'],
    20: ['我的汇报到此结束，感谢各位老师。'],
}

# P18 进度表
SCHED = [('阶段', '时间', '主要工作'),
         ('第一阶段', '第 1–3 月', '文献调研、形式化建模、仿真环境完善'),
         ('第二阶段', '第 4–7 月', 'RC1 空口侧虚拟队列引导算法实现与仿真'),
         ('第三阶段', '第 8–10 月', 'RC2 网关侧 f-EDF 性能分析与仿真验证'),
         ('第四阶段', '第 11–13 月', 'RC3 分层消融、信息代价与适用范围探索'),
         ('第五阶段', '第 14–15 月', '论文撰写、实验补全、修改定稿')]

# P2 目录 9 项（3×3）
TOC = ['研究背景与意义', '国内外研究现状', '研究问题与目标',
       '研究内容与方案设想', '可行性分析', '研究基础',
       '预期成果与创新点', '进度安排', '参考文献']


def reg_ns(sample: str) -> None:
    for pfx, uri in re.findall(r'xmlns:([\w.\-]+)="([^"]+)"', sample):
        try:
            ET.register_namespace(pfx, uri)
        except ValueError:
            pass


def reg_ns_all(zin) -> None:
    """把包里**所有** XML 出现过的命名空间前缀都登记一遍。

    ⚠️ 只从某一页取样本会漏前缀 ⇒ ET 会把未登记的名字空间写成 ns0:/ns2:，
       而 `mc:Ignorable="a14"` 之类的属性值是**按前缀**写的，
       前缀被改名后两边对不上，PowerPoint 会认为文件损坏。
    """
    for n in zin.namelist():
        if n.endswith('.xml'):
            reg_ns(zin.read(n).decode('utf-8', 'ignore')[:4000])


def sp_text(sp) -> str:
    return ' '.join(''.join(t.text or '' for t in pa.iter('{%s}t' % A)).strip()
                    for pa in sp.iter('{%s}p' % A)).strip()


def set_paras(txBody, texts, sz=None) -> None:
    """按首个 a:p 作模板重建段落，保留字号/颜色/项目符号等 run 属性。"""
    paras = txBody.findall('{%s}p' % A)
    if not paras:
        return
    proto = copy.deepcopy(paras[0])
    for pa in paras:
        txBody.remove(pa)
    for s in texts:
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
                        ts[0].text = s
                    else:
                        ET.SubElement(ch, '{%s}t' % A).text = s
                    if sz:
                        rpr = ch.find('{%s}rPr' % A)
                        if rpr is None:
                            rpr = ET.Element('{%s}rPr' % A)
                            ch.insert(0, rpr)
                        rpr.set('sz', str(sz))
                else:
                    np_.remove(ch)
            elif ch.tag in ('{%s}br' % A, '{%s}fld' % A):
                np_.remove(ch)
        if first is None:
            r = ET.SubElement(np_, '{%s}r' % A)
            ET.SubElement(r, '{%s}t' % A).text = s
        txBody.append(np_)


def parent_map(root):
    pm = {}
    for par in root.iter():
        for ch in par:
            pm[ch] = par
    return pm


def build():
    zin = zipfile.ZipFile(SRC)
    reg_ns_all(zin)
    ordered = _order(zin)
    notes_of = _notes_map(zin, ordered)
    names = zin.namelist()
    mod = {}

    # ── 逐页构造 ──
    for out in range(1, 21):
        src_name, notes_src = SPEC[out]
        srels_src = zin.read('ppt/slides/_rels/%s.rels' % src_name).decode('utf-8')
        idmap = dict(re.findall(r'Id="([^"]+)"[^>]*Target="\.\./media/([^"]+)"', srels_src))
        imap = {v: k for k, v in idmap.items()}
        root = ET.fromstring(zin.read('ppt/slides/' + src_name))
        pm = parent_map(root)
        tree = root.find('.//{%s}cSld/{%s}spTree' % (P, P))

        # ① 删要丢的图（按媒体名定位 pic）
        for md in DROP_IMG.get(out, []):
            rid = imap.get(md)
            for pic in list(root.iter('{%s}pic' % P)):
                bl = pic.find('.//{%s}blip' % A)
                if bl is not None and bl.get('{%s}embed' % R) == rid:
                    pm[pic].remove(pic)
                    print('  P%-2d 删图 %s' % (out, md))

        # ② 换文本（条目可带第 4 元＝取第几个匹配，第 5 元＝强制字号，如 1100＝11pt）
        for item in TEXT:
            o, anchor, texts = item[0], item[1], item[2]
            nth = item[3] if len(item) > 3 else 1
            sz = item[4] if len(item) > 4 else None
            if o != out:
                continue
            sps = list(root.iter('{%s}sp' % P))
            exact = [sp for sp in sps if sp_text(sp) == anchor]
            subs = [sp for sp in sps if anchor in sp_text(sp)]
            pool = exact if exact else subs
            target = pool[nth - 1] if len(pool) >= nth else None
            if target is None:
                print('  ⚠️ P%-2d 锚点未命中：%s（第%d个，池中%d）'
                      % (out, anchor[:20], nth, len(pool)))
            else:
                # ⚠️ 必须"完全相等优先"：否则把标题改成「研究问题与目标」后，
                #    标签锚点「研究目标」会再次命中该标题并把它覆盖掉。
                set_paras(target.find('.//{%s}txBody' % P), texts, sz=sz)

        # ③ 页眉（章节号）与日期、页码
        # ⚠️ 页码只能按"等于源页号"来认：若用 `isdigit() and len<=2`，
        #    P5/P13 上的 01/02/03 编号牌会被一起改成页码（已踩过）。
        src_idx = int(re.search(r'\d+', src_name).group())
        if out in HDR:
            for sp in root.iter('{%s}sp' % P):
                t = sp_text(sp)
                if re.match(r'^0\d\s', t):
                    set_paras(sp.find('.//{%s}txBody' % P), [HDR[out]])
                    break
        for sp in root.iter('{%s}sp' % P):
            pr = sp.find('.//{%s}txBody' % P)
            if pr is None:
                continue
            t = sp_text(sp)
            if t == '2025/08/31':
                set_paras(pr, [DATE])
            elif t == str(src_idx):
                set_paras(pr, [str(out)])

        # ④ 插入自有图（占被删图的原位）
        if out in FIG:
            geo = _pic_geo(zin.read('ppt/slides/' + src_name), idmap, 'image6.png')
            if geo:
                _insert_pic(tree, 'rIdOur', *geo, 9500 + out, 'our-fig%d' % out)
                print('  P%-2d 插入 %s @ (%.1f,%.1f) %.1f×%.1f cm'
                      % (out, FIG[out], geo[0] / CM, geo[1] / CM, geo[2] / CM, geo[3] / CM))

        # ⑤ 表体重建（**就地替换**模板原有表格；另起一张会与旧表重叠）
        if out in TBL:
            rows, widths = TBL[out]
            ok = _replace_table(root, rows, widths)
            print('  P%-2d 表体重建 %s：%d 行 × %d 列'
                  % (out, '✓' if ok else '❌ 未找到原表', len(rows), len(rows[0])))

        # ⑥ P2 目录：9 项 3×3
        if out == 2:
            _reflow_toc(root, pm)

        mod['ppt/slides/slide%d.xml' % out] = ET.tostring(root, xml_declaration=True, encoding='UTF-8')

        # ⑦ 本页 rels：去掉被删图的 rel，补自有图 rel，改备注页指向
        rels = _rebuild_srels(zin, src_name, out, DROP_IMG.get(out, []), out in FIG)
        mod['ppt/slides/_rels/slide%d.xml.rels' % out] = rels.encode('utf-8')

        # ⑧ 备注页（讲稿）
        nsrc = notes_of.get(src_name) or 'notesSlide13.xml'
        nroot = ET.fromstring(zin.read('ppt/notesSlides/' + nsrc))
        _set_notes(nroot, NOTES.get(out, []), out)
        mod['ppt/notesSlides/notesSlide%d.xml' % out] = ET.tostring(
            nroot, xml_declaration=True, encoding='UTF-8')
        nrels = zin.read('ppt/notesSlides/_rels/%s.rels' % nsrc).decode('utf-8')
        nrels = re.sub(r'Target="\.\./slides/slide\d+\.xml"',
                       'Target="../slides/slide%d.xml"' % out, nrels)
        mod['ppt/notesSlides/_rels/notesSlide%d.xml.rels' % out] = nrels.encode('utf-8')

    # ── 组装 ──
    media_keep = set()
    for k, v in mod.items():
        if k.endswith('.rels'):
            for t in re.findall(r'Target="\.\./media/([^"]+)"', v.decode('utf-8')):
                media_keep.add('ppt/media/' + t)
    for md in FIG.values():
        media_keep.add('ppt/media/' + md)
    # 版式/母版引用的媒体也保留
    for n in names:
        if ('slideLayouts/_rels' in n or 'slideMasters/_rels' in n or
                'notesMaster' in n and n.endswith('.rels')):
            for t in re.findall(r'Target="\.\./media/([^"]+)"', zin.read(n).decode('utf-8', 'ignore')):
                media_keep.add('ppt/media/' + t)

    zout = zipfile.ZipFile(OUT, 'w', zipfile.ZIP_DEFLATED)
    # ① 非幻灯片类部件原样带过（版式/母版/主题/表格样式等）
    #    ⚠️ docProps 只能跳过要重写的 core.xml / app.xml；thumbnail.jpeg、custom.xml
    #       若一并跳过，`_rels/.rels` 里对它们的引用就成了悬空关系。
    for n in names:
        if (n.startswith('ppt/slides/') or n.startswith('ppt/notesSlides/') or
                n.startswith('ppt/media/') or n == '[Content_Types].xml' or
                n == 'ppt/presentation.xml' or n == 'ppt/_rels/presentation.xml.rels' or
                n in ('docProps/core.xml', 'docProps/app.xml')):
            continue
        data = zin.read(n)
        # 母版/版式的**日期占位默认值**里还留着上一版的提交日期
        # （页面上看不到，但一旦某页的日期占位为空就会显形）⇒ 一并改写
        if re.match(r'ppt/(slideLayouts|slideMasters|notesMasters|handoutMasters)/.*\.xml$', n):
            s = data.decode('utf-8')
            if '2025/08/31' in s:
                data = s.replace('2025/08/31', DATE).encode('utf-8')
        zout.writestr(n, data)
    # ② 媒体（只留被引用的）
    for n in sorted(x for x in names if x.startswith('ppt/media/')):
        if n in media_keep:
            zout.writestr(n, zin.read(n))
    # ③ 自有图
    za = zipfile.ZipFile(ASSETS)
    for md in FIG.values():
        zout.writestr('ppt/media/' + md, za.read('ppt/media/' + md))
    za.close()
    # ④ 幻灯片 / 备注页
    for k, v in sorted(mod.items()):
        zout.writestr(k, v)
    # ⑤ presentation.xml + rels + Content_Types + docProps
    zout.writestr('ppt/presentation.xml', _pres_xml(zin))
    zout.writestr('ppt/_rels/presentation.xml.rels', _pres_rels(zin))
    zout.writestr('[Content_Types].xml', _ct_xml(zin))
    for n in ('docProps/core.xml', 'docProps/app.xml'):
        if n in names:
            zout.writestr(n, _clean_docprop(zin.read(n).decode('utf-8'), n))
    zout.close()
    zin.close()
    print('\n  ✓ 已生成 %s' % OUT)


def _order(zin):
    pres = zin.read('ppt/presentation.xml').decode('utf-8')
    rels = zin.read('ppt/_rels/presentation.xml.rels').decode('utf-8')
    rid2 = dict(re.findall(r'Id="([^"]+)"[^>]*Target="slides/(slide\d+\.xml)"', rels))
    return [rid2[r] for r in re.findall(r'<p:sldId\b[^>]*?r:id="(rId[\w]+)"', pres)]


def _notes_map(zin, ordered):
    out = {}
    for name in ordered:
        try:
            srel = zin.read('ppt/slides/_rels/%s.rels' % name).decode('utf-8')
        except KeyError:
            continue
        m = re.search(r'Target="\.\./notesSlides/(notesSlide\d+\.xml)"', srel)
        if m:
            out[name] = m.group(1)
    return out


def _pic_geo(xml_bytes, idmap, media):
    """返回某媒体在页内的 (x, y, cx, cy)（EMU）。"""
    root = ET.fromstring(xml_bytes)
    want = {k for k, v in idmap.items() if v == media}
    for pic in root.iter('{%s}pic' % P):
        bl = pic.find('.//{%s}blip' % A)
        if bl is None or bl.get('{%s}embed' % R) not in want:
            continue
        xf = pic.find('.//{%s}xfrm' % A)
        off, ext = xf.find('{%s}off' % A), xf.find('{%s}ext' % A)
        return (int(off.get('x')), int(off.get('y')), int(ext.get('cx')), int(ext.get('cy')))
    return None


def _insert_pic(tree, rid, x, y, cx, cy, sid, name):
    pic = ET.SubElement(tree, '{%s}pic' % P)
    nv = ET.SubElement(pic, '{%s}nvPicPr' % P)
    c = ET.SubElement(nv, '{%s}cNvPr' % P)
    c.set('id', str(sid))
    c.set('name', name)
    cp = ET.SubElement(nv, '{%s}cNvPicPr' % P)
    ET.SubElement(cp, '{%s}picLocks' % A).set('noChangeAspect', '1')
    ET.SubElement(nv, '{%s}nvPr' % P)
    bf = ET.SubElement(pic, '{%s}blipFill' % P)
    bl = ET.SubElement(bf, '{%s}blip' % A)
    bl.set('{%s}embed' % R, rid)
    st = ET.SubElement(bf, '{%s}stretch' % A)
    ET.SubElement(st, '{%s}fillRect' % A)
    spPr = ET.SubElement(pic, '{%s}spPr' % P)
    xf = ET.SubElement(spPr, '{%s}xfrm' % A)
    o = ET.SubElement(xf, '{%s}off' % A); o.set('x', str(x)); o.set('y', str(y))
    e = ET.SubElement(xf, '{%s}ext' % A); e.set('cx', str(cx)); e.set('cy', str(cy))
    ET.SubElement(spPr, '{%s}prstGeom' % A).set('prst', 'rect')


def _rebuild_srels(zin, src_name, out, drop_media, need_fig):
    """重建该页的 slide rels：去掉被删图的 rel、插入自有图 rel、把备注页指向新页。

    ⚠️ 备注关系在 **slide 侧**（Type=.../notesSlide → ../notesSlides/notesSlideN.xml）。
       复用同一源页多次时必须逐页改写，否则多张幻灯片会指向同一个备注页。
    """
    rels = zin.read('ppt/slides/_rels/%s.rels' % src_name).decode('utf-8')
    for md in drop_media:
        rels = re.sub(r'<Relationship[^>]*Target="\.\./media/%s"[^>]*/>' % re.escape(md),
                      '', rels)
    rels = re.sub(r'(<Relationship[^>]*Target="\.\./notesSlides/)[^"]+(")',
                  r'\g<1>notesSlide%d.xml\g<2>' % out, rels)
    if 'notesSlide' not in rels:
        # 源页（如末尾幻灯片）本就没有备注关系 ⇒ 必须补一条，否则讲稿在放映时看不到
        used = set(re.findall(r'Id="([^"]+)"', rels))
        rid, i = 'rIdN', 0
        while rid in used:
            i += 1
            rid = 'rIdN%d' % i
        rels = rels.replace(
            '</Relationships>',
            '<Relationship Id="%s" Type="%s/notesSlide" '
            'Target="../notesSlides/notesSlide%d.xml"/></Relationships>' % (rid, R, out))
    if need_fig:
        rels = rels.replace(
            '</Relationships>',
            '<Relationship Id="rIdOur" Type="%s/image" Target="../media/%s"/></Relationships>'
            % (R, FIG[out]))
    return rels


def _set_notes(nroot, lines, out):
    body = None
    for sp in nroot.iter('{%s}sp' % P):
        ph = sp.find('.//{%s}ph' % P)
        if ph is not None and ph.get('type') == 'body':
            body = sp
            break
    if body is None:
        for sp in nroot.iter('{%s}sp' % P):
            if sp.find('.//{%s}txBody' % P) is not None and sp.find('.//{%s}ph' % P) is None:
                body = sp
                break
    if body is None:
        tree = nroot.find('.//{%s}cSld/{%s}spTree' % (P, P))
        sp = ET.SubElement(tree, '{%s}sp' % P)
        nv = ET.SubElement(sp, '{%s}nvSpPr' % P)
        c = ET.SubElement(nv, '{%s}cNvPr' % P); c.set('id', '900'); c.set('name', 'notes-body')
        ET.SubElement(nv, '{%s}cNvSpPr' % P)
        ET.SubElement(nv, '{%s}nvPr' % P)
        spPr = ET.SubElement(sp, '{%s}spPr' % P)
        xf = ET.SubElement(spPr, '{%s}xfrm' % A)
        o = ET.SubElement(xf, '{%s}off' % A); o.set('x', '914400'); o.set('y', '914400')
        e = ET.SubElement(xf, '{%s}ext' % A); e.set('cx', '8229600'); e.set('cy', '4572000')
        ET.SubElement(spPr, '{%s}prstGeom' % A).set('prst', 'rect')
        tb = ET.SubElement(sp, '{%s}txBody' % P)
        ET.SubElement(tb, '{%s}bodyPr' % A)
        ET.SubElement(tb, '{%s}lstStyle' % A)
        body = sp
    pr = body.find('.//{%s}txBody' % P)
    if pr is None:
        return
    set_paras(pr, lines or [''])
    # 页码占位符
    for sp in nroot.iter('{%s}sp' % P):
        ph = sp.find('.//{%s}ph' % P)
        if ph is not None and ph.get('type') == 'sldNum':
            p2 = sp.find('.//{%s}txBody' % P)
            if p2 is not None and se_text(p2).isdigit():
                set_paras(p2, [str(out)])


def se_text(tb):
    return ' '.join(''.join(t.text or '' for t in pa.iter('{%s}t' % A)).strip()
                    for pa in tb.iter('{%s}p' % A)).strip()


def _reflow_toc(root, pm):
    """把目录页的 6 个分组重排成 9 个（3×3）。"""
    groups = list(root.iter('{%s}grpSp' % P))
    if len(groups) < 6:
        print('  ⚠️ 目录页分组不足（%d），跳过重排' % len(groups))
        return
    proto = groups[0]
    tree = root.find('.//{%s}cSld/{%s}spTree' % (P, P))
    while len(groups) < 9:                     # 6 → 9：只补到 9 个，不多补
        g = copy.deepcopy(proto)
        tree.append(g)
        groups.append(g)
    groups = list(root.iter('{%s}grpSp' % P))[:9]
    xs = [CM * 1.7, CM * 8.1, CM * 14.5]
    ys = [CM * 6.2, CM * 10.2, CM * 14.2]
    for i, g in enumerate(groups):
        xf = g.find('{%s}grpSpPr/{%s}xfrm' % (P, A))
        off = xf.find('{%s}off' % A)
        off.set('x', str(int(xs[i % 3])))
        off.set('y', str(int(ys[i // 3])))
    # 编号与文字
    for i, g in enumerate(groups):
        sps = [sp for sp in g.iter('{%s}sp' % P)]
        for sp in sps:
            t = sp_text(sp).strip()
            pr = sp.find('.//{%s}txBody' % P)
            if not t:
                continue
            if re.fullmatch(r'0\d', t):
                set_paras(pr, ['%02d' % (i + 1)])
            else:
                set_paras(pr, [TOC[i]], sz=1200)
    print('  P2 目录重排为 9 项（3×3）')


def _replace_table(root, rows, widths):
    """就地重建模板原有表格的**表体**（保留 tblPr 里的样式引用 ⇒ 外观不变）。

    ⚠️ 不要"另加一张表"：模板本来就有表（`a:tbl`），新增会与旧表叠在一起。
    ⚠️ 表格是 `a:tbl`（在 `a:graphicData` 下），用 `p:tbl` 查会一无所获。
    """
    tbl = root.find('.//{%s}tbl' % A)
    if tbl is None:
        return False
    trs = tbl.findall('{%s}tr' % A)
    hdr = trs[0].findall('{%s}tc' % A)[0] if trs else None
    bod = (trs[1].findall('{%s}tc' % A)[0] if len(trs) > 1 else hdr)
    if hdr is None:
        return False
    # 只保留 tblPr，其余子元素清空后按 tblPr → tblGrid → tr… 的顺序重建
    for ch in list(tbl):
        if ch.tag != '{%s}tblPr' % A:
            tbl.remove(ch)
    grid = ET.SubElement(tbl, '{%s}tblGrid' % A)
    for w in widths:
        ET.SubElement(grid, '{%s}gridCol' % A).set('w', str(int(w * CM)))
    for ri, row in enumerate(rows):
        tr = ET.SubElement(tbl, '{%s}tr' % A)
        for val in row:
            tc = copy.deepcopy(hdr if ri == 0 else bod)
            tb = tc.find('{%s}txBody' % A)
            if tb is not None:
                set_paras(tb, [val])
            tr.append(tc)
    return True


def _add_table(tree, rows):
    x, y = int(1.7 * CM), int(4.6 * CM)
    cx, cy = int(30.4 * CM), int(11.0 * CM)
    gf = ET.SubElement(tree, '{%s}graphicFrame' % P)
    nv = ET.SubElement(gf, '{%s}nvGraphicFramePr' % P)
    c = ET.SubElement(nv, '{%s}cNvPr' % P); c.set('id', '9700'); c.set('name', 'sched-table')
    cg = ET.SubElement(nv, '{%s}cNvGraphicFramePr' % P)
    ET.SubElement(cg, '{%s}graphicFrameLocks' % A).set('noGrp', '1')
    ET.SubElement(nv, '{%s}nvPr' % P)
    xf = ET.SubElement(gf, '{%s}xfrm' % P)
    o = ET.SubElement(xf, '{%s}off' % A); o.set('x', str(x)); o.set('y', str(y))
    e = ET.SubElement(xf, '{%s}ext' % A); e.set('cx', str(cx)); e.set('cy', str(cy))
    gr = ET.SubElement(gf, '{%s}graphic' % A)
    gd = ET.SubElement(gr, '{%s}graphicData' % A); gd.set('uri', TBL_URI)
    tbl = ET.SubElement(gd, '{%s}tbl' % A)
    pr = ET.SubElement(tbl, '{%s}tblPr' % A); pr.set('firstRow', '1'); pr.set('bandRow', '1')
    ET.SubElement(pr, '{%s}tableStyleId' % A).text = '{5C22544A-7EE6-4342-B048-85BDC9FD1C3A}'
    grid = ET.SubElement(tbl, '{%s}tblGrid' % A)
    for w in (6.4, 6.0, 18.0):
        ET.SubElement(grid, '{%s}gridCol' % A).set('w', str(int(w * CM)))
    hdr, body = rows[0], rows[1:]
    rh = int(2.0 * CM)
    for ri, row in enumerate(rows):
        tr = ET.SubElement(tbl, '{%s}tr' % A)
        tr.set('h', str(rh if ri == 0 else int(1.8 * CM)))
        for ci, val in enumerate(row):
            tc = ET.SubElement(tr, '{%s}tc' % A)
            tb = ET.SubElement(tc, '{%s}txBody' % A)
            ET.SubElement(tb, '{%s}bodyPr' % A).set('anchor', 'ctr')
            ET.SubElement(tb, '{%s}lstStyle' % A)
            p = ET.SubElement(tb, '{%s}p' % A)
            pp = ET.SubElement(p, '{%s}pPr' % A)
            pp.set('algn', 'ctr' if (ri == 0 or ci < 2) else 'l')
            r = ET.SubElement(p, '{%s}r' % A)
            rp = ET.SubElement(r, '{%s}rPr' % A)
            rp.set('lang', 'zh-CN'); rp.set('sz', '1400')
            rp.set('b', '1' if ri == 0 else '0')
            sf = ET.SubElement(rp, '{%s}solidFill' % A)
            ET.SubElement(sf, '{%s}srgbClr' % A).set('val', 'FFFFFF' if ri == 0 else '1A2230')
            ET.SubElement(r, '{%s}t' % A).text = val
            tp = ET.SubElement(tc, '{%s}tcPr' % A)
            tp.set('marL', '72000'); tp.set('marR', '72000')
            tp.set('marT', '36000'); tp.set('marB', '36000')
            fill = ET.SubElement(tp, '{%s}solidFill' % A)
            ET.SubElement(fill, '{%s}srgbClr' % A).set(
                'val', '1E4FA8' if ri == 0 else ('F2F6FC' if ri % 2 else 'FFFFFF'))


def _pres_xml(zin):
    pres = zin.read('ppt/presentation.xml').decode('utf-8')
    lst = ''.join('<p:sldId id="%d" r:id="rId%d"/>' % (256 + i, 100 + i)
                  for i in range(1, 21))
    return re.sub(r'<p:sldIdLst>[\s\S]*?</p:sldIdLst>',
                  '<p:sldIdLst>' + lst + '</p:sldIdLst>', pres).encode('utf-8')


def _pres_rels(zin):
    rels = zin.read('ppt/_rels/presentation.xml.rels').decode('utf-8')
    rels = re.sub(r'<Relationship[^>]*Type="[^"]*/slide"[^>]*/>', '', rels)
    add = ''.join('<Relationship Id="rId%d" Type="%s/slide" Target="slides/slide%d.xml"/>'
                  % (100 + i, R, i) for i in range(1, 21))
    return rels.replace('</Relationships>', add + '</Relationships>').encode('utf-8')


def _ct_xml(zin):
    ct = zin.read('[Content_Types].xml').decode('utf-8')
    ct = re.sub(r'<Override PartName="/ppt/slides/slide\d+\.xml"[^>]*/>', '', ct)
    ct = re.sub(r'<Override PartName="/ppt/notesSlides/notesSlide\d+\.xml"[^>]*/>', '', ct)
    s = ('application/vnd.openxmlformats-officedocument.presentationml.slide+xml')
    n = ('application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml')
    add = ''.join('<Override PartName="/ppt/slides/slide%d.xml" ContentType="%s"/>' % (i, s)
                  for i in range(1, 21))
    add += ''.join('<Override PartName="/ppt/notesSlides/notesSlide%d.xml" ContentType="%s"/>' % (i, n)
                   for i in range(1, 21))
    return ct.replace('</Types>', add + '</Types>').encode('utf-8')


def _clean_docprop(xml, kind):
    if kind.endswith('core.xml'):
        xml = re.sub(r'<dc:creator>[^<]*</dc:creator>',
                     '<dc:creator>〔请填写姓名〕</dc:creator>', xml)
        xml = re.sub(r'<cp:lastModifiedBy>[^<]*</cp:lastModifiedBy>',
                     '<cp:lastModifiedBy>〔请填写姓名〕</cp:lastModifiedBy>', xml)
        xml = re.sub(r'<dc:title>[^<]*</dc:title>',
                     '<dc:title>面向 5G-TSN 混合流的虚拟队列引导强化学习调度研究</dc:title>', xml)
    else:
        # ⛔ 不要把 TitlesOfParts 留成空元素：app.xml 里它本应是 vt:vector，
        #    写成 <TitlesOfParts/> 属结构不合规 ⇒ 整段删除（该元素可选）。
        xml = re.sub(r'<TitlesOfParts>[\s\S]*?</TitlesOfParts>', '', xml)
        xml = re.sub(r'<TitlesOfParts/>', '', xml)
        xml = re.sub(r'<Company>[^<]*</Company>', '<Company/>', xml)
        xml = re.sub(r'<Slides>\d+</Slides>', '<Slides>20</Slides>', xml)
    return xml.encode('utf-8')


if __name__ == '__main__':
    build()
