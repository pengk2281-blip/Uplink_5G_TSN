# -*- coding: utf-8 -*-
"""按用户 7 条要求为模板版开题报告新增 7 页（克隆模板页保持版式），并重编页码。

新增页（插入位置 → 内容）：
  A 研究目标与要解决的问题（背景章开头，目标前置）      ← 克隆 P15（左右两栏文本块）
  B 研究主线：问题 → 创新点 → 解决                     ← 克隆 P11（标签 ＋ 三条）
  G 热点定位与聚焦                                     ← 克隆 P11
  C 技术路线总目标与为何能解决问题                     ← 克隆 P15
  D 内容一：思路、依据、怎么做与预期                   ← 克隆 P15
  E 内容二：机制、理论推导、上界与残余                 ← 克隆 P15
  F 可行性分析：理论可行性 ＋ 技术可行性               ← 克隆 P15
"""
import zipfile, os, re, shutil, copy
import xml.etree.ElementTree as ET

SRC = r'C:\Users\KPP\Desktop\开题\开题报告_模板版.pptx'
TMP = SRC + '.tmp'
A = 'http://schemas.openxmlformats.org/drawingml/2006/main'
P = 'http://schemas.openxmlformats.org/presentationml/2006/main'
PR = 'http://schemas.openxmlformats.org/package/2006/relationships'
R = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'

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
        np_ = copy.deepcopy(proto); first = None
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


# ── 新增页内容（left4/right3 对应克隆页的两个文本块；items3 对应三条）──
PLAN = [
 dict(part=101, src=15, after=3, header=' 01 研究背景', tag='目标前置',
      lab_left='研究目标与前提', lab_right='要解决的问题',
      left4=['研究目标：刻画 5G-TSN 上行端到端确定性在「决策点只能观测或推演本地量」形态下的可达水平与失效边界。',
             '前提一：引入免授权接入以避免为海量设备逐流配置资源，代价是网络侧不掌握每条流的资源与相位参数。',
             '前提二：端到端确定性由两段共同消耗——空口以子帧为调度步长，网关以循环排队的批次周期为粒度。',
             '错配：一次空口决策引发的网关排队后果要到数毫秒后才显现，即决策的观测窗口短于后果的时间尺度。'],
      right3=['Q1（主动）：如何把尚未发生的下游排队后果以确定性推演纳入决策？其成立与失效条件是什么？',
              'Q2（被动）：批次服务下以何顺序服务可使总损失最小？最优性与不可恢复残余如何刻画？',
              'Q3（收口）：两项机制如何衔接？信息代价逐级多少？适用边界能否写成可代入自测的形式？']),
 dict(part=102, src=11, after=101, header=' 01 研究背景', tag='研究主线',
      label='研究主线：问题 → 创新点 → 解决', items3=[
        '提出问题：免授权接入使网络侧不掌握流的周期与相位，而工业混合流又让空口决策看不见数毫秒后的网关排队后果。',
        '提出创新点：空口侧以影子队列确定性推演后果（内容一）；网关侧以时效感知批排序保底（内容二）；分层协同与适用边界（内容三）。',
        '如何解决：内容一让决策看见后果，内容二在后果发生后把损失压到最优，内容三给出衔接关系、信息代价与可代入边界。']),
 dict(part=103, src=11, after=11, header=' 02 研究现状', tag='热点定位',
      label='热点定位与聚焦声明', items3=[
        '当前热点：跨域确定性、免授权海量接入、学习型资源调度；本课题属于第一个，并与第三个直接相接。',
        '我的位置：决策所需信息量最低、时间视野跨帧——不增加信息交换，而扩大决策的时间视野；既有路径多以增加信息换确定性。',
        '聚焦声明：围绕一个主题（决策视野失配下的端到端确定性）展开三项内容；不做路由优化、不做真实试验床，相关工作作为支撑而非并列。']),
 dict(part=104, src=15, after=14, header=' 03 研究方案', tag='技术路线',
      lab_left='技术路线总目标', lab_right='为何能解决问题',
      left4=['总目标：把跨时间尺度时效后果引入空口决策，并给出端到端确定性的保底机制。',
             '交付形态：成对给出两项机制的成立条件与失效条件，而不是一个增益数字。',
             '一次扩展：工业周期＋事件混合流负载模型——它把场景摆正，是前提而非研究问题。',
             '三项内容：内容一推演机制（Q1）／内容二批排序（Q2）／内容三分层与适用边界（Q3）。'],
      right3=['原则：分层就地修复——失效发生在哪一时间尺度，就在该尺度的决策点上用它自身可得的量去修。',
              '理论支点：排队演化的确定性递推（推演可实现）；二分图最大权匹配（排序可达最优）；容量的对偶（残余可界定）。',
              '为何更优：既有路线需预先掌握全网信息或逐流相位参数；本路线只用本地量与部署期公开参数，且给出条件与界。']),
 dict(part=105, src=15, after=104, header=' 03 研究方案', tag='内容一详解',
      lab_left='内容一：思路与依据', lab_right='怎么做与预期结果',
      left4=['针对 Q1：决策以子帧为步长，而后果数毫秒后才显现，观测窗口短于后果的时间尺度。',
             '思路：不传输下游状态，而是在决策回路内把排队后果确定性地推演出来（虚拟网关影子队列）。',
             '依据：桥上真实入队可分解为「本决策点可重构的分量」与「不可核算的分量」，前者可在本地重建。',
             '为何成立：反射递推在零点单调且 1-Lipschitz，故推演不高估积压，偏差由不可核算累计到达界定。'],
      right3=['怎么做：形式化为部分可观测决策问题；定义推演输入、状态更新与一致性条件；折算为训练信号并改造训练回路。',
              '只改观测与训练信号，不改学习算法结构；推演只消费本地量与 C、W 两个部署期公开参数。',
              '预期结果：带成立与失效条件的跨时间尺度决策机制；不可核算份额趋近 1 时优点归零，即失效条件。']),
 dict(part=106, src=15, after=105, header=' 03 研究方案', tag='内容二详解',
      lab_left='内容二：机制与理论推导', lab_right='上界、残余与衔接',
      left4=['针对 Q2：批次服务下一批流同时到达会撑爆队列，以何顺序服务损失最小缺少最优性刻画。',
             '机制：以「有效到期时刻」（由鲜度窗口 W 与端到端截止期折算）作为批内排序键，在线排序。',
             '推导：把「每槽放行哪些流」写成二分图（流 × 时隙，权为时效损失），批内最优分配即最大权匹配。',
             '依据：由「按最早到期服务使总损失最小」的经典结论与指派问题算法，可证 f-EDF 在该模型下逐格最优。'],
      right3=['上界：对最大权匹配取对偶，得到与调度策略无关的容量上界（割／区间可行性条件）。',
              '残余分解：残余 ＝ 实际损失 − 最优损失，其中不可恢复的容量割部分由上界定性。',
              '衔接：该上界只在「推演可用」的前提下才可达 ⇒ 空口侧推演与网关侧最优性因果绑定，而非并列。']),
 dict(part=107, src=15, after=106, header=' 03 研究方案', tag='可行性两块',
      lab_left='理论可行性', lab_right='技术可行性',
      left4=['每一行都落到既有来源：推演的确定性递推；以虚拟量处理长期约束的既有范式；EDF 最优性；指派问题算法。',
             '同类先例支撑可行性：以虚拟量处理长期约束的网络优化范式，说明「用推演替代信息交换」原理上可成立。',
             '为何有理由更好：既有范式面向外生随机过程、且不在决策点本地完成；本方法给出成对条件与界。',
             '边界可代入自测：判据只含对方系统也具备的量，第三方代入即可自测，因此本项结论可被证伪。'],
      right3=['平台与参数集：对靶标方案的部分复现（空口竞争段 ＋ CQF 网关段），可复算、可配置相位与设备规模。',
              '训练框架可直接复用，只改观测与训练信号；网关侧为 O(n log n) 本地排序，不改变注入时刻与门控配置。',
              '工程量与对照：内容一约 120 次训练、内容二约 18 组对照；与「使用更多信息」的路线在同一实验条件下配对对比。']),
]
assert len(PLAN) == 7

# ── 读演示文稿结构 ──
pres = zin.read('ppt/presentation.xml').decode('utf-8')
pres_rels = zin.read('ppt/_rels/presentation.xml.rels').decode('utf-8')
rid2slide = dict(re.findall(r'Id="([^"]+)"[^>]*Target="slides/(slide\d+\.xml)"', pres_rels))
sldids = re.findall(r'<p:sldId id="(\d+)" r:id="(rId\d+)"/>', pres)
order = [rid2slide[rid] for _, rid in sldids]
print('  原顺序：%d 页' % len(order))

# 组装新顺序（锚点可为原页序号或新增页号 ⇒ 递归展开）
anchored = {}
for p in PLAN:
    anchored.setdefault(p['after'], []).append('slide%d.xml' % p['part'])


def emit(anchor, out):
    for nm in anchored.get(anchor, []):
        out.append(nm)
        emit(int(re.search(r'(\d+)', nm).group(1)), out)


final = []
for i, name in enumerate(order, start=1):
    final.append(name)
    emit(i, final)
inserted = set(nm for nm in final if int(re.search(r'(\d+)', nm).group(1)) > 100)
assert len(final) == 26 + 7, len(final)
newno = {name: k for k, name in enumerate(final, start=1)}
print('  新顺序：%d 页（新增 %s）' % (len(final), sorted(inserted)))

# ── 生成新页 ──
mod = {}
for p in PLAN:
    src_name = 'ppt/slides/slide%d.xml' % p['src']
    root = ET.fromstring(zin.read(src_name))
    sps = [sp for sp in root.iter('{%s}sp' % P) if sp.find('.//{%s}txBody' % P) is not None]
    body = [sp for sp in sps if sp.find('.//{%s}xfrm' % A) is not None]
    # 文本块按 x 坐标排序：左块、右块
    def xof(sp):
        off = sp.find('.//{%s}xfrm/{%s}off' % (A, A))
        return int(off.get('x')) if off is not None else 0
    if p['src'] == 15:
        blocks = sorted([sp for sp in body if sp.find('.//{%s}txBody/{%s}p/{%s}r' % (P, A, A)) is not None],
                        key=xof)
        # 取两个最长文本块（左/右），其余为标签
        cand = sorted(blocks, key=lambda sp: -len(''.join(t.text or '' for t in sp.iter('{%s}t' % A))))
        left, right = sorted(cand[:2], key=xof)
        set_paras(left.find('.//{%s}txBody' % P), p['left4'])
        set_paras(right.find('.//{%s}txBody' % P), p['right3'])
        labels = sorted([sp for sp in body if sp not in (left, right)], key=xof)
        if len(labels) >= 2:
            set_paras(labels[0].find('.//{%s}txBody' % P), [p['lab_left']])
            set_paras(labels[1].find('.//{%s}txBody' % P), [p['lab_right']])
    else:  # 源为 P11
        tgt = sorted([sp for sp in body if len(''.join(t.text or '' for t in sp.iter('{%s}t' % A))) > 8], key=xof)
        # P11 上：标签在 (3.5,9.3)，三条在 (14.4,*)
        lab = [sp for sp in body if abs(xof(sp) - int(3.5 * 360000)) < 50000]
        items = [sp for sp in body if abs(xof(sp) - int(14.4 * 360000)) < 50000]
        if lab:
            set_paras(lab[0].find('.//{%s}txBody' % P), [p['label']])
        for sp, txt in zip(items[:3], p['items3']):
            set_paras(sp.find('.//{%s}txBody' % P), [txt])
    # 章节头与页码
    for sp in sps:
        if sp.find('.//{%s}xfrm' % A) is None:      # 继承版式的占位：章节头/日期/页码
            pr = sp.find('.//{%s}txBody' % P)
            t = ''.join(e.text or '' for e in pr.iter('{%s}t' % A)).strip()
            if '研究' in t or '参考' in t:
                set_paras(pr, [p['header']])
            elif t.isdigit():
                set_paras(pr, [str(newno['slide%d.xml' % p['part']])])
    mod['ppt/slides/slide%d.xml' % p['part']] = ET.tostring(root, xml_declaration=True, encoding='UTF-8')
    # 复制源页的关系（媒体引用相对路径不变）
    src_rels = 'ppt/slides/_rels/slide%d.xml.rels' % p['src']
    mod['ppt/slides/_rels/slide%d.xml.rels' % p['part']] = zin.read(src_rels)

# ── 重编既有页页码 ──
for name in order:
    num = int(re.search(r'(\d+)', name).group(1))
    if num > 26:
        continue
    x = mod.get('ppt/slides/' + name, zin.read('ppt/slides/' + name))
    root = ET.fromstring(x)
    target = str(newno[name])
    done = False
    for t in root.iter('{%s}t' % A):
        if (t.text or '').strip() == str(num) and not done:
            t.text = target; done = True
    if done:
        mod['ppt/slides/' + name] = ET.tostring(root, xml_declaration=True, encoding='UTF-8')

# ── 包结构：内容类型、演示文稿关系、sldIdLst ──
ct = zin.read('[Content_Types].xml').decode('utf-8')
add_ct = ''.join('<Override PartName="/ppt/slides/slide%d.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>' % p['part'] for p in PLAN)
ct = ct.replace('</Types>', add_ct + '</Types>')
mod['[Content_Types].xml'] = ct.encode('utf-8')

pr_xml = zin.read('ppt/_rels/presentation.xml.rels').decode('utf-8')
add_rel = ''.join('<Relationship Id="rIdNew%d" Type="%s/slide" Target="slides/slide%d.xml"/>' % (p['part'], R, p['part']) for p in PLAN)
mod['ppt/_rels/presentation.xml.rels'] = pr_xml.replace('</Relationships>', add_rel + '</Relationships>').encode('utf-8')

name2rid = {v: k for k, v in rid2slide.items()}
parts = []
for name in final:
    if name.startswith('slide1') and int(re.search(r'(\d+)', name).group(1)) > 100:
        rid = 'rIdNew%d' % int(re.search(r'(\d+)', name).group(1))
    else:
        rid = name2rid[name]
    parts.append((rid, name))
lst = ''.join('<p:sldId id="%d" r:id="%s"/>' % (256 + i, rid) for i, (rid, _) in enumerate(parts, start=1))
pres = re.sub(r'<p:sldIdLst>[\s\S]*?</p:sldIdLst>', '<p:sldIdLst>' + lst + '</p:sldIdLst>', pres)
mod['ppt/presentation.xml'] = pres.encode('utf-8')

zout = zipfile.ZipFile(TMP, 'w', zipfile.ZIP_DEFLATED)
for item in zin.infolist():
    v = mod.get(item.filename, 'KEEP')
    if v is None:
        continue
    zout.writestr(item, zin.read(item.filename) if v == 'KEEP' else v)
for k, v in mod.items():
    if k not in zin.namelist() and v is not None:
        zout.writestr(k, v)
zout.close(); zin.close(); os.remove(SRC); shutil.move(TMP, SRC)
print('  ✓ 新增 %d 页并重编页码，总页数应为 %d' % (len(PLAN), len(final)))
