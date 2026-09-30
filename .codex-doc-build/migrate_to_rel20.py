from __future__ import annotations

import copy
import re
import zipfile
from pathlib import Path
from lxml import etree

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / '开题汇报' / 'R20迁移定稿_20260929'
OUT.mkdir(parents=True, exist_ok=True)
W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
A = 'http://schemas.openxmlformats.org/drawingml/2006/main'


def text_nodes(p, tag):
    return p.xpath(f'.//x:{tag}', namespaces={'x': W if tag == 't' and p.tag.startswith('{'+W+'}') else A})


def words(p, ns):
    return p.xpath('.//x:t', namespaces={'x': ns})


def full(p, ns):
    return ''.join(t.text or '' for t in words(p, ns))


def set_full(p, ns, value):
    ts = words(p, ns)
    assert ts
    ts[0].text = value
    if value[:1].isspace() or value[-1:].isspace():
        ts[0].set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
    for t in ts[1:]:
        t.text = ''


def replace(p, ns, old, new):
    ts = words(p, ns)
    source = ''.join(t.text or '' for t in ts)
    assert source.count(old) == 1, (old, source[:160])
    start = source.index(old)
    end = start + len(old)
    offsets = []
    offset = 0
    for t in ts:
        n = len(t.text or '')
        offsets.append((offset, offset + n))
        offset += n
    first = next(i for i, (_, hi) in enumerate(offsets) if hi > start)
    last = next(i for i, (_, hi) in enumerate(offsets) if hi >= end)
    if first == last:
        lo, _ = offsets[first]
        s = ts[first].text or ''
        ts[first].text = s[:start - lo] + new + s[end - lo:]
    else:
        lo, _ = offsets[first]
        _, hi = offsets[last]
        ts[first].text = (ts[first].text or '')[:start - lo] + new
        for i in range(first + 1, last):
            ts[i].text = ''
        ts[last].text = (ts[last].text or '')[end - offsets[last][0]:]
    assert full(p, ns) == source.replace(old, new, 1)


def doc_paras(root):
    return [p for p in root.xpath('.//w:p', namespaces={'w': W}) if full(p, W).strip()]


def write_zip(src, dst, replacements):
    with zipfile.ZipFile(src, 'r') as zin, zipfile.ZipFile(dst, 'w') as zout:
        for entry in zin.infolist():
            data = replacements.get(entry.filename)
            if data is None:
                data = zin.read(entry.filename)
            zout.writestr(entry, data)


NEW_REFS = [
    '[43] 3GPP. TR 38.914 V20.0.0: Study on 6G Scenarios and Requirements (Release 20)[R]. 2026.',
    '[44] 3GPP. TR 38.760-1: Study on 6G Radio RAN1 Aspects (Release 20, draft)[R]. 2026.',
]


def patch_report():
    src = ROOT / '开题汇报' / '开题报告彭坤鹏.docx'
    dst = OUT / '开题报告_6G-TSN_Rel20研究背景.docx'
    with zipfile.ZipFile(src) as z:
        root = etree.fromstring(z.read('word/document.xml'))
    ps = doc_paras(root)
    for i in (1, 15, 23, 25):
        replace(ps[i], W, '5G', '6G')
    set_full(ps[13], W, '面向6G-TSN混合流的虚拟队列引导强化学习调度研究')
    edits = {
        20: [
            ('共享 5G 免授权上行接入时', '在面向6G演进的共享免授权上行研究模型中'),
            ('现有研究已采用基站侧队列推演与学习反馈', '3GPP Rel-20仍处于6G无线研究阶段，本文的共享接入方式属于系统级研究假设。现有研究已采用基站侧队列推演与学习反馈'),
        ],
        33: [('二者经由 5G 上行进入 TSN 后', '二者经由面向6G演进的共享上行进入 TSN 后')],
        34: [('5G-TSN 融合架构为无线与有线网络的互联提供了基础。', '5G-TSN 融合架构为无线与有线网络的互联提供了基础。3GPP Rel-20正在开展6G无线研究；本文以已有5G-TSN跨域时序模型为参照，讨论面向6G-TSN演进的系统级调度问题，而不将现有桥接机制视为已定型的6G规范[43,44]。')],
        36: [('5G 免授权上行', '面向6G演进的共享免授权上行')],
        83: [
            ('单小区5G上行', '面向6G演进的单小区共享上行'),
            ('研究限定在周期流和事件流共享接入的场景', '研究限定在周期流和事件流共享接入的场景；无线资源配置沿用可比的MCG抽象，未冻结的Rel-20参数列为研究假设'),
        ],
        86: [('无线策略的动作拟采用与联合流调度可比较的MCG资源配置', '无线策略的动作拟沿用与联合流调度可比较的MCG资源配置抽象，不将其视为已冻结的6G接入规范')],
        96: [('单小区 5G 免授权上行', '面向6G演进的单小区共享免授权上行')],
        132: [('已围绕5G-TSN融合网络、免授权上行接入', '已围绕5G-TSN融合网络、Rel-20 6G无线研究、免授权上行接入')],
        134: [('目前已完成5G-TSN融合网络、免授权上行接入', '目前已完成5G-TSN融合网络、Rel-20 6G无线研究、免授权上行接入')],
        136: [('公开文献、相关标准和已验证的仿真设置', '公开文献、Rel-20研究报告和已验证的仿真设置')],
    }
    for i, changes in edits.items():
        for old, new in changes:
            replace(ps[i], W, old, new)

    # The source report cites [25]–[42] but omits them from its bibliography.
    # Copy the exact entries from the companion review before adding Rel-20 sources.
    review = ROOT / '开题汇报' / '文献综述彭坤鹏.docx'
    with zipfile.ZipFile(review) as z:
        review_root = etree.fromstring(z.read('word/document.xml'))
    review_ps = doc_paras(review_root)
    ref_texts = [full(p, W) for p in review_ps if re.match(r'^\[(?:2[5-9]|3\d|4[0-2])\]', full(p, W))]
    assert len(ref_texts) == 18
    anchor = ps[77]
    assert full(anchor, W).startswith('[24]')
    for ref in ref_texts + NEW_REFS:
        para = copy.deepcopy(anchor)
        set_full(para, W, ref)
        anchor.addnext(para)
        anchor = para
    data = etree.tostring(root, encoding='UTF-8', xml_declaration=True, standalone=True)
    write_zip(src, dst, {'word/document.xml': data})
    return dst


def patch_review():
    src = ROOT / '开题汇报' / '文献综述彭坤鹏.docx'
    dst = OUT / '文献综述_6G-TSN_Rel20研究背景.docx'
    with zipfile.ZipFile(src) as z:
        root = etree.fromstring(z.read('word/document.xml'))
    ps = doc_paras(root)
    set_full(ps[15], W, '面向6G-TSN混合流的虚拟队列引导强化学习调度研究')
    edits = {
        17: [
            ('5G与时间敏感网络（TSN）融合后', '面向6G演进的无线接入与时间敏感网络（TSN）结合时'),
        ],
        18: [('5G-TSN', '6G-TSN')],
        20: [
            ('TSN通过同步、整形与调度约束以太网中的转发时刻，5G则扩大工业终端的接入范围。', 'TSN通过同步、整形与调度约束以太网中的转发时刻。现有5G-TSN研究已将无线接入纳入工业确定性通信；3GPP Rel-20的6G无线研究为这些跨域时序关系提供了进一步研究的背景[43,44]。'),
            ('两者串联时', '无线与TSN串联时'),
        ],
        23: [('5G作为逻辑TSN桥的协议接口、时间同步和管理模型已在Sasiain等与Zanbouri等的综述中系统总结[2,3]。', '5G作为逻辑TSN桥的协议接口、时间同步和管理模型已在Sasiain等与Zanbouri等的综述中系统总结[2,3]。Rel-20的6G无线报告仍属研究文本，现有5G-TSN桥接模型可作参照，却不能直接作为已定型的6G-TSN接口[43,44]。')],
        27: [('对5G-TSN而言', '对面向6G演进的TSN跨域调度而言')],
        62: [('两篇文档由此统一围绕', '本课题由此围绕')],
    }
    for i, changes in edits.items():
        for old, new in changes:
            replace(ps[i], W, old, new)
    anchor = ps[105]
    assert full(anchor, W).startswith('[42]')
    for ref in NEW_REFS:
        para = copy.deepcopy(anchor)
        set_full(para, W, ref)
        anchor.addnext(para)
        anchor = para
    data = etree.tostring(root, encoding='UTF-8', xml_declaration=True, standalone=True)
    write_zip(src, dst, {'word/document.xml': data})
    return dst


def patch_ppt():
    src = ROOT / '开题汇报' / '最终交付' / '彭坤鹏_开题报告PPT_双创新定稿.pptx'
    dst = OUT / '开题报告PPT_6G-TSN_Rel20研究背景.pptx'
    changes = {
        1: [('面向 5G-TSN 混合流的', '面向6G-TSN混合流的')],
        4: [
            ('5G 接入改变 TSN 网关的到达时刻', '6G演进场景下的跨域到达时序'),
            ('5G 上行的竞争与时延波动', '共享上行的竞争与时延波动'),
            ('研究终点：端到端按期交付率。无线成功解码只是其中一个环节，尚需计入网关排队和转发。', 'Rel-20仍处6G无线研究阶段。研究终点为端到端按期交付率，须计入无线接入与网关转发。'),
        ],
        5: [('共享 5G 免授权上行资源', '共享免授权上行资源（研究假设）')],
        13: [('配置各竞争组 CTU 数量', '按MCG抽象配置各组共享资源单元数')],
        18: [('已梳理 5G-TSN 与混合流调度的主要研究路线', '已梳理5G-TSN及Rel-20研究资料')],
        24: [],
    }
    replacement_xml = {}
    with zipfile.ZipFile(src) as z:
        for slide_num, pairs in changes.items():
            name = f'ppt/slides/slide{slide_num}.xml'
            root = etree.fromstring(z.read(name))
            paras = root.xpath('.//a:p', namespaces={'a': A})
            for old, new in pairs:
                matches = [p for p in paras if old in full(p, A)]
                assert len(matches) == 1, (slide_num, old, len(matches))
                replace(matches[0], A, old, new)
            if slide_num == 24:
                anchor = next(p for p in paras if full(p, A).startswith('[33]'))
                for ref in (
                    '[43] 3GPP TR 38.914 V20.0.0. Study on 6G Scenarios and Requirements, 2026.',
                    '[44] 3GPP TR 38.760-1. Study on 6G Radio RAN1 Aspects, Rel-20 draft, 2026.',
                ):
                    para = copy.deepcopy(anchor)
                    set_full(para, A, ref)
                    anchor.addnext(para)
                    anchor = para
            replacement_xml[name] = etree.tostring(root, encoding='UTF-8', xml_declaration=True, standalone=True)
        note_name = 'ppt/notesSlides/notesSlide5.xml'
        note_root = etree.fromstring(z.read(note_name))
        note_paras = note_root.xpath('.//a:p', namespaces={'a': A})
        note = next(p for p in note_paras if '3GPP R16 网络' in full(p, A))
        replace(note, A, '本文研究场景为模型设定，不将无运行期信令概括为所有 3GPP R16 网络的固有限制。', '本文研究场景为模型设定，运行期不读取网关队列不应被概括为3GPP Rel-20 6G无线研究框架的固有限制。')
        replacement_xml[note_name] = etree.tostring(note_root, encoding='UTF-8', xml_declaration=True, standalone=True)
    write_zip(src, dst, replacement_xml)
    return dst


if __name__ == '__main__':
    for f in (patch_report(), patch_review(), patch_ppt()):
        print(f)
