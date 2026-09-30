from pathlib import Path
from zipfile import ZipFile
from lxml import etree
import shutil

ROOT = Path(r"C:\Users\KPP\Desktop\复现\Uplink_5G_TSN")
SOURCE = ROOT / "开题汇报" / "R20迁移定稿_20260929"
OUT = ROOT / "开题汇报" / "创新点与格式统一定稿_20260929"
OUT.mkdir(exist_ok=True)

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
A = "http://schemas.openxmlformats.org/drawingml/2006/main"


def paragraphs(root, namespace):
    tag = "w" if namespace == W else "a"
    ns = {tag: namespace}
    return [p for p in root.xpath(f".//{tag}:p", namespaces=ns)
            if "".join(p.xpath(f".//{tag}:t/text()", namespaces=ns)).strip()]


def get_text(p, namespace):
    tag = "w" if namespace == W else "a"
    return "".join(p.xpath(f".//{tag}:t/text()", namespaces={tag: namespace}))


def set_text(p, namespace, value):
    tag = "w" if namespace == W else "a"
    nodes = p.xpath(f".//{tag}:t", namespaces={tag: namespace})
    assert nodes, value
    nodes[0].text = value
    for node in nodes[1:]:
        node.text = ""


def edit_text(p, namespace, old, new):
    current = get_text(p, namespace)
    assert old in current, (old, current)
    set_text(p, namespace, current.replace(old, new, 1))


def rewrite_zip(source, dest, changes):
    with ZipFile(source) as zin, ZipFile(dest, "w") as zout:
        for item in zin.infolist():
            data = changes.get(item.filename, zin.read(item.filename))
            zout.writestr(item, data)


def docx_edit(source, dest, kind):
    with ZipFile(source) as z:
        root = etree.fromstring(z.read("word/document.xml"))
    ps = paragraphs(root, W)
    if kind == "report":
        edit_text(ps[20], W, "并设计依据预测可靠性调节的强化学习辅助反馈", "并设计虚拟队列引导的强化学习调度方法，以预测可靠性调节辅助反馈")
        edit_text(ps[44], W, "因此，本课题不能以“RL 结合队列”作为方法创新。拟考察的差异在于：", "因此，仅以“RL 结合队列”概括本课题的方法增量并不充分。拟考察的差异在于：")
        edit_text(ps[46], W, "能否利用这一信息调节训练反馈", "能否将影子风险纳入策略状态，并利用可靠性信息调节训练反馈")
        edit_text(ps[103], W, "局部报文风险表征—可靠性调节辅助反馈—端到端归因验证", "报文级局部失期表征—虚拟队列引导的强化学习调度—端到端归因验证")
        edit_text(ps[106], W, "第三项内容是预测可靠性调节的辅助学习。", "第三项内容是虚拟队列引导的强化学习调度。报文级影子风险摘要拟纳入策略状态。")
        set_text(ps[142], W, "3、可行性与拟形成的创新")
        set_text(ps[144], W,
                 "第一项拟创新为报文级局部失期表征。针对基站无法实时读取TSN网关队列的条件，拟依据已确认报文的释放槽、最后可服务槽和应用截止期构建局部影子状态；在相同信息条件下检验其相较FDRS队列矩阵和AoS摘要的失期判别增量，并分析未知入队与服务失配时的适用边界。")
        set_text(ps[145], W,
                 "第二项拟创新为虚拟队列引导的强化学习调度。在上述状态基础上，拟将影子风险摘要纳入空口策略状态，并依据事先校准的预测可靠性调节解码确认后结算的辅助反馈；通过同族消融检验其相较无下游状态、固定权重及队列惩罚对端到端按期交付的独立收益。")
        edit_text(ps[146], W, "影子状态构建及校准—可靠性调节反馈—同族消融", "影子状态构建及校准—虚拟队列引导的强化学习调度—同族消融")
        edit_text(ps[183], W, "设计依据预测可靠性调节的强化学习辅助反馈", "设计虚拟队列引导的强化学习调度方法，以预测可靠性调节辅助反馈")
        # The uploaded school template uses a bold label and plain title on the cover.
        for p in ps:
            if get_text(p, W).startswith("学位（毕业）论文题目："):
                run = p.xpath(".//w:r", namespaces={"w": W})[0]
                rpr = run.find(f"{{{W}}}rPr")
                if rpr is None:
                    rpr = etree.Element(f"{{{W}}}rPr")
                    run.insert(0, rpr)
                b = rpr.find(f"{{{W}}}b")
                if b is None:
                    b = etree.SubElement(rpr, f"{{{W}}}b")
                b.set(f"{{{W}}}val", "1")
                break
        else:
            raise AssertionError("report cover label missing")
    else:
        edit_text(ps[8], W, "二〇二六年四月", "二〇二六年九月")
        edit_text(ps[17], W, "以及这种局部预测的可靠性变化如何影响学习反馈", "以及如何将局部影子风险纳入强化学习调度，并按预测可靠性调节辅助反馈")
        edit_text(ps[30], W,
                  "因此，“有一个虚拟队列并将它交给RL”既未改变问题结构，也不能与FDRS清楚区分。",
                  "因此，若仅将虚拟队列作为RL的附加状态，而不改变报文风险的表征与反馈方式，就难以与FDRS清楚区分。")
        edit_text(ps[32], W,
                  "新增贡献必须来自对下游报文服务机会的更细表示，或预测不可靠时的学习反馈机制，而不能仅来自换用另一个策略网络。",
                  "拟研究的增量须分别体现为下游报文服务机会的更细表示，以及预测不可靠时对策略状态和学习反馈的调节机制，而不能仅来自换用另一个策略网络。")
        edit_text(ps[60], W,
                  "固定权重惩罚会不会将误差传递给RL决策，能否通过事先校准的可靠性调节予以缓解",
                  "将影子风险纳入RL状态并使用固定权重惩罚会不会传递预测误差，能否通过事先校准的可靠性调节辅助反馈予以缓解")
        set_text(ps[62], W,
                 "由此，本课题拟从报文级局部失期表征与虚拟队列引导的强化学习调度两个层面继续研究：前者考察报文服务窗口能否增加局部失期判别力，后者考察将影子风险纳入策略状态并按预测可靠性调节辅助反馈后，能否形成独立的端到端收益。离线可达值、失期原因分解及敏感性分析主要承担机制解释和适用边界判定；只有形成可证明的新界或阈值时，才适合提升为独立分析创新。")
        # Keep the final comparison row on one page in the school template.
        for tc in root.xpath(".//w:tc", namespaces={"w": W}):
            cell_text = "".join(tc.xpath(".//w:t/text()", namespaces={"w": W}))
            compact = {
                "本课题（拟）": "本课题",
                "报文可服务区间及预测可靠性": "报文期限、可靠性",
                "局部信息条件下的失期判别和反馈校准": "失期判别与反馈调节",
            }.get(cell_text)
            if compact:
                set_text(tc, W, compact)
    data = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)
    rewrite_zip(source, dest, {"word/document.xml": data})


def pptx_edit(source, dest):
    updates = {
        11: {6: "检验虚拟队列引导的RL相对无下游状态和固定反馈的独立收益；"},
        12: {4: "将影子风险纳入策略状态，按预测可靠性调节确认后辅助反馈。",
             5: "虚拟队列引导RL"},
        13: {3: "决策输入：先前已确认的解码记录、空口统计、影子风险摘要及已知服务参数；"},
        16: {3: "① 报文级局部失期表征：拟构建含报文服务窗口的影子状态，对照FDRS、AoS检验信息增量。",
             4: "② 虚拟队列引导的强化学习调度：拟将影子风险纳入策略状态，按预测可靠性调节辅助反馈。",
             8: "两项拟创新"},
        18: {13: "虚拟队列引导RL、同族消融与多工况实验"},
    }
    changes = {}
    with ZipFile(source) as z:
        for slide, texts in updates.items():
            name = f"ppt/slides/slide{slide}.xml"
            root = etree.fromstring(z.read(name))
            ps = paragraphs(root, A)
            for idx, value in texts.items():
                set_text(ps[idx], A, value)
            changes[name] = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)
    rewrite_zip(source, dest, changes)


report = "开题报告_6G-TSN_Rel20研究背景.docx"
review = "文献综述_6G-TSN_Rel20研究背景.docx"
ppt = "开题报告PPT_6G-TSN_Rel20研究背景.pptx"
docx_edit(SOURCE / report, OUT / "开题报告_创新点与格式统一定稿.docx", "report")
docx_edit(SOURCE / review, OUT / "文献综述_创新点与格式统一定稿.docx", "review")
pptx_edit(SOURCE / ppt, OUT / "开题报告PPT_创新点与格式统一定稿.pptx")
print(OUT)
