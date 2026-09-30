from __future__ import annotations

import re
from copy import deepcopy
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT = Path(r'C:\Users\KPP\Desktop\复现\Uplink_5G_TSN')
BUILD = ROOT / '.codex-doc-build'
OUT = ROOT / '开题汇报' / '重新整理定稿_20260928_研究条件修订3'
OUT.mkdir(parents=True, exist_ok=True)
REPORT_REF = Path(r'C:\Users\KPP\Desktop\开题报告.docx')
REVIEW_REF = Path(r'C:\Users\KPP\Desktop\文献综述.docx')
OLD_REFS = (ROOT / '开题汇报' / '学校模板定稿' / '开题报告_学校模板版_双创新_内容.md').read_text(encoding='utf-8').split('## 参考文献',1)[1]
REFS = [x.strip() for x in OLD_REFS.splitlines() if re.match(r'^\[\d+\]',x.strip())]
REFS += [
    '[41] 管婉青, 刘诺言, 李卫, 等. 面向工业时敏业务的5G TSN融合网络切片资源调度[J]. 电信科学, 2024, 40(3): 53-63. DOI: 10.11959/j.issn.1000-0801.2024073.',
    '[42] 王颖, 庄智涵, 喻鹏, 等. 基于时间感知和循环排队转发的TSN联合路由和混合流量调度算法[J]. 通信学报, 2025, 46(4): 108-120. DOI: 10.11959/j.issn.1000-436x.2025073.',
]
assert len(REFS)==42

def font(run, size=12, bold=False, name='宋体'):
    run.font.name=name
    run.font.size=Pt(size)
    run.font.bold=bold
    rpr=run._element.get_or_add_rPr()
    fonts=rpr.rFonts
    if fonts is None:
        fonts=OxmlElement('w:rFonts')
        rpr.insert(0,fonts)
    fonts.set(qn('w:eastAsia'),name)
    fonts.set(qn('w:ascii'),'Times New Roman')
    fonts.set(qn('w:hAnsi'),'Times New Roman')

def text_in_par(p, value, size=12, bold=False):
    p.clear()
    font(p.add_run(value),size,bold)

def replace_cell(c, value, size=12, bold=False):
    for p in list(c.paragraphs)[1:]:
        p._element.getparent().remove(p._element)
    p=c.paragraphs[0]
    text_in_par(p,value,size,bold)
    return p

def add_line(container, line, *, review=False):
    p=container.add_paragraph()
    fmt=p.paragraph_format
    fmt.widow_control=True
    fmt.line_spacing=1.5 if review else Pt(18)
    if line.startswith('#### '):
        text_in_par(p,line[5:],12,True)
        fmt.space_before=Pt(7)
        fmt.space_after=Pt(3)
        fmt.keep_with_next=True
        p.style='Heading 3'
    elif line.startswith('### '):
        text_in_par(p,line[4:],12,True)
        fmt.space_before=Pt(9)
        fmt.space_after=Pt(4)
        fmt.keep_with_next=True
        p.style='Heading 2'
    elif line.startswith('## '):
        text_in_par(p,line[3:],12,True)
        fmt.space_before=Pt(13)
        fmt.space_after=Pt(5)
        fmt.keep_with_next=True
        p.style='Heading 1'
    elif re.match(r'^\[\d+\]',line):
        text_in_par(p,line,10.5 if review else 9.5)
        fmt.left_indent=Pt(21)
        fmt.first_line_indent=Pt(-21)
        fmt.space_after=Pt(1)
        fmt.line_spacing=1.15
    else:
        text_in_par(p,line,10.5 if not review else 12)
        fmt.first_line_indent=Pt(24)
        fmt.space_after=Pt(3 if review else 1)
        p.alignment=WD_ALIGN_PARAGRAPH.JUSTIFY
    return p

def append_markdown(container, raw, *, review=False):
    for line in raw.splitlines():
        line=line.strip()
        if not line or line.startswith('<!--'):
            continue
        add_line(container,line,review=review)

def body_chunk(source, start, end):
    return source.split(start,1)[1].split(end,1)[0].strip()

def set_cell_head(cell, title, content):
    replace_cell(cell,title,12,True)
    append_markdown(cell,content)

def tune_styles(doc):
    for style_name in ['Heading 1','Heading 2','Heading 3']:
        try:
            st=doc.styles[style_name]
        except KeyError:
            st=doc.styles.add_style(style_name, 1)
            st.base_style=doc.styles['Normal']
        st.font.name='宋体'
        st.font.color.rgb=None
        st.font.size=Pt(12)
        st.font.bold=True
        st._element.get_or_add_rPr().rFonts.set(qn('w:eastAsia'),'宋体')
    doc.styles['Normal'].font.name='宋体'

def insert_toc(after_para, title='目录'):
    title_p=after_para.insert_paragraph_before(title)
    title_p.style='Heading 1'
    title_p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    title_p.paragraph_format.space_before=Pt(8)
    title_p.paragraph_format.space_after=Pt(8)
    toc_p=after_para.insert_paragraph_before()
    toc_p.paragraph_format.space_after=Pt(8)
    begin=OxmlElement('w:fldChar');begin.set(qn('w:fldCharType'),'begin')
    instr=OxmlElement('w:instrText');instr.set(qn('xml:space'),'preserve');instr.text=' TOC \\o "1-2" \\h \\z \\u '
    sep=OxmlElement('w:fldChar');sep.set(qn('w:fldCharType'),'separate')
    txt=OxmlElement('w:t');txt.text='目录将在打开文档时更新'
    end=OxmlElement('w:fldChar');end.set(qn('w:fldCharType'),'end')
    for child in [begin,instr,sep,txt,end]:
        run=OxmlElement('w:r');run.append(child);toc_p._p.append(run)

report_md=(BUILD/'new_report.md').read_text(encoding='utf-8')
review_md=(BUILD/'new_review.md').read_text(encoding='utf-8')
report=Document(REPORT_REF)
tune_styles(report)
title='面向5G-TSN混合时效流的报文级虚拟队列引导强化学习调度研究'
eng='Packet-Level Virtual Queue Guided Reinforcement Learning for Mixed Time-Critical Flow Scheduling in 5G-TSN Networks'
for i,val in {9:'学位（毕业）论文题目：'+title,14:'研 究 生：        彭坤鹏',15:'指导教师：        陆以勤',16:'学    号：        202521012763',17:'院（系）：        电子与信息学院',18:'专    业：        电子信息（专业学位）',26:'二〇二六年九月'}.items():
    text_in_par(report.paragraphs[i],val,14 if i in (9,14,15,16,17,18) else 12)
replace_cell(report.tables[0].cell(0,2),title,12)
replace_cell(report.tables[0].cell(1,2),eng,11)
abstract=body_chunk(report_md,'## 摘要','**关键词：**')
replace_cell(report.tables[0].cell(3,2),abstract,12)
replace_cell(report.tables[0].cell(4,2),'5G-TSN  混合时效流  免授权上行  报文级虚拟队列  强化学习  截止期调度',11)
replace_cell(report.tables[0].cell(5,2),'5G-TSN / Mixed time-critical traffic / Grant-free uplink / Packet-level virtual queue / Reinforcement learning / Deadline scheduling',10.5)
cell1=body_chunk(report_md,'<!-- CELL1 -->','<!-- REFERENCES -->')
cell2=body_chunk(report_md,'<!-- CELL2 -->','<!-- CELL3 -->')
cell3=report_md.split('<!-- CELL3 -->',1)[1].strip()
for ix,body in [(1,cell1),(2,cell2),(3,cell3)]:
    cell=report.tables[ix].cell(1,0)
    replace_cell(cell,'',12)
    append_markdown(cell,body)
for ref in REFS:
    add_line(report.tables[1].cell(1,0),ref)
schedule=[
    ('2026.09—2026.10','核对近邻论文、统一时间线及信息集；确定混合流和服务参数','开题与模型说明'),
    ('2026.11—2026.12','构建报文级影子状态；完成无背景流的对齐和最小反例','状态核验'),
    ('2027.01—2027.03','评估未知入队、容量与转送失配下的校准和判别能力','边界分析'),
    ('2027.04—2027.06','设计可靠性映射及辅助反馈，完成同族训练与消融','方法初稿'),
    ('2027.07—2027.09','完成多种子、分负载和混合比例的端到端实验','实验分析'),
    ('2027.10—2027.12','核查外部基线，完成离线可达值与失期归因','论文初稿'),
    ('2028.01—2028.03','修改论文、补充必要实验并进行预答辩','论文定稿'),
    ('2028.04—2028.05','完成学位论文审阅和答辩准备','答辩材料'),
]
for ri,row in enumerate(schedule,2):
    for j,val in enumerate(row):replace_cell(report.tables[4].cell(ri,j),val,10.5)
# 清除参考文档中的非本课题人员名单，保留学校审核表格。
for row in report.tables[6].rows[2:]:
    for c in row.cells[2:]:
        if c.text.strip():replace_cell(c,'',10.5)
# 保留签名栏、保密审批栏的学校格式与空白。
report_path=OUT/'开题报告_重新整理定稿.docx'
report.save(report_path)

review=Document(REVIEW_REF)
tune_styles(review)
for i,val in {8:'研 究 生：        彭坤鹏',9:'指导教师：        陆以勤',10:'学    号：        202521012763',11:'院（系）：        电子与信息学院',12:'专    业：        电子信息（专业学位）',20:'二〇二六年九月'}.items():
    text_in_par(review.paragraphs[i],val,14 if i<20 else 12)
body=review._element.body
marker=review.paragraphs[36]._element
children=list(body)
start=children.index(marker)
for element in children[start:]:
    if element.tag!=qn('w:sectPr'):
        body.remove(element)
review.add_paragraph('5G-TSN混合时效流跨域调度研究进展').alignment=WD_ALIGN_PARAGRAPH.CENTER
titlep=review.paragraphs[-1]
try:
    titlep.style='Title'
except KeyError:
    pass
text_in_par(titlep,'5G-TSN混合时效流跨域调度研究进展',18,True)
titlep.paragraph_format.space_after=Pt(10)
author=review.add_paragraph('彭坤鹏')
author.alignment=WD_ALIGN_PARAGRAPH.CENTER
font(author.runs[0],12)
abstract=body_chunk(review_md,'## 摘要','**关键词：**')
p=review.add_paragraph()
text_in_par(p,'摘要：'+abstract,12)
p.paragraph_format.first_line_indent=Pt(24)
p.paragraph_format.line_spacing=1.5
p=review.add_paragraph()
text_in_par(p,'关键词：5G-TSN；混合时效流；跨域调度；虚拟队列；强化学习',12)
p.paragraph_format.space_after=Pt(10)
review_body=body_chunk(review_md,'## 一 引言与比较维度','## 参考文献')
review_body='## 一 引言与比较维度\n'+review_body
for part in re.split(r'(<!-- COMPARE_TABLE -->)',review_body):
    if part.strip()=='<!-- COMPARE_TABLE -->':
        cap=review.add_paragraph('表1  与本课题最接近方法的决策条件比较')
        cap.alignment=WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.keep_with_next=True
        font(cap.runs[0],10.5)
        table=review.add_table(rows=1,cols=4)
        table.style='Table Grid'
        data=[
            ['研究','关键状态','主要动作','与本文的边界'],
            ['FDRS[10]','链路×未来槽CQF占用矩阵','注入时移','已有队列推演和RL；需验证报文期限增量'],
            ['DecAge[8]','虚拟CQF及对偶状态','配置授权偏移','已有虚拟推演；需区分影子状态与约束债务'],
            ['联合流调度[11]','AoS与业务认知信息','MCG资源配置','已有CMA-PPO；需检验可靠性反馈独立作用'],
            ['本课题（拟）','报文可服务区间及预测可靠性','MCG资源配置','局部信息条件下的失期判别和反馈校准'],
        ]
        for i,row in enumerate(data):
            cells=table.rows[0].cells if i==0 else table.add_row().cells
            for j,v in enumerate(row):
                c=cells[j];c.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
                text_in_par(c.paragraphs[0],v,9.5,i==0)
                c.paragraphs[0].paragraph_format.line_spacing=1.1
                c.paragraphs[0].paragraph_format.space_after=Pt(1)
        continue
    append_markdown(review,part,review=True)
add_line(review,'## 参考文献',review=True)
for ref in REFS:add_line(review,ref,review=True)
review_path=OUT/'文献综述_重新整理定稿.docx'
review.save(review_path)
print('saved',report_path,review_path,'refs',len(REFS))
