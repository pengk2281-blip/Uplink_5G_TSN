from __future__ import annotations

import hashlib
from pathlib import Path
from zipfile import ZipFile

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(r'C:\Users\KPP\Desktop\复现\Uplink_5G_TSN')
TEMPLATE = Path(r'C:\Users\KPP\Desktop\1710105829_2026427163724_研究生学位（毕业）论文文献综述2026.4.13.docx')
SOURCE = ROOT / '开题汇报' / '重新整理定稿_20260928' / '文献综述_重新整理定稿.docx'
OUT = ROOT / '开题汇报' / '重新整理定稿_20260928' / '文献综述_学校模板格式修订.docx'
TEMP = ROOT / '.codex-doc-build' / 'template_restore' / 'working.docx'
EXPECTED_SHA = 'e4b9343c0dac372c3944f53e50b9b7ae5c6ddd0e626c509f8fd0fdb1af8f30dd'

assert hashlib.sha256(TEMPLATE.read_bytes()).hexdigest() == EXPECTED_SHA
src = Document(SOURCE)
doc = Document(TEMPLATE)
assert src.paragraphs[60].text == '六、总结与展望'
assert src.paragraphs[64].text == '参考文献'
refs = [p.text for p in src.paragraphs[65:] if p.text.strip()]
assert len(refs) == 42 and refs[0].startswith('[1]') and refs[-1].startswith('[42]')

def format_run(run, size, bold=False):
    run.font.name = '宋体'
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = RGBColor(0, 0, 0)
    rpr = run._element.get_or_add_rPr()
    rf = rpr.rFonts
    if rf is None:
        rf = OxmlElement('w:rFonts')
        rpr.insert(0, rf)
    for key in ('eastAsia', 'ascii', 'hAnsi', 'cs'):
        rf.set(qn(f'w:{key}'), '宋体')

def add_r(p, text, size=12, bold=False):
    r = p.add_run(text)
    format_run(r, size, bold)
    return r

def fill_cover(idx, value):
    p = doc.paragraphs[idx]
    # 模板末尾是带下划线的可填写槽；保留标签和段落定位。
    r = p.runs[-1]
    assert r.underline is True
    r.text = value + ' ' * max(1, 20 - len(value) * 2)
    format_run(r, 14)
    r.underline = True

for idx, value in {
    8: '彭坤鹏', 9: '陆以勤', 10: '202521012763',
    11: '电子与信息学院', 12: '电子信息（专业学位）',
}.items():
    fill_cover(idx, value)

p = doc.paragraphs[20]
p.runs[5].text = '九'
for r in p.runs:
    format_run(r, 14)

# 模板第36段及之后为彩色示例，保留第三节布局与最后的节属性。
body = doc._element.body
start = list(body).index(doc.paragraphs[36]._element)
for el in list(body)[start:]:
    if el.tag != qn('w:sectPr'):
        body.remove(el)

title = src.paragraphs[36].text
author = src.paragraphs[37].text
abstract = src.paragraphs[38].text.removeprefix('摘要：')
keywords = src.paragraphs[39].text.removeprefix('关键词：')
assert len(abstract) < 500
assert keywords.count('；') == 4

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.line_spacing = 2.0
p.paragraph_format.space_after = Pt(0)
p.paragraph_format.keep_with_next = True
add_r(p, title, 18, True)

p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.line_spacing = 2.0
p.paragraph_format.space_after = Pt(0)
p.paragraph_format.keep_with_next = True
add_r(p, author, 14, True)

p = doc.add_paragraph()
p.paragraph_format.line_spacing = 1.5
p.paragraph_format.space_after = Pt(2)
p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
add_r(p, '摘要：', 12, True)
add_r(p, abstract, 12)

p = doc.add_paragraph()
p.paragraph_format.line_spacing = 1.5
p.paragraph_format.space_after = Pt(10)
p.paragraph_format.keep_with_next = True
add_r(p, '关键词：', 12, True)
add_r(p, keywords, 12)

def add_heading(text):
    p = doc.add_paragraph(style='Normal (Web)')
    p.paragraph_format.first_line_indent = Pt(0)
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(7)
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.keep_with_next = True
    add_r(p, text, 12, True)
    return p

def add_body(text):
    p = doc.add_paragraph(style='Normal (Web)')
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent = Pt(24)
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.widow_control = True
    add_r(p, text, 12)
    return p

def add_table():
    data = [[c.text for c in row.cells] for row in src.tables[0].rows]
    tab = doc.add_table(rows=len(data), cols=len(data[0]))
    tab.autofit = False
    widths = [Cm(x) for x in (2.2, 4.2, 3.1, 6.0)]
    for rowno, row in enumerate(tab.rows):
        for colno, cell in enumerate(row.cells):
            cell.width = widths[colno]
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if colno in (0, 2) else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.line_spacing = 1.2
            p.paragraph_format.space_after = Pt(0)
            add_r(p, data[rowno][colno], 10.5, rowno == 0)
        row._tr.get_or_add_trPr()
    tblpr = tab._tbl.tblPr
    borders = OxmlElement('w:tblBorders')
    for side in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        edge = OxmlElement(f'w:{side}')
        edge.set(qn('w:val'), 'single')
        edge.set(qn('w:sz'), '4')
        edge.set(qn('w:color'), '999999')
        borders.append(edge)
    tblpr.append(borders)

for old in src.paragraphs[40:64]:
    text = old.text.strip()
    if not text:
        continue
    if text.startswith('表1'):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(5)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True
        add_r(p, text, 10.5)
        add_table()
        continue
    if text[0] in '一二三四五六' and text[1:2] == '、':
        add_heading(text)
    else:
        add_body(text)

add_heading('参考文献')
for line in refs:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.left_indent = Pt(21)
    p.paragraph_format.first_line_indent = Pt(-21)
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_after = Pt(1)
    p.paragraph_format.widow_control = True
    add_r(p, line, 10.5)

TEMP.parent.mkdir(parents=True, exist_ok=True)
doc.save(TEMP)

# 保留模板的全部其他包部件，只替换包含填充内容的document.xml。
with ZipFile(TEMP) as w:
    changed_xml = w.read('word/document.xml')
with ZipFile(TEMPLATE) as origin, ZipFile(OUT, 'w') as final:
    for info in origin.infolist():
        payload = changed_xml if info.filename == 'word/document.xml' else origin.read(info.filename)
        final.writestr(info, payload)

with ZipFile(TEMPLATE) as original, ZipFile(OUT) as final:
    assert original.namelist() == final.namelist()
    assert all(original.read(name) == final.read(name) for name in original.namelist() if name != 'word/document.xml')

test = Document(OUT)
assert len(test.sections) == 3
assert test.paragraphs[36].text == title
assert any(p.text == '六、总结与展望' for p in test.paragraphs)
assert len([p for p in test.paragraphs if p.text.startswith('[')]) == 42
assert '文献综述题目' not in '\n'.join(p.text for p in test.paragraphs)
print(OUT)
