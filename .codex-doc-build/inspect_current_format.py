from pathlib import Path
from docx import Document
from docx.shared import Pt
import sys

def val(v):
    return None if v is None else round(v.pt, 2)

for arg in sys.argv[1:]:
    d=Document(arg)
    print('\nDOC', Path(arg).name, 'sections', len(d.sections), 'paragraphs', len(d.paragraphs), 'tables', len(d.tables))
    for i,s in enumerate(d.sections):
        print('sect', i, 'page', val(s.page_width),val(s.page_height),'margins',val(s.top_margin),val(s.bottom_margin),val(s.left_margin),val(s.right_margin),'headerfooter',val(s.header_distance),val(s.footer_distance))
    print('Normal style',d.styles['Normal'].font.name,val(d.styles['Normal'].font.size),'line',d.styles['Normal'].paragraph_format.line_spacing,'first',val(d.styles['Normal'].paragraph_format.first_line_indent))
    for i,p in enumerate(d.paragraphs):
        t=p.text.strip()
        if not t: continue
        if i<22 or any(x in t for x in ('创新','研究意义','研究背景','研究现状','技术路线','总结与展望','参考文献')):
            f=p.paragraph_format
            runs=[(r.text[:20],r.font.name,val(r.font.size),r.bold) for r in p.runs[:3]]
            print('P',i,repr(t[:72]),'style',p.style.name,'align',p.alignment,'line',f.line_spacing,'first',val(f.first_line_indent),'before/after',val(f.space_before),val(f.space_after),'runs',runs)
