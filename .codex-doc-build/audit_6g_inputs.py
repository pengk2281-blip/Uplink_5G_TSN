from pathlib import Path
import sys
from zipfile import ZipFile
from lxml import etree
from docx import Document
import re

ROOT=Path(r'C:\Users\KPP\Desktop\复现\Uplink_5G_TSN')
SRC=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'开题汇报'/'创新点与格式统一定稿_20260929'
OUT=ROOT/'.codex-doc-build'/('audit_6g_new' if len(sys.argv)>1 else 'audit_6g')
OUT.mkdir(exist_ok=True)
W={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
A={'a':'http://schemas.openxmlformats.org/drawingml/2006/main'}
for name in (['开题报告_Rel20技术逻辑重审.docx','文献综述_Rel20技术逻辑重审.docx'] if len(sys.argv)>1 else ['开题报告_创新点与格式统一定稿.docx','文献综述_创新点与格式统一定稿.docx']):
    with ZipFile(SRC/name) as z: x=etree.fromstring(z.read('word/document.xml'))
    lines=[]
    for i,p in enumerate(x.xpath('.//w:p',namespaces=W)):
        t=''.join(p.xpath('.//w:t/text()',namespaces=W)).strip()
        if t: lines.append(f'{i:04d} {t}')
    (OUT/(name+'.txt')).write_text('\n'.join(lines),encoding='utf-8')
for name in (['开题报告PPT_Rel20技术逻辑重审.pptx'] if len(sys.argv)>1 else ['开题报告PPT_创新点与格式统一定稿.pptx']):
    with ZipFile(SRC/name) as z:
        lines=[]
        slides=sorted((n for n in z.namelist() if re.fullmatch(r'ppt/slides/slide\d+\.xml',n)),key=lambda n:int(re.search(r'\d+',n).group()))
        for slide in slides:
            x=etree.fromstring(z.read(slide))
            num=int(re.search(r'\d+',slide).group())
            for j,p in enumerate(x.xpath('.//a:p',namespaces=A)):
                t=''.join(p.xpath('.//a:t/text()',namespaces=A)).strip()
                if t: lines.append(f'{num:02d}.{j:03d} {t}')
    (OUT/(name+'.txt')).write_text('\n'.join(lines),encoding='utf-8')

protocols=Path(r'C:\Users\KPP\Desktop\3GPP协议')
for f in ([] if len(sys.argv)>1 else protocols.rglob('*.docx')):
    d=Document(f)
    lines=[]
    for p in d.paragraphs:
        t=p.text.strip()
        if t: lines.append(t)
    # Tables are important in technical reports.
    for table in d.tables:
        for row in table.rows:
            t=' | '.join(c.text.replace('\n','; ') for c in row.cells)
            if t.strip(' |'): lines.append(t)
    (OUT/(f.stem+'.txt')).write_text('\n'.join(lines),encoding='utf-8')
    print(f.name, len(lines), len('\n'.join(lines)))
print(OUT)
