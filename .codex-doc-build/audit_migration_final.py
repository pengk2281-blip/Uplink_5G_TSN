from pathlib import Path
from zipfile import ZipFile
from lxml import etree
import re

ROOT=Path(r'C:\Users\KPP\Desktop\复现\Uplink_5G_TSN')
SRC=ROOT/'开题汇报'/'6G_TSN迁移校订_20260929'
OUT=ROOT/'.codex-doc-build'/'audit_migration_final'
OUT.mkdir(exist_ok=True)
W={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
A={'a':'http://schemas.openxmlformats.org/drawingml/2006/main'}
for name in ['开题报告_6G_TSN迁移校订.docx','文献综述_6G_TSN迁移校订.docx']:
    with ZipFile(SRC/name) as z: x=etree.fromstring(z.read('word/document.xml'))
    lines=[]
    for i,p in enumerate(x.xpath('.//w:p',namespaces=W)):
        t=''.join(p.xpath('.//w:t/text()',namespaces=W)).strip()
        if t: lines.append(f'{i:04d} {t}')
    (OUT/(name+'.txt')).write_text('\n'.join(lines),encoding='utf-8')
name='开题报告PPT_6G_TSN迁移校订.pptx'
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
print(OUT)
