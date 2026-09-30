from __future__ import annotations

import re
import sys
import zipfile
from collections import Counter
from pathlib import Path
from lxml import etree

W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
A = 'http://schemas.openxmlformats.org/drawingml/2006/main'
P = 'http://schemas.openxmlformats.org/presentationml/2006/main'


def show_doc(path: Path) -> None:
    with zipfile.ZipFile(path) as z:
        xml = etree.fromstring(z.read('word/document.xml'))
        pars = []
        for p in xml.xpath('.//w:p', namespaces={'w': W}):
            t = ''.join(p.xpath('.//w:t/text()', namespaces={'w': W}))
            if t.strip():
                pars.append(t)
        print(f'DOC {path.name} paragraphs={len(pars)}')
        for i, t in enumerate(pars):
            if '--full' in sys.argv and (path.name.startswith('开题报告') and (i < 54 or 79 <= i <= 145) or path.name.startswith('文献综述') and i < 64):
                print(f'{i:04d} {t}')
            elif '--full' not in sys.argv and re.search(r'5G|6G|R16|R20|Rel-?16|Rel-?20|创新|研究目标|课题名称|虚拟队列', t, re.I):
                print(f'{i:04d} {t[:450]}')


def show_ppt(path: Path) -> None:
    with zipfile.ZipFile(path) as z:
        slides = sorted((n for n in z.namelist() if re.fullmatch(r'ppt/slides/slide\d+\.xml', n)), key=lambda n: int(re.search(r'(\d+)\.xml', n).group(1)))
        print(f'PPT {path.name} slides={len(slides)}')
        for sl in slides:
            root = etree.fromstring(z.read(sl))
            texts = root.xpath('.//a:t/text()', namespaces={'a': A})
            full = ' | '.join(texts)
            num = re.search(r'(\d+)\.xml', sl).group(1)
            print(f'SLIDE {num}: {full[:1000]}')


for arg in (a for a in sys.argv[1:] if a != '--full'):
    path = Path(arg)
    if path.suffix.lower() == '.docx':
        show_doc(path)
    else:
        show_ppt(path)
