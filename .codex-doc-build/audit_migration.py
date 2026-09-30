from __future__ import annotations

import re
import zipfile
from pathlib import Path
from lxml import etree
from pypdf import PdfReader

root = Path(__file__).resolve().parents[1]
base = root / '开题汇报'
out = base / 'R20迁移定稿_20260929'
pairs = [
    (base / '开题报告彭坤鹏.docx', out / '开题报告_6G-TSN_Rel20研究背景.docx'),
    (base / '文献综述彭坤鹏.docx', out / '文献综述_6G-TSN_Rel20研究背景.docx'),
    (base / '最终交付' / '彭坤鹏_开题报告PPT_双创新定稿.pptx', out / '开题报告PPT_6G-TSN_Rel20研究背景.pptx'),
]
w = {'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
a = {'a':'http://schemas.openxmlformats.org/drawingml/2006/main'}
titles = []
for src, dst in pairs:
    with zipfile.ZipFile(src) as s, zipfile.ZipFile(dst) as d:
        assert d.testzip() is None
        changed = [n for n in s.namelist() if s.read(n) != d.read(n)]
        print(dst.name, 'changed OOXML parts:', changed)
        if dst.suffix == '.docx':
            assert changed == ['word/document.xml'], changed
            x = etree.fromstring(d.read('word/document.xml'))
            ps = [''.join(p.xpath('.//w:t/text()', namespaces=w)) for p in x.xpath('.//w:p',namespaces=w)]
            ps = [p for p in ps if p.strip()]
            nums = sorted(set(int(m.group(1)) for p in ps for m in [re.match(r'^\[(\d+)\]',p)] if m))
            assert nums == list(range(1,45)), (nums[:5], nums[-5:])
            print('  reference entries:', len(nums), 'body 5G mentions:', sum('5G' in p for p in ps if not p.startswith('[')))
            title = ps[13] if '开题报告_' in dst.name else ps[15]
        else:
            assert set(changed) == {'ppt/slides/slide1.xml','ppt/slides/slide4.xml','ppt/slides/slide5.xml','ppt/slides/slide13.xml','ppt/slides/slide18.xml','ppt/slides/slide24.xml','ppt/notesSlides/notesSlide5.xml'}, changed
            slide_names = [n for n in d.namelist() if re.fullmatch(r'ppt/slides/slide\d+\.xml',n)]
            assert len(slide_names) == 25
            x = etree.fromstring(d.read('ppt/slides/slide1.xml'))
            title = ''.join(x.xpath('.//a:t/text()',namespaces=a)).split('汇报人')[0]
        normalized = re.sub(r'\s+','',title)
        titles.append(normalized)
        print('  title:', normalized)
assert len(set(titles)) == 1, titles
for name in ['migrated_ppt_preview.pdf','开题报告_6G-TSN_Rel20研究背景.pdf','文献综述_6G-TSN_Rel20研究背景.pdf']:
    pdf = root / '.codex-doc-build' / name
    print(name, 'pages', len(PdfReader(pdf).pages))
print('PASS')
