from pathlib import Path
from zipfile import ZipFile
from lxml import etree
from pypdf import PdfReader

ROOT = Path(r'C:\Users\KPP\Desktop\复现\Uplink_5G_TSN')
SRC = ROOT / '开题汇报' / '6G_TSN迁移校订_20260929'
OUT = ROOT / '开题汇报' / '措辞复核定稿_20260929'
QA = ROOT / '.codex-doc-build'
W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'

for before, after in [
    ('开题报告_6G_TSN迁移校订.docx', '开题报告_措辞复核定稿.docx'),
    ('文献综述_6G_TSN迁移校订.docx', '文献综述_措辞复核定稿.docx'),
]:
    with ZipFile(SRC / before) as a, ZipFile(OUT / after) as b:
        assert a.testzip() is None and b.testzip() is None
        parts_changed = [name for name in a.namelist() if a.read(name) != b.read(name)]
        r1 = etree.fromstring(a.read('word/document.xml'))
        r2 = etree.fromstring(b.read('word/document.xml'))
        for r in (r1, r2):
            for t in r.iter(W + 't'):
                t.text = ''
        same_structure = etree.tostring(r1) == etree.tostring(r2)
        root = etree.fromstring(b.read('word/document.xml'))
        ns = {'w': W[1:-1]}
        line = [x.get(W + 'line') for x in root.xpath('.//w:pPr/w:spacing', namespaces=ns)]
        pages = PdfReader(QA / (after[:-5] + '_qa.pdf')).pages
        page_chars = [len(page.extract_text() or '') for page in pages]
        print(after)
        print(' changed ZIP parts:', parts_changed)
        print(' text-only OOXML change:', same_structure)
        print(' tables:', len(root.xpath('.//w:tbl', namespaces=ns)))
        print(' 1.5x paragraphs (line=360):', line.count('360'))
        print(' PDF pages:', len(pages), 'page character counts:', page_chars)
        assert parts_changed == ['word/document.xml']
        assert same_structure
        assert min(page_chars) > 100
