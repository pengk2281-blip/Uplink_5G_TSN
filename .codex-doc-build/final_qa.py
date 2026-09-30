from pathlib import Path
from zipfile import ZipFile
from docx import Document
from pypdf import PdfReader
from lxml import etree
import re

root=Path(r'C:\Users\KPP\Desktop\复现\Uplink_5G_TSN\开题汇报\学校模板定稿')
names=['研究生开题报告_学校模板_双创新定稿','文献综述_学校模板_双创新定稿']
for name in names:
    d=Document(root/(name+'.docx'))
    content='\n'.join([p.text for p in d.paragraphs]+[c.text for t in d.tables for row in t.rows for c in row.cells])
    refs=set(map(int,re.findall(r'^\[(\d+)\] ',content,flags=re.M)))
    print(name,'pages',len(PdfReader(str(root/(name+'.pdf'))).pages),'references',len(refs),'range',min(refs),max(refs))
    print('placeholders', [x for x in ('×××','正式上交时请删除蓝色字体','正文部分（标题行') if x in content])
    assert refs==set(range(1,41))
    assert '×××' not in content
    assert '正式上交时请删除蓝色字体' not in content
    assert ZipFile(root/(name+'.docx')).testzip() is None
ppt=root/'彭坤鹏_开题报告PPT_双创新定稿.pptx'
with ZipFile(ppt) as z:
    assert z.testzip() is None
    slides=[n for n in z.namelist() if re.fullmatch(r'ppt/slides/slide\d+\.xml',n)]
    alltext='\n'.join(t for n in slides for t in etree.fromstring(z.read(n)).xpath('.//*[local-name()="t"]/text()'))
    print('ppt slides',len(slides),'two_innovations',alltext.count('两项拟创新'))
    assert len(slides)==25
    assert '三个递进的研究目标' not in alltext
    assert '2028.04' not in alltext
