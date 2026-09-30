from zipfile import ZipFile
from lxml import etree
from pathlib import Path
import re

p = Path(r'C:\Users\KPP\Desktop\复现\Uplink_5G_TSN\开题汇报\开题\彭坤鹏_开题报告_双创新版_20260928.pptx')
z = ZipFile(p)
ns = {'a':'http://schemas.openxmlformats.org/drawingml/2006/main'}
fs = sorted((x for x in z.namelist() if re.fullmatch(r'ppt/slides/slide\d+\.xml', x)),
            key=lambda s:int(re.search(r'slide(\d+)',s).group(1)))
with (Path(__file__).parent/'ppt_text.txt').open('w',encoding='utf-8') as out:
    for f in fs:
        i = int(re.search(r'slide(\d+)',f).group(1))
        root=etree.fromstring(z.read(f))
        ss=[v for v in root.xpath('.//a:t/text()',namespaces=ns) if v.strip()]
        out.write(f'--- SLIDE {i} ---\n')
        for j,s in enumerate(ss): out.write(f'{j:02d}: {s}\n')
