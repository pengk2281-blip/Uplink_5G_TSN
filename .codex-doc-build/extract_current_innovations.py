from pathlib import Path
from zipfile import ZipFile
from lxml import etree
import sys,re

W='http://schemas.openxmlformats.org/wordprocessingml/2006/main'
A='http://schemas.openxmlformats.org/drawingml/2006/main'

def pars(x,ns,ptag):
    out=[]
    for p in x.xpath(f'.//q:{ptag}',namespaces={'q':ns}):
        t=''.join(p.xpath('.//q:t/text()',namespaces={'q':ns}))
        if t.strip():out.append(t)
    return out

for f in sys.argv[1:]:
    print('\nFILE',Path(f).name)
    with ZipFile(f) as z:
        if f.endswith('.docx'):
            ps=pars(etree.fromstring(z.read('word/document.xml')),W,'p')
            for i,t in enumerate(ps):
                if i>40 and not t.startswith('[') and re.search('创新|影子状态|可靠性调节|虚拟队列引导|研究贡献|分析性工作|研究切入点',t):
                    print(i,t)
        else:
            for sn in [9,11,12,13,14,16,18]:
                ps=pars(etree.fromstring(z.read(f'ppt/slides/slide{sn}.xml')),A,'p')
                print('SLIDE',sn)
                for i,t in enumerate(ps):print(i,t)
