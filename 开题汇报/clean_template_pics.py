# -*- coding: utf-8 -*-
"""清理模板版开题报告里的“他人图片”：只保留模板共用装饰图（image5.png）。

背景：模板 P16（公式截图）与 P17（伪代码/流程图截图）里的图片属他人内容，
      且不随文字替换而消失（它们以 p:pic 或形状 a:blipFill 的形式存在）。
处置：删除所有引用“非共用图”的图片元素——p:pic 整体删除；形状填充则只删 blipFill。
保留：image5.png（多页共用的装饰图）、P5 的标准 TSN 门控框图、P19 的装饰照片。
"""
import zipfile, os, re, shutil
import xml.etree.ElementTree as ET

SRC = r'C:/Users/KPP/Desktop/开题/开题报告_模板版.pptx'
TMP = SRC + '.tmp'
A = 'http://schemas.openxmlformats.org/drawingml/2006/main'
P = 'http://schemas.openxmlformats.org/presentationml/2006/main'
R = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
KEEP = {'image5.png'}

zin = zipfile.ZipFile(SRC)
for m in re.finditer(r'xmlns:([A-Za-z0-9_.\-]+)="([^"]+)"', zin.read('ppt/slides/slide1.xml').decode('utf-8', 'ignore')):
    try:
        ET.register_namespace(m.group(1), m.group(2))
    except ValueError:
        pass

modified, report = {}, {}
for n in (16, 17):
    sname = 'ppt/slides/slide%d.xml' % n
    idmap = dict(re.findall(r'Id="([^"]+)"[^>]*Target="\.\./media/([^"]+)"',
                            zin.read('ppt/slides/_rels/slide%d.xml.rels' % n).decode('utf-8')))
    root = ET.fromstring(zin.read(sname))
    removed = []
    for pic in list(root.iter('{%s}pic' % P)):
        bl = pic.find('.//{%s}blip' % A)
        if bl is None:
            continue
        tgt = idmap.get(bl.get('{%s}embed' % R), '')
        if tgt and tgt not in KEEP:
            for par in root.iter():
                if pic in list(par):
                    par.remove(pic); removed.append(tgt); break
    for bf in list(root.iter('{%s}blipFill' % A)):
        bl = bf.find('.//{%s}blip' % A)
        if bl is None:
            continue
        tgt = idmap.get(bl.get('{%s}embed' % R), '')
        if tgt and tgt not in KEEP:
            for par in root.iter():
                if bf in list(par):
                    par.remove(bf); removed.append(tgt + '(fill)'); break
    modified[sname] = ET.tostring(root, xml_declaration=True, encoding='UTF-8')
    report[n] = removed

zout = zipfile.ZipFile(TMP, 'w', zipfile.ZIP_DEFLATED)
for item in zin.infolist():
    zout.writestr(item, modified.get(item.filename, zin.read(item.filename)))
zout.close(); zin.close()
os.remove(SRC); shutil.move(TMP, SRC)
print('  已清理：', report)
