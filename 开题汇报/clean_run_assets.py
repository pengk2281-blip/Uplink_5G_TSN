# -*- coding: utf-8 -*-
"""清场 + 补图：
  ① 元数据：作者/最后修改者/标题，与应用层缓存标题（含师兄论文题目）一并改成本项目的；
  ② 媒体：删除师兄的图表（image8–14）与占位装饰照（image15.jpg）及其关系项；
  ③ 版式：删除因删图而遗留的空文本框（P16 五个、P17 一个）与 P17 上相互重叠的两个标注框；
  ④ 新增：P16/P17 各插入一张自有示意图（配色与模板一致，占用原图空出的位置）。
"""
import zipfile, os, re, shutil, struct
import xml.etree.ElementTree as ET

SRC = r'C:\Users\KPP\Desktop\开题\开题报告_模板版.pptx'
TMP = SRC + '.tmp'
FIG16 = r'C:\Users\KPP\Desktop\复现\Uplink_5G_TSN\.workbuddy\tmp\kt\ourfig\fig_p16.png'
FIG17 = r'C:\Users\KPP\Desktop\复现\Uplink_5G_TSN\.workbuddy\tmp\kt\ourfig\fig_p17.png'
NEWTITLE = '面向 5G-TSN 混合流的虚拟队列引导强化学习调度研究'
A = 'http://schemas.openxmlformats.org/drawingml/2006/main'
P = 'http://schemas.openxmlformats.org/presentationml/2006/main'
R = 'http://schemas.openxmlformats.org/officeDocument/2006/relationships'
DROP_MEDIA = {'image8.png', 'image9.png', 'image10.png', 'image11.png', 'image12.png',
              'image13.png', 'image14.png', 'image15.jpg'}
# 待删文本框（按 geometry 识别出的遗留空框/重叠框）
DROP_SHAPES = {16: [(3.3, 4.8), (0.9, 11.9), (3.8, 14.3)],  # 空框（含两两重复）
               17: [(1.4, 4.9), (1.8, 6.0), (16.9, 6.0)]}  # 空框 ＋ 两个与正文重叠的标注框

zin = zipfile.ZipFile(SRC)
for m in re.finditer(r'xmlns:([A-Za-z0-9_.\-]+)="([^"]+)"', zin.read('ppt/slides/slide1.xml').decode('utf-8', 'ignore')):
    try:
        ET.register_namespace(m.group(1), m.group(2))
    except ValueError:
        pass

modified = {}
log = {}

# ① 元数据
core = zin.read('docProps/core.xml').decode('utf-8')
core = re.sub(r'(<dc:creator>)[^<]*(</dc:creator>)', r'\1请填写姓名\2', core)
core = re.sub(r'(<cp:lastModifiedBy>)[^<]*(</cp:lastModifiedBy>)', r'\1请填写姓名\2', core)
core = re.sub(r'(<dc:title>)[^<]*(</dc:title>)', r'\1' + NEWTITLE + r'\2', core)
modified['docProps/core.xml'] = core.encode('utf-8')
app = zin.read('docProps/app.xml').decode('utf-8')
n_old = app.count('基于负载均衡的时间敏感网络在线调度技术研究')
app = app.replace('基于负载均衡的时间敏感网络在线调度技术研究', NEWTITLE)
modified['docProps/app.xml'] = app.encode('utf-8')
log['app_cache_title'] = n_old

# ② 删除媒体 + 关系项
for name in DROP_MEDIA:
    key = 'ppt/media/' + name
    if key in zin.namelist():
        modified[key] = None
        log.setdefault('media_dropped', []).append(name)
for n in (16, 17, 19):
    rp = 'ppt/slides/_rels/slide%d.xml.rels' % n
    s = zin.read(rp).decode('utf-8')
    kept = []
    for rel in re.findall(r'<Relationship[^>]*/>', s):
        t = re.search(r'Target="\.\./media/([^"]+)"', rel)
        if t and t.group(1) in DROP_MEDIA:
            continue
        kept.append(rel)
    s2 = re.sub(r'<Relationships[^>]*>[\s\S]*</Relationships>',
                lambda m: m.group(0)[:m.group(0).index('>') + 1] + ''.join(kept) + '</Relationships>', s)
    modified[rp] = s2.encode('utf-8')

# ③ 删遗留形状  ④ 插图
def insert_pic(spTree, rid, x_emu, y_emu, cx_emu, cy_emu, sid, name):
    pic = ET.SubElement(spTree, '{%s}pic' % P)
    nv = ET.SubElement(pic, '{%s}nvPicPr' % P)
    cNvPr = ET.SubElement(nv, '{%s}cNvPr' % P)
    cNvPr.set('id', str(sid)); cNvPr.set('name', name)
    cNvPicPr = ET.SubElement(nv, '{%s}cNvPicPr' % P)
    ET.SubElement(cNvPicPr, '{%s}picLocks' % A).set('noChangeAspect', '1')
    ET.SubElement(nv, '{%s}nvPr' % P)
    bf = ET.SubElement(pic, '{%s}blipFill' % P)
    blip = ET.SubElement(bf, '{%s}blip' % A); blip.set('{%s}embed' % R, rid)
    st = ET.SubElement(bf, '{%s}stretch' % A); ET.SubElement(st, '{%s}fillRect' % A)
    spPr = ET.SubElement(pic, '{%s}spPr' % P)
    xf = ET.SubElement(spPr, '{%s}xfrm' % A)
    off = ET.SubElement(xf, '{%s}off' % A); off.set('x', str(x_emu)); off.set('y', str(y_emu))
    ext = ET.SubElement(xf, '{%s}ext' % A); ext.set('cx', str(cx_emu)); ext.set('cy', str(cy_emu))
    ET.SubElement(spPr, '{%s}prstGeom' % A).set('prst', 'rect')

CM = 360000
for n, plan in ((16, (FIG16, 17.7, 9.4, 16.9, 4.4, 9901, 'our-fig16')),
                (17, (FIG17, 19.5, 5.6, 13.2, 11.0, 9902, 'our-fig17'))):
    sname = 'ppt/slides/slide%d.xml' % n
    root = ET.fromstring(zin.read(sname))
    spTree = root.find('.//{%s}cSld/{%s}spTree' % (P, P))
    # 删形状：按 off 坐标匹配
    dropped = []
    for sp in list(spTree.findall('{%s}sp' % P)):
        xf = sp.find('.//{%s}xfrm' % A)
        if xf is None:
            continue
        off = xf.find('{%s}off' % A)
        if off is None:
            continue
        key = (round(int(off.get('x')) / 100000, 1), round(int(off.get('y')) / 100000, 1))
        for (px, py) in DROP_SHAPES[n]:
            if abs(key[0] - round(px * 10, 1)) <= 1 and abs(key[1] - round(py * 10, 1)) <= 1:
                spTree.remove(sp); dropped.append(key); break
    log.setdefault('shapes_dropped', {})[n] = len(dropped)
    # 插图 + 关系
    fn, x, y, w, h, sid, nm = plan
    rid = 'rIdFig%d' % n
    insert_pic(spTree, rid, int(x * CM), int(y * CM), int(w * CM), int(h * CM), sid, nm)
    modified[sname] = ET.tostring(root, xml_declaration=True, encoding='UTF-8')
    rp = 'ppt/slides/_rels/slide%d.xml.rels' % n
    raw = modified.get(rp)
    if raw is None:
        raw = zin.read(rp)
    cur = raw.decode('utf-8') if isinstance(raw, bytes) else raw
    add = '<Relationship Id="%s" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="../media/our_fig%d.png"/>' % (rid, n)
    cur = cur.replace('</Relationships>', add + '</Relationships>')
    modified[rp] = cur.encode('utf-8')
    # 媒体文件
    with open(fn, 'rb') as f:
        modified['ppt/media/our_fig%d.png' % n] = f.read()

zout = zipfile.ZipFile(TMP, 'w', zipfile.ZIP_DEFLATED)
for item in zin.infolist():
    if modified.get(item.filename, 'KEEP') is None:
        continue
    zout.writestr(item, modified.get(item.filename) or zin.read(item.filename))
for k, v in modified.items():
    if k not in zin.namelist() and v is not None:
        zout.writestr(k, v)
zout.close(); zin.close()
os.remove(SRC); shutil.move(TMP, SRC)
print('  ① app.xml 缓存标题替换：%d 处；② 删媒体：%s' % (log.get('app_cache_title', 0), log.get('media_dropped')))
print('  ③ 删遗留形状：%s' % log.get('shapes_dropped'))
print('  ④ 已插入自有图：P16 fig_p16.png、P17 fig_p17.png')
