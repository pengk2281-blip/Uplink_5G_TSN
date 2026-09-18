# -*- coding: utf-8 -*-
"""顺序修正 + 去重 + 补内容三页（34 页）。幂等：每次从 SRC 读、写回 SRC。"""
import zipfile, os, re, shutil, copy
import xml.etree.ElementTree as ET
SRC=r'C:/Users/KPP/Desktop/开题/开题报告_模板版.pptx'; TMP=SRC+'.tmp'
A='http://schemas.openxmlformats.org/drawingml/2006/main'
P='http://schemas.openxmlformats.org/presentationml/2006/main'
R='http://schemas.openxmlformats.org/officeDocument/2006/relationships'
zin=zipfile.ZipFile(SRC)
for m in re.finditer(r'xmlns:([A-Za-z0-9_.\-]+)="([^"]+)"', zin.read('ppt/slides/slide1.xml').decode('utf-8','ignore')):
    try: ET.register_namespace(m.group(1), m.group(2))
    except ValueError: pass

def set_paras(txBody, texts):
    paras=txBody.findall('{%s}p'%A)
    if not paras: return
    proto=copy.deepcopy(paras[0])
    for pa in paras: txBody.remove(pa)
    for t in texts:
        np_=copy.deepcopy(proto); first=None
        for ch in list(np_):
            if ch.tag=='{%s}r'%A:
                if first is None:
                    first=ch; ts=ch.findall('{%s}t'%A)
                    for ex in ts[1:]: ch.remove(ex)
                    if ts: ts[0].text=t
                    else: ET.SubElement(ch,'{%s}t'%A).text=t
                else: np_.remove(ch)
            elif ch.tag in ('{%s}br'%A,'{%s}fld'%A): np_.remove(ch)
        if first is None:
            r=ET.SubElement(np_,'{%s}r'%A); ET.SubElement(r,'{%s}t'%A).text=t
        txBody.append(np_)

def read(key):
    v = mod.get(key)
    return zin.read(key) if v is None else v

mod={}
names=set(zin.namelist())

# ① 新增 slide108（内容三，克隆 slide15）
if 'ppt/slides/slide108.xml' not in names:
    root=ET.fromstring(zin.read('ppt/slides/slide15.xml'))
    sps=[sp for sp in root.iter('{%s}sp'%P) if sp.find('.//{%s}txBody'%P) is not None]
    body=[sp for sp in sps if sp.find('.//{%s}xfrm'%A) is not None]
    def xof(sp):
        off=sp.find('.//{%s}xfrm/{%s}off'%(A,A)); return int(off.get('x')) if off is not None else 0
    cand=sorted(body,key=lambda sp:-len(''.join(t.text or '' for t in sp.iter('{%s}t'%A))))
    left,right=sorted(cand[:2],key=xof)
    set_paras(left.find('.//{%s}txBody'%P),[
     '针对 Q3：两项机制如何衔接、代价多少、边界在哪，三者此前都没有被刻画。',
     '思路：以因子化对照检验衔接，以信息量为轴做逐级对照，把边界写成只含系统参数的判据。',
     '依据：两项机制在同一实验条件下的交互项可被推导成恒等式（等于空口侧重塑到达所引起的排序损失变化）。',
     '因此它是可检验的：若实测交互项为正，说明空口侧重塑反而加重了排序损失，机制前提被否证。'])
    set_paras(right.find('.//{%s}txBody'%P),[
     '怎么做：推导交互项恒等式并给出可证伪的符号预测；对照四档信息形态的代价；给出可代入的边界判据。',
     '预期结果：一套可代入自测的适用边界 ＋ 一条信息代价阶梯；边界只含对方系统也具备的量。',
     '若符号预测被证伪，按预注册如实报告，并把结论降级为「工况域内的适用声明」。'])
    labels=sorted([sp for sp in body if sp not in (left,right)],key=xof)
    if len(labels)>=2:
        set_paras(labels[0].find('.//{%s}txBody'%P),['内容三：分层与代价'])
        set_paras(labels[1].find('.//{%s}txBody'%P),['适用边界与预期结果'])
    for sp in sps:
        if sp.find('.//{%s}xfrm'%A) is None:
            pr=sp.find('.//{%s}txBody'%P)
            t=''.join(e.text or '' for e in pr.iter('{%s}t'%A)).strip()
            if '研究' in t or '参考' in t: set_paras(pr,[' 03 研究方案'])
            elif t.isdigit(): set_paras(pr,['21'])
    mod['ppt/slides/slide108.xml']=ET.tostring(root,xml_declaration=True,encoding='UTF-8')
    mod['ppt/slides/_rels/slide108.xml.rels']=zin.read('ppt/slides/_rels/slide15.xml.rels')
    print('  ✓ 新增 slide108（内容三）')

# ② slide101/102 章节头 → 03 研究方案
for part in (101,102):
    root=ET.fromstring(read('ppt/slides/slide%d.xml'%part))
    for sp in root.iter('{%s}sp'%P):
        if sp.find('.//{%s}xfrm'%A) is None:
            pr=sp.find('.//{%s}txBody'%P)
            t=''.join(e.text or '' for e in pr.iter('{%s}t'%A)).strip()
            if t.startswith('0'): set_paras(pr,[' 03 研究方案'])
    mod['ppt/slides/slide%d.xml'%part]=ET.tostring(root,xml_declaration=True,encoding='UTF-8')
print('  ✓ slide101/102 章节头 → 03 研究方案')

# ③ slide13 研究目标块 → 五条判据
root=ET.fromstring(read('ppt/slides/slide13.xml'))
for sp in root.iter('{%s}sp'%P):
    pr=sp.find('.//{%s}txBody'%P)
    if pr is None: continue
    t=''.join(e.text or '' for e in pr.iter('{%s}t'%A)).strip()
    if t.startswith('刻画 5G-TSN 上行端到端确定性'):
        set_paras(pr,['目标的可核验形式：S1 保证可陈述；S2 边界可代入自测；S3 信息代价逐级对照；S4 指明不可恢复残余并给上界；S5 范围自限。'])
        print('  ✓ P13 研究目标块 → 五条判据')
mod['ppt/slides/slide13.xml']=ET.tostring(root,xml_declaration=True,encoding='UTF-8')

# ④ slide15 左块 → 与既有路线的代价对照
root=ET.fromstring(read('ppt/slides/slide15.xml'))
for sp in root.iter('{%s}sp'%P):
    pr=sp.find('.//{%s}txBody'%P)
    if pr is None: continue
    t=''.join(e.text or '' for e in pr.iter('{%s}t'%A)).strip()
    if t.startswith('理论：排队演化') or t.startswith('每一行都落到既有来源'):
        set_paras(pr,['与既有路线的代价对照：逐流配置授权需每条流的资源与相位参数；全局门控与注入规划需全网流知识；',
                      '跨域联合规划需跨域全局视图与协调接口；同族学习方案需训练期全局信息与执行期局部信息。',
                      '本课题只用本决策点可得的量与部署期公开参数（C、W），并在这一档上给出条件与界。',
                      '对照方式：与「使用更多信息」的路线在同一实验条件下配对对比，差异因此可归因。'])
        print('  ✓ P15 左块 → 代价对照')
mod['ppt/slides/slide15.xml']=ET.tostring(root,xml_declaration=True,encoding='UTF-8')

# ⑤ 顺序（34 页）＋页码重编
NEWORD=[1,2,3,4,5,6,7,8,9,10,11,103,12,101,102,13,14,104,105,106,108,107,15,16,17,18,19,20,21,22,23,24,25,26]
pres=zin.read('ppt/presentation.xml').decode('utf-8')
rels=zin.read('ppt/_rels/presentation.xml.rels').decode('utf-8')
rid2=dict(re.findall(r'Id="([^"]+)"[^>]*Target="slides/(slide\d+\.xml)"', rels))
old_order=[rid2[r] for _,r in re.findall(r'<p:sldId id="(\d+)" r:id="(rId\w+)"/>', pres)]
oldpos={n:i for i,n in enumerate(old_order,1)}
n2r={v:k for k,v in rid2.items()}
for k,p in enumerate(NEWORD,1):
    name='slide%d.xml'%p; key='ppt/slides/'+name
    root=ET.fromstring(read(key)); old=oldpos.get(name); done=False
    for t in root.iter('{%s}t'%A):
        if old and (t.text or '').strip()==str(old):
            t.text=str(k); done=True; break
    if done: mod[key]=ET.tostring(root,xml_declaration=True,encoding='UTF-8')
lst=''.join('<p:sldId id="%d" r:id="%s"/>'%(256+i,(n2r['slide%d.xml'%p] if p<=26 else 'rIdNew%d'%p))
            for i,p in enumerate(NEWORD,1))
mod['ppt/presentation.xml']=re.sub(r'<p:sldIdLst>[\s\S]*?</p:sldIdLst>','<p:sldIdLst>'+lst+'</p:sldIdLst>',pres).encode('utf-8')

ct=read('[Content_Types].xml').decode('utf-8')
if 'slide108.xml' not in ct:
    ct=ct.replace('</Types>','<Override PartName="/ppt/slides/slide108.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/></Types>')
mod['[Content_Types].xml']=ct.encode('utf-8')
pr=read('ppt/_rels/presentation.xml.rels').decode('utf-8')
if 'slide108.xml' not in pr:
    pr=pr.replace('</Relationships>','<Relationship Id="rIdNew108" Type="%s/slide" Target="slides/slide108.xml"/></Relationships>'%R)
mod['ppt/_rels/presentation.xml.rels']=pr.encode('utf-8')

zout=zipfile.ZipFile(TMP,'w',zipfile.ZIP_DEFLATED)
for it in zin.infolist():
    v=mod.get(it.filename,'KEEP')
    if v is None: continue
    zout.writestr(it, zin.read(it.filename) if v=='KEEP' else v)
for k,v in mod.items():
    if k not in names and v is not None: zout.writestr(k,v)
zout.close(); zin.close(); os.remove(SRC); shutil.move(TMP,SRC)
print('  ✓ 完成：34 页顺序已重排、页码已重编')
