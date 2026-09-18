# -*- coding: utf-8 -*-
"""开题纪律三级泄漏筛查：对 PPT 按放映顺序逐页扫描。

① 完成态措辞 ② 结果型数值 ③ 判词级断言（不含数字也断言已得结论，漏检率最高）。
命中 ≠ 违规：合法四种＝主语是已有工作／否定句／规则文／待验证的预测。
用法：python leak_scan.py <pptx> [<pptx> ...]
"""
import re
import sys
import zipfile
import xml.etree.ElementTree as ET

A = 'http://schemas.openxmlformats.org/drawingml/2006/main'

L1 = ['已证明', '已验证', '已完成', '已具备', '已实现', '已得到', '本课题给出', '本课题提出',
      '结果显示', '已经证明', '已构建', '证实了']
L2 = re.compile(r'(?:\d+\.\d+\s*%|[+＋]\s*\d+\.\d+\s*%|−\s*\d+\.\d+\s*%|\d{2,4}\s*格'
                r'|\bp\s*[<=]\s*0\.|\bCI\s*排除|排除\s*0)')
# ⚠️ 「测到／测出」必须加**否定后顾**：否则会命中「观**测到**正号」（那是合法的条件式预测，
#    方案页里刻意写成「若观测到正号」）。扫描器本身的假阳性也要按「命中≠违规」处理。
L3_LITERAL = ['实测', '我们发现', '实验显示', '观察到', '验证过', '吻合', '显著为正',
              '证明了', '复现一致', '与原文一致', '结构性不可达', '恒零', '结构性事实']
L3_RE = [(r'(?<![观检测探预推])测到', '测到'), (r'(?<![观检测探预推])测出', '测出')]


def pages_of(pptx):
    z = zipfile.ZipFile(pptx)
    pres = z.read('ppt/presentation.xml').decode('utf-8')
    rels = z.read('ppt/_rels/presentation.xml.rels').decode('utf-8')
    rid2 = dict(re.findall(r'Id="([^"]+)"[^>]*Target="slides/(slide\d+\.xml)"', rels))
    order = [rid2[r] for r in re.findall(r'<p:sldId\b[^>]*?r:id="(rId[\w]+)"', pres)]
    out = []
    for i, name in enumerate(order, 1):
        part = 'ppt/slides/' + name          # namelist() 里是全路径；rid2 里是 'slideN.xml'
        if part not in z.namelist():
            continue
        root = ET.fromstring(z.read(part))
        ts = [(t.text or '').strip() for t in root.iter('{%s}t' % A)]
        out.append((i, name, ' '.join(x for x in ts if x)))
    return out


def main(paths):
    for P in paths:
        ps = pages_of(P)
        print('=== %s（放映 %d 页）===' % (P.split('\\')[-1], len(ps)))
        hit = False
        for i, name, body in ps:
            h1 = [k for k in L1 if k in body]
            h3 = [k for k in L3_LITERAL if k in body]
            h3 += [label for pat, label in L3_RE if re.search(pat, body)]
            h2 = sorted(set(L2.findall(body)))
            if h1 or h2 or h3:
                hit = True
                print('  P%-3d %-14s' % (i, name))
                if h1:
                    print('      ① 完成态：%s' % h1)
                if h2:
                    print('      ② 结果数值：%s' % h2[:8])
                if h3:
                    print('      ③ 判词：%s' % h3)
        if not hit:
            print('  ✓ 三级全清白')
        print()


if __name__ == '__main__':
    main(sys.argv[1:] or [r'C:/Users/KPP/Desktop/开题/开题报告_自主版.pptx'])
