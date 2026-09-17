# -*- coding: utf-8 -*-
"""校验《答辩知识分析报告》的 HTML 结构、锚点一致性与编号连续性。"""
import io
import os
import re
from html.parser import HTMLParser

HERE = os.path.dirname(os.path.abspath(__file__))
DOC = os.path.join(HERE, "答辩知识分析报告.html")
src = io.open(DOC, encoding="utf-8").read()

VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input",
        "link", "meta", "param", "source", "track", "wbr"}


class Chk(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.stack = []
        self.errs = []

    def handle_starttag(self, tag, attrs):
        if tag not in VOID:
            self.stack.append((tag, self.getpos()))

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        if not self.stack:
            self.errs.append("多余的结束标签 </%s> at %s" % (tag, self.getpos()))
            return
        if self.stack[-1][0] == tag:
            self.stack.pop()
        else:
            self.errs.append("标签不匹配：期望 </%s>（开于 %s），实得 </%s> at %s"
                             % (self.stack[-1][0], self.stack[-1][1], tag, self.getpos()))
            for i in range(len(self.stack) - 1, -1, -1):
                if self.stack[i][0] == tag:
                    del self.stack[i:]
                    break


c = Chk()
c.feed(src)
print("=" * 62)
print("[1] HTML 标签配对")
print("    未闭合残留:", c.stack if c.stack else "无")
print("    错误数:", len(c.errs))
for e in c.errs[:10]:
    print("      -", e)

print("=" * 62)
print("[2] 锚点 vs 目录 href")
ids = re.findall(r'<h[23] id="([^"]+)"', src)
hrefs = re.findall(r'<a href="#([^"]+)"', src)
print("    定义的锚点:", ids)
print("    目录引用  :", hrefs)
print("    引用了但没定义的:", sorted(set(hrefs) - set(ids)) or "无")
print("    定义了但没人引用的:", sorted(set(ids) - set(hrefs)) or "无")

print("=" * 62)
print("[3] 章节顺序（h2）")
for m in re.finditer(r'<h2 id="([^"]+)">(.*?)</h2>', src):
    print("    %-6s %s" % (m.group(1), re.sub("<[^>]+>", "", m.group(2))))

print("=" * 62)
print("[4] 问答编号连续性")
# 只统计真正的问答题头（<div class="q">第 N 问），否则附录里的交叉引用
# （形如"（见 §8.3 第 1 问）"）会被误当成问答，造成"重复编号"的假警报。
nums = [int(x) for x in re.findall(r'<div class="q">第 (\d+) 问', src)]
refs = [int(x) for x in re.findall(r'第 (\d+) 问）', src)]
print("    编号序列:", nums)
print("    总数:", len(nums), "| 连续:", nums == list(range(1, len(nums) + 1)))
dup = [n for n in set(nums) if nums.count(n) > 1]
print("    重复编号:", dup or "无")
print("    交叉引用（不计入编号）:", sorted(set(refs)) or "无")
unnum = len(re.findall(r'class="q">问：', src))
print("    未编号的问答:", unnum)

# 新增：重复内容检测。历史上出现过"第 24-26 问"与"第 16-18 问"逐字重复的编辑失误，
# 而编号检查查不出来；这里对题干与答案正文分别做去空白后的比对。
def _norm(t):
    return re.sub(r"\s+", "", re.sub(r"<[^>]+>", "", t))

qs = [_norm(x) for x in re.findall(r'<div class="q">(.*?)</div>', src, re.S)]
ans = [_norm(x) for x in re.findall(r'<div class="a">(.*?)</div>', src, re.S)]
qdup = sorted({q for q in qs if qs.count(q) > 1})
adup = [i + 1 for i, a in enumerate(ans) if a and a in ans[:i]]
print("    重复题干:", qdup or "无")
print("    重复答案（序号，1 起）:", adup or "无")
print("    结论:", "无重复内容" if not (qdup or adup) else "存在重复内容，需人工确认")

print("=" * 62)
print("[5] 结构计数")
for tag in ("h2", "h3", "h4", "h5", "table", "svg", "div class=\"qa\"", "div class=\"analogy\""):
    print("    %-22s %d" % (tag, len(re.findall("<" + tag + r"[ >]", src))))

print("=" * 62)
print("[6] 残留黑话扫描")
for w in ("口径", "闸门", "逐位", "增量", "退化"):
    n = src.count(w)
    print("    %-4s %d" % (w, n))

print("=" * 62)
print("[7] 过时引用扫描")
# 本节原先用朴素子串计数（src.count），有两类误报：
#   ① 数字被误伤——「9.4」命中「−19.4%」、「9.5」命中「−69.5%」；
#   ② 当前合法内容被误判——|#c10|（附录锚点）、|第九章|（c9 的章名）、|第 20 问|（问答题头）。
# 改为：① 章节号须带边界（前后不是数字或小数点），才算真正的章节引用；
#       ② 只查真正的过期统计口径（「共 20 问」一类）；
#       ③ 锚点一致性由 [2] 负责，此处不再重复判定。
SEC = re.compile(r"(?<![\d.v])9\.[1-6](?![\d%])")
CNT = re.compile(r"(?:共|总计|合计)\s*20\s*问|第\s*1\s*[–—~-]\s*20\s*问")
sec_hits = [m.group(0) for m in SEC.finditer(src)]
cnt_hits = [m.group(0) for m in CNT.finditer(src)]
print("    过时章节号引用（形如 §9.x）:", len(sec_hits), sec_hits[:6] or "")
print("    过时统计口径（形如 共 20 问）:", len(cnt_hits), cnt_hits[:6] or "")
print("    结论:", "无过时引用" if not (sec_hits or cnt_hits) else "存在过时引用，需人工确认")

print("=" * 62)
size = os.path.getsize(DOC)
txt = re.sub(r"<[^>]+>", "", re.sub(r"(?s)<style.*?</style>", "", src))
txt = re.sub(r"\s+", " ", txt).strip()
print("[8] 体量：HTML %d 字节 ｜ 纯文本 %d 字" % (size, len(txt)))
print("=" * 62)
