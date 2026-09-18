# -*- coding: utf-8 -*-
"""生成两张自有示意图（配色与模板一致：深蓝 #1E4FA8 / 灰蓝边 #CBD6E4 / 浅底 #F2F6FC）。"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False
BLUE, DARK, TXT, BD, BOX = '#1E4FA8', '#0E3F8C', '#1A2230', '#CBD6E4', '#F2F6FC'

# 图1（P16）影子队列推演回路
fig, ax = plt.subplots(figsize=(16.9 / 2.54, 4.4 / 2.54), dpi=200)
ax.set_xlim(0, 100); ax.set_ylim(0, 26); ax.axis('off')
for x, label in [(1, '本步到达\n＋分配动作'), (26, '影子队列\n确定性推演'),
                 (51, '折算为\n训练信号'), (76, '决策\n（相位指派）')]:
    ax.add_patch(FancyBboxPatch((x, 8), 20, 11, boxstyle='round,pad=0.6,rounding_size=1.2',
                                fc=BOX, ec=BD, lw=1.2))
    ax.text(x + 10, 13.5, label, ha='center', va='center', fontsize=10.5, color=TXT)
for x in (21, 46, 71):
    ax.add_patch(FancyArrowPatch((x, 13.5), (x + 5, 13.5), arrowstyle='-|>',
                                 mutation_scale=13, color=BLUE, lw=1.6))
ax.text(36, 22.6, '观测不含下游队列长度，由推演补足（不增加运行期信令）',
        ha='center', fontsize=9, color=DARK)
ax.text(36, 3.2, '输入：本决策点自身可得的量 ＋ 网关容量 C、时效窗口 W（部署期公开参数）',
        ha='center', fontsize=9, color=BLUE)
ax.add_patch(FancyArrowPatch((37, 19.2), (37, 20.4), arrowstyle='-|>',
                             mutation_scale=11, color=DARK, lw=1.1, linestyle='--'))
ax.add_patch(FancyArrowPatch((37, 8), (37, 6.2), arrowstyle='-|>',
                             mutation_scale=11, color=BLUE, lw=1.1, linestyle='--'))
fig.tight_layout(pad=0.15)
fig.savefig(r'.workbuddy\tmp\kt\ourfig\fig_p16.png', dpi=200, facecolor='white')
plt.close(fig)

# 图2（P17）排序等价于匹配
fig, ax = plt.subplots(figsize=(13.2 / 2.54, 11.0 / 2.54), dpi=200)
ax.set_xlim(0, 60); ax.set_ylim(0, 100); ax.axis('off')
ax.text(2, 97, '① 到达批次：流 × 时隙（权重＝时效损失）', fontsize=10, color=DARK, va='top')
for i in range(6):
    for j in range(4):
        c = '#DCE6F5' if (i + j) % 3 else '#F6D9A8'
        ax.add_patch(Rectangle((2 + i * 9.5, 78 - j * 3.6), 8.6, 3.2, fc=c, ec=BD, lw=0.7))
ax.add_patch(FancyArrowPatch((30, 63), (30, 59), arrowstyle='-|>', mutation_scale=13, color=BLUE, lw=1.6))
for y, txt, fc in [(46, '② 每槽放行哪些流  ＝  二分图最大权匹配', BOX),
                   (32, '③ 服务顺序：按有效到期时刻升序（f-EDF）', BOX),
                   (18, '④ 匹配对偶给出与策略无关的容量上界', '#EAF3DE')]:
    ax.add_patch(FancyBboxPatch((2, y), 56, 9, boxstyle='round,pad=0.6,rounding_size=1.2',
                                fc=fc, ec=BD, lw=1.2))
    ax.text(30, y + 4.5, txt, ha='center', va='center', fontsize=10, color=TXT)
for y0, y1 in ((46, 45.5), (32, 31.5)):
    ax.add_patch(FancyArrowPatch((30, y0 - 4.6), (30, y1 - 4.7), arrowstyle='-|>',
                                 mutation_scale=13, color=BLUE, lw=1.6))
ax.text(30, 11, '残余 ＝ 实际损失 − 最优损失；不可恢复部分由上界定性',
        ha='center', fontsize=9, color=DARK)
ax.text(30, 4, '有效到期时刻 ＝ 鲜度窗口 W 与端到端截止期折算',
        ha='center', fontsize=9, color=BLUE)
fig.tight_layout(pad=0.15)
fig.savefig(r'.workbuddy\tmp\kt\ourfig\fig_p17.png', dpi=200, facecolor='white')
plt.close(fig)
print('  ✓ 两张图已生成（无缺字形告警即为正常）')
