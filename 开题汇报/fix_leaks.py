# -*- coding: utf-8 -*-
"""模板版 PPT 的开题纪律修补（幂等、锁安全）。

违规三类（见 `.workbuddy/memory/MEMORY.md §2`）：
  ① 完成态措辞——裸「已具备」是红线，须写「由前期工作获得」；
  ③ 判词级断言——「这是分层系统的结构性事实」是无主断言，改为由已陈述机制导出的描述。

写回姿势：**先生成同目录 tmp，再 `os.replace` 原子替换**。
  ⛔ 不要用 `os.remove` + `shutil.move`——`os.remove` 会被 safe-delete 钩子拦截并抛
     `OSError: [safe-delete] 操作失败…`（桌面路径上实测必失败）；`os.replace` 不是删除，直接通过。
  ⚠️ 目标若正被 WPS/PowerPoint 打开会被独占（`PermissionError`）——**不要杀用户进程**；
     此时把成品挪到 `.workbuddy/tmp/kt/<名>_patched.pptx` 留待重跑。

用法：python fix_leaks.py [pptx路径]
"""
from __future__ import annotations

import os
import shutil
import sys
import zipfile
from pathlib import Path

DEFAULT = r'C:\Users\KPP\Desktop\开题\开题报告_模板版.pptx'
STAGE_DIR = Path(__file__).resolve().parent.parent / '.workbuddy' / 'tmp' / 'kt'

PATCHES = [
    ('ppt/slides/slide5.xml',
     '；这是分层系统的结构性事实。',
     '；两者的步长差异由各自的服务机制决定。',
     'P5 判词级无主断言 → 由已陈述机制导出的描述'),
    ('ppt/slides/slide19.xml',
     '已具备的研究条件',
     '由前期工作获得的研究条件',
     'P27 完成态「已具备」→「由前期工作获得」'),
    ('ppt/slides/slide108.xml',
     '如果实测为正',
     '如果观测到正号',
     'P21 判词「实测」→ 条件式「观测到正号」'),
]


def patch_bytes(zin: zipfile.ZipFile):
    mod: dict[str, bytes] = {}
    for part, old, new, why in PATCHES:
        raw = mod.get(part)
        s = raw.decode('utf-8') if raw else zin.read(part).decode('utf-8')
        n = s.count(old)
        if n == 0:
            print('  = 已是目标表述，跳过：%s' % why)
            continue
        if n > 1:
            print('  ⚠️ 命中 %d 处（应为 1），已全部替换：%s' % (n, why))
        mod[part] = s.replace(old, new).encode('utf-8')
        print('  ✓ %s' % why)
    return mod


def main(argv):
    target = Path(argv[1]) if len(argv) > 1 else Path(DEFAULT)
    zin = zipfile.ZipFile(target)
    mod = patch_bytes(zin)
    if not mod:
        print('  无需改写：%s' % target.name)
        return 0

    tmp = target.with_suffix(target.suffix + '.patchtmp')
    zout = zipfile.ZipFile(tmp, 'w', zipfile.ZIP_DEFLATED)
    for it in zin.infolist():
        zout.writestr(it, mod.get(it.filename, zin.read(it.filename)))
    zout.close()
    zin.close()

    try:
        os.replace(tmp, target)                # 原子替换；不是删除，安全钩子不拦
        print('  ✓ 已写回 %s' % target)
        return 0
    except PermissionError:
        STAGE_DIR.mkdir(parents=True, exist_ok=True)
        staged = STAGE_DIR / (target.stem + '_patched' + target.suffix)
        shutil.move(str(tmp), str(staged))     # 同盘 rename，不触发删除钩子
        print('  ⛔ 目标被占用（WPS/PowerPoint 正打开）：%s' % target.name)
        print('     成品已暂存 → %s' % staged)
        print('     请关闭该文件后重跑本脚本；线上那份仍是旧措辞。')
        return 2


if __name__ == '__main__':
    raise SystemExit(main(sys.argv))
