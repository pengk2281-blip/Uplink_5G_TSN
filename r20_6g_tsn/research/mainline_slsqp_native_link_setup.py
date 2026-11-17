"""Prepare the independently bound relative-link build; no numeric calls."""
import json
import subprocess
from time import monotonic
from .mainline_slsqp_backend_audit_v1.common import ROOT,BASE,read,sha,write_at,verify_until


def main():
    old=BASE/'research/mainline_slsqp_native_backend_v1'
    new=BASE/'research/mainline_slsqp_native_backend_v1_1'
    if new.exists():raise FileExistsError('one link interface preparation only')
    new.mkdir()
    for name in ('__init__.py','common.py','backend.py','build.py','blas_bridge.c'):
        (new/name).write_bytes((old/name).read_bytes())
    p=new/'common.py'
    p.write_text(p.read_text().replace('mainline_slsqp_native_backend_v1','mainline_slsqp_native_backend_v1_1')
                 .replace('MAINLINE_SLSQP_NATIVE_BACKEND_V1_PROTOCOL','MAINLINE_SLSQP_NATIVE_BACKEND_V1_1_PROTOCOL'),encoding='utf-8')
    cfg=read(BASE/'configs/mainline_slsqp_native_backend_v1.json')
    cfg.update(parent_manifest='r20_6g_tsn/artifacts/mainline_slsqp_native_backend_v1/delivery_manifest.json',
               stage='NATIVE_RELATIVE_LINK_PATH_REPAIR_ONLY',
               relative_link_prefixes=[
                   'r20_6g_tsn/research_runtime/winlibs_16_2_0_ucrt_r2/mingw64/lib/gcc/x86_64-w64-mingw32/16.2.0/',
                   'r20_6g_tsn/research_runtime/winlibs_16_2_0_ucrt_r2/mingw64/x86_64-w64-mingw32/lib/',
                   'r20_6g_tsn/research_runtime/winlibs_16_2_0_ucrt_r2/mingw64/lib/'])
    plan=BASE/'configs/mainline_slsqp_native_backend_v1_1.json'
    with plan.open('x',encoding='utf-8') as f:json.dump(cfg,f,ensure_ascii=False,indent=2);f.write('\n')
    p=new/'build.py';s=p.read_text();oldtext="flags=cfg['compiler_flags'];"
    assert s.count(oldtext)==1
    s=s.replace(oldtext,"flags=[*cfg['compiler_flags'],*[a for prefix in cfg['relative_link_prefixes'] for a in ('-B',prefix)]];")
    p.write_text(s,encoding='utf-8')
    proto=BASE/'docs/MAINLINE_SLSQP_NATIVE_BACKEND_V1_1_PROTOCOL.md'
    with proto.open('x',encoding='utf-8') as f:
        f.write((BASE/'docs/MAINLINE_SLSQP_NATIVE_BACKEND_V1_PROTOCOL.md').read_text(encoding='utf-8'))
        f.write('\n链接路径接口v1.1：继承已完成的原工具链提取，不重新提取或下载。原版编译失败日志证明链接器中文自推导路径失真；按GNU Directory Options中-B定义，固定三个项目内ASCII相对库路径。编译优化、浮点选项、源代码及单一替换块保持。旧失败库构建不恢复，独立登记一次新构建。未使用未验证的短路径替身，没有系统PATH或驱动器映射修改。\n依据：https://gcc.gnu.org/onlinedocs/gcc/Directory-Options.html\n')
    parent_path=ROOT/cfg['parent_manifest'];parent=read(parent_path);verify_until(parent,monotonic()+120)
    tools=BASE/'research_runtime/winlibs_16_2_0_ucrt_r2';fc=tools/'mingw64/bin/gfortran.exe'
    flags=[a for prefix in cfg['relative_link_prefixes'] for a in ('-B',prefix)]
    names=['dllcrt2.o','crtbegin.o','crtend.o','libgfortran.a','libquadmath.a','libgcc.a','libmingw32.a','libmsvcrt.a']
    rows=[]
    for name in names:
        r=subprocess.run([str(fc),*flags,'-print-file-name='+name],capture_output=True,timeout=10,
                         creationflags=subprocess.CREATE_NO_WINDOW)
        if r.returncode:raise ValueError('path query failed')
        path=r.stdout.decode('utf-8').strip()
        if not path.isascii() or not (ROOT/path).is_file() or not (ROOT/path).resolve().is_relative_to(tools.resolve()):
            raise ValueError('relative compiler path not validated: '+path)
        rows.append(dict(name=name,selected=path,sha256=sha(ROOT/path)))
    files=[parent_path,plan,proto,__file__,*sorted(f for f in new.iterdir() if f.is_file())]
    from pathlib import Path
    entry=dict(bindings={**parent['bindings'],**{Path(f).relative_to(ROOT).as_posix():sha(Path(f)) for f in files}},
               external=parent['external'],stage=cfg['stage'])
    out=BASE/'artifacts/mainline_slsqp_native_backend_v1_1'
    write_at(out,'extraction_manifest.json',entry)
    d=read(BASE/'artifacts/mainline_slsqp_native_backend_v1/extraction.json')
    d.update(inherited_preparation=True,no_new_extraction=True)
    write_at(out,'extraction.json',d)
    write_at(out,'relative_link_checks.json',dict(passed=True,files=rows,native_numeric_calls=0,algorithm_changes=0))
    print(dict(relative_link_checks=True,files=len(rows)))


if __name__=='__main__':main()
