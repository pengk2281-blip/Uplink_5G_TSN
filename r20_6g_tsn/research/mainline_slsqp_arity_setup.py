"""Prepare a source-signature repair; preserve the stopped v1 preflight."""
import json
from .mainline_slsqp_backend_audit_v1.common import ROOT,BASE,read


def main():
    old=BASE/'research/mainline_slsqp_native_preflight_v1';new=BASE/'research/mainline_slsqp_native_preflight_v1_1'
    if new.exists():raise FileExistsError('one source signature repair only')
    new.mkdir()
    for p in old.glob('*.py'):(new/p.name).write_bytes(p.read_bytes())
    p=new/'common.py';s=p.read_text().replace('mainline_slsqp_native_preflight_v1','mainline_slsqp_native_preflight_v1_1')
    p.write_text(s.replace('MAINLINE_SLSQP_NATIVE_PREFLIGHT_V1_PROTOCOL','MAINLINE_SLSQP_NATIVE_PREFLIGHT_V1_1_PROTOCOL'),encoding='utf-8')
    p=new/'adapter.py';s=p.read_text();s=s.replace('class Adapter(Backend):\n',
        'class Adapter(Backend):\n    def __init__(self,variant):\n        super().__init__(variant)\n        self.function.argtypes=[ctypes.c_void_p]*36\n\n')
    assert s.count('len(call)!=40')==1;s=s.replace('len(call)!=40','len(call)!=36');p.write_text(s,encoding='utf-8')
    p=new/'run.py';s=p.read_text().replace('mainline_slsqp_native_preflight_v1.worker','mainline_slsqp_native_preflight_v1_1.worker')
    s=s.replace("files=[parent_path,PLAN,PROTO,*sorted(Path(__file__).parent.glob('*.py'))]",
                "files=[parent_path,PLAN,PROTO,BASE/'research/mainline_slsqp_arity_setup.py',*sorted(Path(__file__).parent.glob('*.py'))]")
    needle="write_at(OUT,'entry.json',entry);rows=[];failure=None"
    assert s.count(needle)==1
    inserted="""write_at(OUT,'entry.json',entry);rows=[];failure=None
    from .signature_review import check_signature
    write_at(OUT,'signature_checks.json',check_signature())
    inherited=ROOT/cfg['inherited_installed_directory']
    names=[*sorted(p.name for p in inherited.glob('installed_*.*')),'small_installed.json','supervision_small_installed.json']
    for name in names:
        with (OUT/name).open('xb') as f:f.write((inherited/name).read_bytes())
    write_at(OUT,'inherited_baseline.json',dict(source=cfg['inherited_installed_directory'],files=names,
                                              solver_reruns=0,original_installed_cases=8))"""
    s=s.replace(needle,inserted);p.write_text(s,encoding='utf-8')
    p=new/'review.py';s=p.read_text();assert s.count("for task in cfg['order']:")==1
    s=s.replace("for task in cfg['order']:","for task in ['small_installed',*cfg['order']]:")
    s=s.replace("verify_until(entry,end);execution=read(OUT/'execution.json');checks=0;",
                "verify_until(entry,end);execution=read(OUT/'execution.json');assert read(OUT/'signature_checks.json')['passed'];checks=1;")
    p.write_text(s,encoding='utf-8')
    p=new/'finalize.py';s=p.read_text();s=s.replace('原安装/重编译原版/批量版本分别8个合成问题，',
                '原安装库8个对照继承v1已完成记录、不重跑；本次重编译原版/批量版本各8个合成问题，')
    s=s.replace('先前DNS、目录清单编码和中文链接路径失败全部保留。',
                '先前DNS、目录清单编码、中文链接路径与原生参数数错误均保留。官方源码签名36项已由静态和受控回写检查确认。')
    p.write_text(s,encoding='utf-8')
    cfg=read(BASE/'configs/mainline_slsqp_native_preflight_v1.json')
    cfg.update(parent_manifest='r20_6g_tsn/artifacts/mainline_slsqp_native_preflight_v1/delivery_manifest.json',
               order=['small_original','small_batched','large_original','large_batched'],native_pointer_arity=36,
               inherited_installed_directory='r20_6g_tsn/artifacts/mainline_slsqp_native_preflight_v1')
    with (BASE/'configs/mainline_slsqp_native_preflight_v1_1.json').open('x',encoding='utf-8') as f:
        json.dump(cfg,f,ensure_ascii=False,indent=2);f.write('\n')
    with (BASE/'docs/MAINLINE_SLSQP_NATIVE_PREFLIGHT_V1_1_PROTOCOL.md').open('x',encoding='utf-8') as f:
        f.write((BASE/'docs/MAINLINE_SLSQP_NATIVE_PREFLIGHT_V1_PROTOCOL.md').read_text(encoding='utf-8'))
        f.write('\n参数映射修复v1.1：父v1错误地要求40项，官方源码签名为36项。其安装库8个问题已完成，首新库在断言处、进入数值函数前失败，失败日志与49项部分复核保留。只修正36项函数声明和断言，不重编译库、不改样例或门槛。原安装库结果全量继承并逐文件核对，新库四个固定任务独立登记，各一次、重试0；先冻结静态源码签名与独立mock回写检查。mock不调用任何编译数值函数，不充当真实验证。\n')
    print(dict(arity_source_repair_prepared=True,installed_solver_reruns=0))


if __name__=='__main__':main()
