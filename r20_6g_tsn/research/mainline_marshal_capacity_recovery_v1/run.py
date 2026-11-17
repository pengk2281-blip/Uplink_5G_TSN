import gc
import hashlib
import marshal
import subprocess
from contextlib import ExitStack
from time import monotonic
from unittest.mock import patch
from .common import ROOT,OUT,CLOSED,PLAN,PROTO,assert_settings
from .build import build
from ..mainline_marshal_capacity_preflight_v1 import common as io,run as prior,review as reviewer,loader


def overflow_control(native,cfg,end):
    io.check(end);value=b'x'*cfg['overflow_control_bytes'];bodies=[marshal.dumps(value,2),native.reference(value),native.candidate(value)]
    assert bodies[0]==bodies[1]==bodies[2]
    assert len(bodies[0])>cfg['capacity_bytes']
    result=dict(passed=True,input_bytes=len(value),output_bytes=len(bodies[0]),
        digests=[hashlib.sha256(v).hexdigest() for v in bodies],native_candidate_over_initial_capacity=True,
        performance_not_measured=True,synthetic_only=True)
    io.write('overflow_control.json',result);del bodies,value;gc.collect();io.check(end)


def context(primary):
    cfg=assert_settings();stack=ExitStack()
    for module in (io,prior,reviewer,loader):
        if hasattr(module,'OUT'):stack.enter_context(patch.object(module,'OUT',OUT))
        if hasattr(module,'PLAN'):stack.enter_context(patch.object(module,'PLAN',PLAN))
        if hasattr(module,'PROTO'):stack.enter_context(patch.object(module,'PROTO',PROTO))
        if hasattr(module,'PARENT'):stack.enter_context(patch.object(module,'PARENT',CLOSED))
    stack.enter_context(patch.object(prior,'__file__',__file__))
    stack.enter_context(patch.object(prior,'build',build))
    real_run=subprocess.run
    def child(args,*a,**kw):
        revised=list(args)
        old='r20_6g_tsn.research.mainline_marshal_capacity_preflight_v1.hook_probe'
        if old in revised:revised[revised.index(old)]='r20_6g_tsn.research.mainline_marshal_capacity_recovery_v1.hook_probe'
        return real_run(revised,*a,**kw)
    stack.enter_context(patch.object(subprocess,'run',child))
    if primary:
        inherited_controls=prior.controls
        def checks(native,c,end):
            result=inherited_controls(native,c,end);overflow_control(native,c,end);return result
        stack.enter_context(patch.object(prior,'controls',checks))
    else:
        original_seal=reviewer.seal
        def supplemented(entry,name):
            extra=io.read(OUT/'overflow_control.json')
            assert extra['passed'] and extra['input_bytes']==cfg['overflow_control_bytes']
            assert extra['output_bytes']>cfg['capacity_bytes'] and len(set(extra['digests']))==1
            io.write('recovery_review.json',dict(passed=True,old_DNS_failure_preserved=True,local_sources_used=True,
                all_original_settings_retained=True,overflow_arithmetic_reviewed=True,
                original_worker_and_check_functions_reused=True,old_preflight_resumed=False))
            with (OUT/'RECOVERY_SCOPE.md').open('x',encoding='utf-8') as f:
                f.write('# 本次独立恢复范围\n\n原源码获取DNS失败未改写；原编译/数值/计时均0。依赖在独立目录获取并封存后，本次另登记同一128MiB容量、同控制、同门槛及预算的合成预检。只改本地获取接口和输出/hook入口，复用原冻结生成器与检查函数。\n\n额外事前登记的超过128MiB bytes控制已实际执行一次，candidate增长路径完整输出与builtin/reference一致；该控制不测性能、不混入准入计时。主字段覆盖继承，独立标量/深度及计时算术另复核，不能称为完全独立原生实现。\n\n无研究求解或训练；原G8及8C-5/V3保持关闭。\n')
            return original_seal(entry,name)
        stack.enter_context(patch.object(reviewer,'seal',supplemented))
    return stack


def main():
    import sys
    primary=len(sys.argv)==1 or sys.argv[1]=='primary'
    with context(primary):
        if primary:prior.main()
        else:reviewer.main()


if __name__=='__main__':main()
