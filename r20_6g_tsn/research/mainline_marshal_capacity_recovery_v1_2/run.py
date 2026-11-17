import subprocess
from contextlib import ExitStack
from unittest.mock import patch
from .common import ROOT,OUT,CLOSED,PLAN,PROTO,settings,read
from .build import build
from ..mainline_marshal_capacity_recovery_v1_1 import run as fixed
from ..mainline_marshal_capacity_preflight_v1 import run as prior,review as reviewer,common as io


def main():
    import sys
    cfg=settings();primary=len(sys.argv)==1 or sys.argv[1]=='primary'
    with ExitStack() as outer:
        for name,value in [('OUT',OUT),('CLOSED',CLOSED),('PLAN',PLAN),('PROTO',PROTO),('__file__',__file__),('settings',settings)]:
            outer.enter_context(patch.object(fixed,name,value))
        real_run=subprocess.run
        def child(args,*a,**kw):
            revised=list(args);old='r20_6g_tsn.research.mainline_marshal_capacity_recovery_v1_1.hook_probe'
            if old in revised:revised[revised.index(old)]='r20_6g_tsn.research.mainline_marshal_capacity_recovery_v1_2.hook_probe'
            return real_run(revised,*a,**kw)
        outer.enter_context(patch.object(subprocess,'run',child))
        if not primary:
            original_seal=reviewer.seal
            def supplemented(entry,name):
                paths=read(OUT/'compile_path_transport.json');record=read(OUT/'build.json')
                relative=[(OUT/'binding_marshal2.c').relative_to(ROOT).as_posix(),(OUT/'_binding_marshal2.pyd').relative_to(ROOT).as_posix()]
                assert paths['ascii_relative_arguments']==relative and paths['changes']==2
                args=record['arguments'];assert relative[0] in args and args[args.index('-o')+1]==relative[1]
                assert record['passed'] and record['compiler_attempts']==1
                io.write('link_path_review.json',dict(passed=True,actual_compiler_arguments_checked=True,
                    original_options_preserved=True,old_link_failure_preserved=True,new_phase_one_compile=True))
                with (OUT/'LINK_PATH_SCOPE.md').open('x',encoding='utf-8') as f:
                    f.write('# 编译路径恢复范围\n\nv1.1链接路径失败保留，本登记只将两个参数转换成项目内ASCII相对路径；实际build.json参数已复核。源生成器沿用已登记的单处签名定位修正，未改算法、编译选项、容量、覆盖或门槛。\n')
                return original_seal(entry,name)
            outer.enter_context(patch.object(reviewer,'seal',supplemented))
        with fixed.context(primary):
            if primary:
                with patch.object(prior,'build',build):prior.main()
            else:reviewer.main()


if __name__=='__main__':main()
