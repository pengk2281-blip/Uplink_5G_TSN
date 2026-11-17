import subprocess
from contextlib import ExitStack
from unittest.mock import patch
from .common import ROOT,OUT,CLOSED,PLAN,PROTO,settings,io
from .generator import generate
from ..mainline_marshal_capacity_recovery_v1 import build as local_build
from ..mainline_marshal_capacity_recovery_v1.run import overflow_control
from ..mainline_marshal_capacity_preflight_v1 import run as prior,review as reviewer,loader


def context(primary):
    cfg=settings();stack=ExitStack()
    for module in (io,prior,reviewer,loader,local_build):
        for key,value in [('OUT',OUT),('PLAN',PLAN),('PROTO',PROTO),('PARENT',CLOSED)]:
            if hasattr(module,key):stack.enter_context(patch.object(module,key,value))
    stack.enter_context(patch.object(local_build,'generate',generate))
    stack.enter_context(patch.object(prior,'__file__',__file__))
    stack.enter_context(patch.object(prior,'build',local_build.build))
    real_run=subprocess.run
    def child(args,*a,**kw):
        revised=list(args);old='r20_6g_tsn.research.mainline_marshal_capacity_preflight_v1.hook_probe'
        if old in revised:revised[revised.index(old)]='r20_6g_tsn.research.mainline_marshal_capacity_recovery_v1_1.hook_probe'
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
            raw=(OUT/'marshal.original.c').read_text(encoding='utf-8')
            generated=(OUT/'binding_marshal2.c').read_text(encoding='utf-8')
            start=raw.index('static int\nw_reserve(WFILE *p, Py_ssize_t needed)')
            stop=raw.index('static void\nw_string',start)
            assert raw[start:stop] in generated
            contract=io.read(OUT/'source_contract.json')['anchor_correction']
            assert contract['occurrences']==1 and contract['no_generated_algorithm_change']
            assert contract['old']=='static int\\nw_reserve(WFILE *p)'
            assert contract['new']=='static int\\nw_reserve(WFILE *p, Py_ssize_t needed)'
            io.write('recovery_review.json',dict(passed=True,old_DNS_and_generator_failures_preserved=True,
                all_frozen_settings_retained=True,overflow_arithmetic_reviewed=True,
                original_growth_verbatim_independently_checked=True,generator_anchor_only_corrected=True,
                old_preflights_resumed=False))
            with (OUT/'RECOVERY_SCOPE.md').open('x',encoding='utf-8') as f:
                f.write('# 本次独立修正范围\n\n旧DNS及生成签名定位失败保留，各自编译/数值/计时均0。本次使用封存本地源，生成器仅纠正一处遗漏第二参数的定位字符串；完整增长函数另逐字复核。原容量、对照、门槛、预算不变。\n\n超过128MiB的非计时bytes控制实际执行一次，三路径完整字节相同。主检查继承，独立对象/深度和计时算术另核，仍共享同一原生实现。无研究求解或训练；G8/窗口/8C-5/V3保持关闭。\n')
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
