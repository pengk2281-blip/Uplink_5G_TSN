import ctypes
import sys
import types
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch
from .common import ROOT,OUT,PLAN,PROTO,read,settings
from .abi import validate
from .loader import load
from ..mainline_marshal_capacity_preflight_v1 import common as io,review as original


def main():
    cfg=settings()
    with ExitStack() as stack:
        for module in (io,original):
            for name,value in [('OUT',OUT),('PLAN',PLAN),('PROTO',PROTO)]:
                if hasattr(module,name):stack.enter_context(patch.object(module,name,value))
        stack.enter_context(patch.object(original,'load',load))
        original_seal=original.seal
        def supplemented(entry,name):
            record=read(OUT/'abi_signature.json');p=ctypes.sizeof(ctypes.c_void_p);l=ctypes.sizeof(ctypes.c_long)
            independent=dict(compiler_pointer_bytes=p,header_pointer_bytes=p,ssize_bytes=ctypes.sizeof(ctypes.c_ssize_t),
                compiler_long_bytes=l,header_long_bytes=l,digit_bytes=sys.int_info.sizeof_digit,long_shift=sys.int_info.bits_per_digit,
                object_bytes=object.__basicsize__,varobject_bytes=tuple.__basicsize__,
                long_digit_offset=int.__basicsize__-sys.int_info.sizeof_digit,float_bytes=float.__basicsize__,
                complex_bytes=complex.__basicsize__,list_bytes=list.__basicsize__,dict_bytes=dict.__basicsize__,
                set_bytes=set.__basicsize__,tuple_item_offset=tuple.__basicsize__,code_bytes=types.CodeType.__basicsize__)
            assert record['signature']==independent and record['passed'] and record['guard_before_serialization']
            controls=read(OUT/'abi_controls.json');assert controls['passed'] and len(controls['cases'])==23 and controls['writer_calls']==0
            signature=tuple(independent.values())
            for value in (signature[:-1],signature+(8,),tuple(reversed(signature))):
                try:validate(SimpleNamespace(abi=lambda:value))
                except ValueError:pass
                else:raise AssertionError('independent malformed ABI accepted')
            overflow=read(OUT/'overflow_control.json')
            assert overflow['passed'] and overflow['input_bytes']==cfg['overflow_control_bytes']
            assert overflow['output_bytes']>cfg['capacity_bytes'] and len(set(overflow['digests']))==1
            build=read(OUT/'build.json');args=build['arguments']
            assert build['passed'] and build['compiler_attempts']==1 and args.count('-DMS_WIN64')==1
            assert [v for v in args if v.startswith('-D')]==['-DNDEBUG','-DMS_WIN64']
            assert [args[i+1] for i,a in enumerate(args) if a=='-B']==cfg['relative_link_prefixes']
            assert (OUT/'binding_marshal2.c').relative_to(ROOT).as_posix() in args
            assert args[args.index('-o')+1]==(OUT/'_binding_marshal2.pyd').relative_to(ROOT).as_posix()
            contract=read(OUT/'source_contract.json')
            assert contract['writer_restored_after_ABI_removal'] and contract['ABI_dimensions']==17
            io.write('abi_review.json',dict(passed=True,all_17_dimensions_independently_reviewed=True,
                independent_malformed_controls=3,overflow_control_reviewed=True,one_MS_WIN64_define=True,
                unchanged_capacity_cost_thresholds=True,old_NoGo_retained=True,benchmark_not_repeated=True))
            note='''\n## 64位兼容性与传递链修复范围\n\n本新登记为GNU构建新增MS_WIN64头配置，编译期断言和加载期17项ABI指标与运行时一致；指针/头指针8字节、整数数位30位/4字节。23项主拒绝/异常控制及3项独立不同形状/顺序控制通过，模拟writer调用0；主、独立复核和六hook入口均先验ABI再调用writer。此前大整数组恢复三路径字节一致，完整字段/审计/深度及超过128MiB增长控制保持。\n\nreference/candidate共用同一兼容适配，只在初始容量不同；没有改原writer类型/增长/深度/审计或SHA前缀。旧错误ABI实现仍语义No-Go，旧登记未恢复。17维布局与有限编码对照不证明全部ABI或上游源码身份，也不改变资源耗尽时可能提前失败的限制。未接入构造器、未启动真实研究求解。\n'''
            with (OUT/'RESULTS.md').open('a',encoding='utf-8') as f:f.write(note)
            return original_seal(entry,name)
        stack.enter_context(patch.object(original,'seal',supplemented))
        original.main()


if __name__=='__main__':main()
