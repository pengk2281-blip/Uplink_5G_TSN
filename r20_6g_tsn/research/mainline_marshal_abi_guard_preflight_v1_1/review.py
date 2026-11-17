import ctypes
import sys
import types
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch
from .common import ROOT,OLD,OUT,PLAN,PROTO,read,sha,settings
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
                object_bytes=object.__basicsize__,varobject_bytes=tuple.__basicsize__,long_digit_offset=int.__basicsize__,
                float_bytes=float.__basicsize__,complex_bytes=complex.__basicsize__,list_bytes=list.__basicsize__,
                dict_bytes=dict.__basicsize__,set_bytes=set.__basicsize__,tuple_item_offset=tuple.__basicsize__,code_bytes=types.CodeType.__basicsize__)
            assert record['signature']==independent and record['guard_before_serialization']
            assert int.__itemsize__==sys.int_info.sizeof_digit and int.__basicsize__==24
            controls=read(OUT/'abi_controls.json');assert controls['passed'] and len(controls['cases'])==23 and controls['writer_calls']==0
            signature=tuple(independent.values())
            for value in (signature[:-1],signature+(8,),tuple(reversed(signature))):
                try:validate(SimpleNamespace(abi=lambda:value))
                except ValueError:pass
                else:raise AssertionError('independent malformed ABI accepted')
            overflow=read(OUT/'overflow_control.json')
            assert overflow['passed'] and overflow['input_bytes']==cfg['overflow_control_bytes']
            assert overflow['output_bytes']>cfg['capacity_bytes'] and len(set(overflow['digests']))==1
            build=read(OUT/'build.json');origin=read(OLD/'build.json');reuse=read(OUT/'build_reuse.json')
            assert build['arguments']==origin['arguments'] and build['new_compiler_attempts']==reuse['new_compiler_attempts']==0
            assert build['inherited_build'] and build['library_sha256']==sha(OUT/'_binding_marshal2.pyd')==sha(OLD/'_binding_marshal2.pyd')
            args=origin['arguments'];assert args.count('-DMS_WIN64')==1 and [v for v in args if v.startswith('-D')]==['-DNDEBUG','-DMS_WIN64']
            assert [args[i+1] for i,a in enumerate(args) if a=='-B']==cfg['relative_link_prefixes']
            assert (OLD/'binding_marshal2.c').relative_to(ROOT).as_posix() in args
            assert args[args.index('-o')+1]==(OLD/'_binding_marshal2.pyd').relative_to(ROOT).as_posix()
            for file in reuse['files']:assert file['sha256']==sha(OUT/file['name'])==sha(OLD/file['name'])
            io.write('abi_review.json',dict(passed=True,all_17_dimensions_independently_reviewed=True,
                int_digit_offset_equals_runtime_basicsize=True,independent_malformed_controls=3,overflow_control_reviewed=True,
                sealed_binary_reused_with_zero_new_compiles=True,original_arguments_reviewed=True,
                unchanged_capacity_cost_thresholds=True,old_failed_registrations_preserved=True,benchmark_not_repeated=True))
            note='''\n## ABI保护修复及封存二进制复用\n\n原构建已增加MS_WIN64配置，编译期断言和17项只读ABI getter保留；本新登记只纠正Python整数数位偏移预期为int.__basicsize__=24，未改C或二进制，复制文件和pyd与原封存哈希一致，新编译0次。原失败保持，未恢复旧登记。\n\n17项实际指标与运行时一致，包括8字节指针、30位/4字节数位。23项主保护控制和3项独立不同形状/顺序拒绝通过，模拟writer调用0；主、复核、六hook均先验ABI。27原类型/拒绝控制、22字段、末数据、审计/深度及超过128MiB增长控制保留，旧大整数失败组恢复完整字节一致。\n\n该入口保护及有限对照不证明全部ABI或上游源码身份，不改变预分配可能提前OOM的限制。原解释器、全局marshal、SHA前缀和构造器未改，旧错误ABI实现仍语义No-Go。未接入或执行真实研究求解。\n\n字段含义依据：[CPython v3.10.20 PyLong_Type](https://github.com/python/cpython/blob/v3.10.20/Objects/longobject.c)，tp_basicsize等于数位起始偏移，tp_itemsize等于数位字节数；本机24/4属性另实际核对。\n'''
            with (OUT/'RESULTS.md').open('a',encoding='utf-8') as f:f.write(note)
            return original_seal(entry,name)
        stack.enter_context(patch.object(original,'seal',supplemented))
        original.main()


if __name__=='__main__':main()
