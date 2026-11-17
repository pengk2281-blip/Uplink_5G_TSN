import json
import sys
from pathlib import Path
from time import monotonic
from .common import ROOT,OLD,CLOSED,PLAN,PROTO,read,sha,settings
from ..mainline_marshal_capacity_preflight_v1 import common as io


def main():
    settings();end=monotonic()+300
    if CLOSED.exists():raise FileExistsError('one stopped checker closure')
    parent=read(OLD/'build_manifest.json');io.verify(parent,end)
    assert read(OLD/'failure.json')==dict(phase='primary',error="ValueError('native ABI differs from runtime: long_digit_offset')",no_retry=True)
    assert read(OLD/'build.json')['passed'] and not (OLD/'abi_signature.json').exists()
    assert not any((OLD/name).exists() for name in ('abi_controls.json','controls.json','primary.json','overflow_control.json'))
    assert int.__basicsize__==24 and int.__itemsize__==sys.int_info.sizeof_digit==4
    files=[*OLD.iterdir(),PLAN,PROTO,*Path(__file__).parent.glob('*.py')]
    bindings={**parent['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}}
    CLOSED.mkdir()
    def write(name,value):
        with (CLOSED/name).open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    write('decision.json',dict(status='STOPPED_LONG_OFFSET_EXPECTATION_CLOSED',ABI_guard_design_eligible=True,
        native_build_passed=True,wrong_expected_offset=20,correct_runtime_basic_offset=24,
        original_compiler_attempts=1,serializer_calls=0,performance_measurements=0,old_files_preserved=True))
    with (CLOSED/'RESULTS.md').open('x',encoding='utf-8') as f:
        f.write('# ABI预期值失败收尾\n\n64位头配置的C编译成功，加载在long_digit_offset预期校验停止；writer、控制及计时未执行。int类型基础大小是数位偏移24，旧Python检查器错减数位4字节。官方类型定义及本机24/4属性核对一致。旧失败保留，新阶段只修此预期及独立核对公式，复用相同封存二进制，不重新编译。\n')
    bindings.update({p.relative_to(ROOT).as_posix():sha(p) for p in CLOSED.iterdir()})
    write('delivery_manifest.json',dict(bindings=bindings,external=parent['external'],navigation_excluded='CURRENT_DELIVERY.md'))
    print(dict(checker_failure_closed=True,binary_reuse_eligible=True,serializer_calls=0),flush=True)


if __name__=='__main__':main()
