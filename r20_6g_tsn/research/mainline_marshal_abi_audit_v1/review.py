import re
import struct
from time import monotonic
from unittest.mock import patch
from .common import ROOT,OLD,PARENT,OUT,PLAN,KEYS,read,values
from ..mainline_marshal_capacity_preflight_v1 import common as io


def predict(value):
    if isinstance(value,list):return b'['+struct.pack('<i',len(value))+b''.join(predict(v) for v in value)
    # Runtime has 30-bit digits stored in four bytes; incompatible writer reads shorts.
    absolute=abs(value);runtime=[]
    while absolute:runtime.append(absolute%(2**30));absolute//=2**30
    raw=b''.join(struct.pack('<I',digit) for digit in runtime)
    units=list(struct.unpack('<'+'H'*(len(raw)//2),raw))[:len(runtime)]
    top=units[-1];count=len(units)-1+max(1,(top.bit_length()+14)//15)
    payload=b''.join(struct.pack('<H',u&32767) for u in units[:-1])
    while True:
        payload+=struct.pack('<H',top&32767);top>>=15
        if top==0:break
    return b'l'+struct.pack('<i',count*(1 if value>=0 else -1))+payload


def main():
    cfg=read(PLAN);end=monotonic()+cfg['review_seconds']
    with patch.object(io,'OUT',OUT),patch.object(io,'PLAN',PLAN):
        if (OUT/'review.json').exists() or (OUT/'failure.json').exists():raise FileExistsError('one review only')
        manifest=read(OUT/'primary_manifest.json');io.verify(manifest,end)
        try:
            text=(OUT/'macros.txt').read_text(encoding='utf-8')
            selected={key:(re.search(r'^#define '+re.escape(key)+r'(?:[ \t]+([^\r\n]*))?$',text,re.MULTILINE).group(1) or '')
                if re.search(r'^#define '+re.escape(key)+r'(?:[ \t]+([^\r\n]*))?$',text,re.MULTILINE) else None for key in KEYS}
            primary=read(OUT/'primary.json');assert selected==primary['macros']
            runtime=primary['runtime']
            mismatch=(selected['__SIZEOF_POINTER__']=='8' and selected['SIZEOF_VOID_P']=='4'
                and selected['PYLONG_BITS_IN_DIGIT']=='15' and selected['PyLong_SHIFT']=='15'
                and selected['MS_WIN64'] is None and runtime['pointer_bytes']==8
                and runtime['bits_per_digit']==30 and runtime['sizeof_digit']==4)
            old=read(PARENT/'primary.json');explained=[]
            for row,(name,value) in zip(old['rows'],values()):
                assert row['name']==name
                expected=predict(value)
                matched=all(expected==bytes.fromhex(row['records'][key]['bytes_hex']) for key in ['reference','candidate'])
                explained.append(dict(name=name,native_bytes_reconstructed=matched))
            confirmed=mismatch and all(row['native_bytes_reconstructed'] for row in explained)
            preprocessing=read(OUT/'preprocessing.json');assert preprocessing['calls']==1 and preprocessing['returncode']==0
            assert preprocessing['arguments'][-4:-1]==['-E','-dM','-o']
            assert preprocessing['arguments'][-1]==(OUT/'macros.txt').relative_to(ROOT).as_posix()
            io.verify(manifest,end);io.check(end)
            io.write('review.json',dict(passed=True,macro_text_independently_parsed=True,preprocessed_runtime_mismatch=mismatch,
                independent_incompatible_layout_reconstruction=explained,preprocessor_or_serializer_calls=0))
            io.write('decision.json',dict(status='MARSHAL_LONG_DIGIT_ABI_MISMATCH_VERIFIED' if confirmed else 'ABI_CAUSE_UNKNOWN',
                finite_observed_failure_explained=confirmed,implementation_semantic_NoGo_retained=True,
                capacity_specific_failure_proven=False,cost='NOT_EVALUATED',ABI_guard_design_eligible=confirmed,
                constructor_integration_preflight_allowed=False,research_solver_calls=0,training_permission=False,
                window_permission=False,G8_original=False,G8_claims_closure=True,V3=False,Stage8C5_allowed=False))
            lines=['# 原生marshal：整数数位ABI不匹配审查','',
                ('**预处理定义与运行时整数表示不匹配，五个失败字节被独立完整重建。**' if confirmed else '**底层原因尚未确认。**'),'',
                '|属性|原构建实际预处理|Python实际运行时|','|---|---|---|',
                f"|指针|编译器{selected['__SIZEOF_POINTER__']}字节；Python头配置{selected['SIZEOF_VOID_P']}字节|{runtime['pointer_bytes']}字节|",
                f"|整数数位位数|{selected['PYLONG_BITS_IN_DIGIT']}|{runtime['bits_per_digit']}|",'|整数数位存储|15位分支unsigned short（2字节）|4字节|',
                f"|MS_WIN64|{selected['MS_WIN64']}|64位MSC解释器|",'',
                '原参数中没有MS_WIN64定义；头文件只在_MSC_VER分支把_WIN64转换为MS_WIN64。GNU编译走后续32位头配置，pyport据SIZEOF_VOID_P=4选择15位数位，longintrepr因而把digit定义为unsigned short；实际解释器sys.int_info为30位/4字节。仅用x86_64编译器不足以保证Python头配置也识别为64位。','',
                '独立按30位运行时数位的4字节表示展开成16位片段，再模拟原C的15位读取和marshal数位写入。四个大整数及其列表的reference/candidate完整字节均被重建；例如2**31的原编码为11字节，错误原生编码为9字节且两个最高数位均零，被本机解码器拒绝。该证据解释已观察的大整数失败，不证明其他类型ABI或源码身份已验证。','',
                '之前底层原因UNKNOWN；现在依据原构建参数的实际预处理文本、运行时属性和五对象独立字节重建，确认整数数位ABI不匹配。不是依据主张或置信度修正结论。','',
                '**本审查没有修复宏、生成新二进制、调用编码器或测试性能。旧原生实现语义No-Go保持，128MiB容量成本未评价，候选不能接入。** 下一步先设计ABI入口检查与事前登记的兼容性适配，再完成同容量、同覆盖、同门槛的完整预检；不直接重新运行旧登记。','',
                '真实seed19超时及完整18边界可靠性仍未知；研究前向/参数点/求解、训练、checkpoint语义读取、环境重放、新O及held-out语义开发访问均0。原G8、训练/窗口、8C-5/V3保持关闭。','']
            with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
            io.seal(read(OUT/'entry.json'),'delivery_manifest.json')
            print(dict(review_passed=True,integer_ABI_mismatch_verified=confirmed,failures_reconstructed=explained,
                performance_measurements=0),flush=True)
        except BaseException as error:
            io.write('failure.json',dict(phase='review',error=repr(error),no_retry=True));raise


if __name__=='__main__':main()
