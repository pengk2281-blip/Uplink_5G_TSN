import hashlib
import struct
from time import monotonic
from unittest.mock import patch
from .common import ROOT,OLD,OUT,PLAN,read,values
from ..mainline_marshal_capacity_preflight_v1 import common as io


def encode(value):
    if isinstance(value,list):return b'['+struct.pack('<i',len(value))+b''.join(encode(v) for v in value)
    if -2**31<=value<2**31:return b'i'+struct.pack('<i',value)
    n=abs(value);digits=[]
    while n:digits.append(n%32768);n//=32768
    return b'l'+struct.pack('<i',len(digits)*(1 if value>=0 else -1))+b''.join(struct.pack('<H',d) for d in digits)


def decode(body,pos=0):
    tag=body[pos:pos+1];pos+=1;n=struct.unpack_from('<i',body,pos)[0];pos+=4
    if tag==b'i':return n,pos
    if tag==b'l':
        digits=[struct.unpack_from('<H',body,pos+2*i)[0] for i in range(abs(n))]
        assert all(d<32768 for d in digits)
        return (1 if n>=0 else -1)*sum(d*32768**i for i,d in enumerate(digits)),pos+2*abs(n)
    assert tag==b'[';items=[]
    for _ in range(n):value,pos=decode(body,pos);items.append(value)
    return items,pos


def main():
    cfg=read(PLAN);end=monotonic()+cfg['review_seconds']
    with patch.object(io,'OUT',OUT),patch.object(io,'PLAN',PLAN):
        if (OUT/'review.json').exists() or (OUT/'failure.json').exists():raise FileExistsError('one review only')
        manifest=read(OUT/'primary_manifest.json');io.verify(manifest,end)
        try:
            primary=read(OUT/'primary.json');assert len(primary['rows'])==5;checked=[]
            for row,(name,value) in zip(primary['rows'],values()):
                assert row['name']==name and row['input_repr']==repr(value)
                bodies={key:bytes.fromhex(record['bytes_hex']) for key,record in row['records'].items()}
                assert encode(value)==bodies['builtin']
                for key,body in bodies.items():
                    actual,used=decode(body);assert used==len(body) and repr(actual)==row['records'][key]['decoded_repr']
                    assert hashlib.sha256(body).hexdigest()==row['records'][key]['sha256'] and len(body)==row['records'][key]['length']
                assert row['reference_equals_candidate']==(bodies['reference']==bodies['candidate'])
                assert row['builtin_equals_candidate']==(bodies['builtin']==bodies['candidate'])
                first=next((i for i,(a,b) in enumerate(zip(bodies['builtin'],bodies['candidate'])) if a!=b),
                    min(len(bodies['builtin']),len(bodies['candidate'])) if len(bodies['builtin'])!=len(bodies['candidate']) else None)
                assert first==row['first_difference'];checked.append(dict(name=name,passed=True))
            build=read(OLD/'build.json');assert build['passed'] and build['compiler_attempts']==1
            args=build['arguments'];relative=[(OLD/'binding_marshal2.c').relative_to(ROOT).as_posix(),(OLD/'_binding_marshal2.pyd').relative_to(ROOT).as_posix()]
            assert relative[0] in args and args[args.index('-o')+1]==relative[1]
            cfg_old=read(ROOT/'r20_6g_tsn/configs/mainline_marshal_capacity_recovery_v1_3.json')
            assert [args[i+1] for i,a in enumerate(args) if a=='-B']==cfg_old['relative_link_prefixes']
            raw=(OLD/'marshal.original.c').read_text(encoding='utf-8');generated=(OLD/'binding_marshal2.c').read_text(encoding='utf-8')
            for left,right in [('static int\nw_reserve(WFILE *p, Py_ssize_t needed)','static void\nw_string'),
                ('static void\nw_complex_object(PyObject *v, char flag, WFILE *p)\n{','static void\nw_decref_entry')]:
                a=raw.index(left);b=raw.index(right,a);assert raw[a:b] in generated
            assert 'Py_BEGIN_ALLOW_THREADS' not in generated
            common=all(r['reference_equals_candidate'] for r in primary['rows'])
            io.verify(manifest,end);io.check(end)
            io.write('review.json',dict(passed=True,independent_integer_arithmetic_cases=checked,
                independent_raw_byte_decode=True,no_native_calls_or_performance_repeated=True,
                original_growth_and_type_traversal_verbatim=True,actual_link_arguments_reviewed=True))
            io.write('decision.json',dict(status='NATIVE_MARSHAL_BYTE_EQUIVALENCE_NO_GO',
                integer_counterexample_verified=True,reference_candidate_equal_in_audit=common,
                capacity_specific_failure_proven=False,underlying_cause='UNKNOWN',
                scientific_cost_verdict='NOT_EVALUATED',constructor_integration_preflight_allowed=False,
                full_fields_audit_depth_overflow_controls='NOT_EVALUATED_AFTER_EARLY_STOP',
                original_failed_preflight_closed=True,research_solver_calls=0,training_permission=False,
                window_permission=False,G8_original=False,G8_claims_closure=True,V3=False,Stage8C5_allowed=False))
            lines=['# 原生marshal容量候选：一致性No-Go','',
                '**大整数反例已独立复核，原生替代不准入。成本尚未测量，不能写成成本No-Go。**','',
                '|诊断对象|原builtin字节数|原生reference字节数|容量candidate字节数|首差异偏移|原生两路径相同|',
                '|---|---:|---:|---:|---:|---|']
            for row in primary['rows']:
                r=row['records'];lines.append(f"|{row['name']}|{r['builtin']['length']}|{r['reference']['length']}|{r['candidate']['length']}|{row['first_difference']}|{row['reference_equals_candidate']}|")
            lines.extend(['',
                '主预检一次编译成功，在long_integers类型检查停止。5个固定失败诊断对象各三路径一次，完整小字节、SHA256、首差异及解码保留于primary.json；复核以15位数位和小端规则独立重建原编码并解析结果，不再次调用原生编码器或测量性能。','',
                ('reference和candidate在五个固定诊断对象中逐位相同，均与本机builtin存在差异。因此差异已经出现在共同的原生参考实现，不能归咎于128MiB初始容量；复制同版本上游writer并不证明与本机解释器等价。' if common else
                 'reference与candidate也存在差异；不能将失败简单归于一项设置。完整原始字节保留，原因尚未确定。'),'底层源适配/编译器/ABI原因当前UNKNOWN；不能因版本号一致就断言源码身份或ABI正确。没有根据失败修补类型规则、删除大整数覆盖、换容量或继续计时。','',
                '原完整字段变化、审计钩子、深度与增长反例尚未执行，完整安全一致性和性能收益均未通过。原构造器/解释器/全局marshal/摘要函数未修改，候选未接入。固定128MiB预分配的内存代价也未完成测量。','',
                '此前DNS、定位字符串和两类链接路径失败分别保留、收尾并绑定；只有v1.3进入原生类型检查。各失败登记均未恢复。本收尾也不恢复停止的主预检。','',
                '**无新研究前向/参数点/求解、训练、checkpoint语义读取、环境重放、新O或held-out语义开发访问。真实seed19超时、完整18边界可靠性未知；G8_original=false、G8_claims_closure=true，训练/窗口、8C-5/V3关闭。**',''])
            with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
            io.seal(read(OUT/'entry.json'),'delivery_manifest.json')
            print(dict(review_passed=True,status='NATIVE_MARSHAL_BYTE_EQUIVALENCE_NO_GO',cost='NOT_EVALUATED',
                reference_candidate_equal=common),flush=True)
        except BaseException as error:
            io.write('failure.json',dict(phase='review',error=repr(error),no_retry=True));raise


if __name__=='__main__':main()
