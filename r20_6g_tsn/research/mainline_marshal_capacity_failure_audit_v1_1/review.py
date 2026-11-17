import hashlib
import struct
from time import monotonic
from unittest.mock import patch
from .common import ROOT,OLD,OUT,PLAN,read,values
from ..mainline_marshal_capacity_failure_audit_v1.review import encode
from ..mainline_marshal_capacity_preflight_v1 import common as io


def parse(body,pos=0):
    tag=body[pos:pos+1];pos+=1;n=struct.unpack_from('<i',body,pos)[0];pos+=4
    if tag==b'i':return n,pos,True
    if tag==b'l':
        digits=[struct.unpack_from('<H',body,pos+2*i)[0] for i in range(abs(n))]
        assert all(d<32768 for d in digits)
        normal=not digits or digits[-1]!=0
        value=(1 if n>=0 else -1)*sum(d*32768**i for i,d in enumerate(digits))
        return value,pos+2*abs(n),normal
    assert tag==b'[';items=[];normal=True
    for _ in range(n):value,pos,item_normal=parse(body,pos);items.append(value);normal=normal and item_normal
    return items,pos,normal


def main():
    cfg=read(PLAN);end=monotonic()+cfg['review_seconds']
    with patch.object(io,'OUT',OUT),patch.object(io,'PLAN',PLAN):
        if (OUT/'review.json').exists() or (OUT/'failure.json').exists():raise FileExistsError('one review only')
        manifest=read(OUT/'primary_manifest.json');io.verify(manifest,end)
        try:
            primary=read(OUT/'primary.json');assert len(primary['rows'])==cfg['diagnostic_objects'];checks=[]
            for row,(name,value) in zip(primary['rows'],values()):
                assert row['name']==name and row['input_repr']==repr(value)
                bodies={key:bytes.fromhex(record['bytes_hex']) for key,record in row['records'].items()}
                assert encode(value)==bodies['builtin']
                results={}
                for key,body in bodies.items():
                    actual,used,normal=parse(body);assert used==len(body)
                    record=row['records'][key];assert hashlib.sha256(body).hexdigest()==record['sha256'] and len(body)==record['length']
                    if normal:assert record['decoder']==dict(status='PASS',decoded_repr=repr(actual))
                    else:assert record['decoder']==dict(status='REJECT',error_class='ValueError',error_message='bad marshal data (unnormalized long data)')
                    results[key]=dict(normalized=normal,arithmetic_value_repr=repr(actual))
                assert row['reference_equals_candidate']==(bodies['reference']==bodies['candidate'])
                assert row['builtin_equals_candidate']==(bodies['builtin']==bodies['candidate'])
                first=next((i for i,(a,b) in enumerate(zip(bodies['builtin'],bodies['candidate'])) if a!=b),
                    min(len(bodies['builtin']),len(bodies['candidate'])) if len(bodies['builtin'])!=len(bodies['candidate']) else None)
                assert first==row['first_difference'];checks.append(dict(name=name,parse=results))
            build=read(OLD/'build.json');assert build['passed'] and build['compiler_attempts']==1
            args=build['arguments'];assert (OLD/'binding_marshal2.c').relative_to(ROOT).as_posix() in args
            assert args[args.index('-o')+1]==(OLD/'_binding_marshal2.pyd').relative_to(ROOT).as_posix()
            old_cfg=read(ROOT/'r20_6g_tsn/configs/mainline_marshal_capacity_recovery_v1_3.json')
            assert [args[i+1] for i,a in enumerate(args) if a=='-B']==old_cfg['relative_link_prefixes']
            raw=(OLD/'marshal.original.c').read_text(encoding='utf-8');generated=(OLD/'binding_marshal2.c').read_text(encoding='utf-8')
            for left,right in [('static int\nw_reserve(WFILE *p, Py_ssize_t needed)','static void\nw_string'),
                ('static void\nw_complex_object(PyObject *v, char flag, WFILE *p)\n{','static void\nw_decref_entry')]:
                a=raw.index(left);b=raw.index(right,a);assert raw[a:b] in generated
            common=all(r['reference_equals_candidate'] for r in primary['rows']);mismatches=sum(not r['builtin_equals_candidate'] for r in primary['rows'])
            rejected=sum(v['decoder']['status']=='REJECT' for r in primary['rows'] for k,v in r['records'].items() if k!='builtin')
            io.verify(manifest,end);io.check(end)
            io.write('review.json',dict(passed=True,independent_base32768_byte_reconstruction=True,
                independent_normalization_and_decode_checks=checks,native_or_builtin_encoding_calls=0,
                actual_build_and_verbatim_growth_traversal_reviewed=True,performance_repeated=False))
            io.write('decision.json',dict(status='NATIVE_MARSHAL_BYTE_EQUIVALENCE_NO_GO',integer_counterexample_verified=True,
                mismatch_cases=mismatches,native_decoder_rejections=rejected,reference_candidate_equal_in_audit=common,
                capacity_specific_failure_proven=False,underlying_ABI_or_compiler_cause='UNKNOWN',scientific_cost_verdict='NOT_EVALUATED',
                constructor_integration_preflight_allowed=False,full_fields_audit_depth_overflow_controls='NOT_EVALUATED_AFTER_EARLY_STOP',
                original_failed_preflight_and_failed_audit_closed=True,training_permission=False,window_permission=False,
                G8_original=False,G8_claims_closure=True,V3=False,Stage8C5_allowed=False))
            lines=['# 原生marshal容量候选：大整数一致性No-Go','',
                '**原生参考和容量候选未保持本机原编码；不准入接入。性能未测，不能写成成本No-Go。**','',
                '|固定对象|builtin字节数|reference字节数|candidate字节数|首差异偏移|candidate解码|','|---|---:|---:|---:|---:|---|']
            for row in primary['rows']:
                r=row['records'];lines.append(f"|{row['name']}|{r['builtin']['length']}|{r['reference']['length']}|{r['candidate']['length']}|{row['first_difference']}|{r['candidate']['decoder']['status']}|")
            lines.extend(['',f'{mismatches}/5固定诊断对象与builtin不同，原生两路径解码拒绝合计{rejected}/10。原始字节和SHA256先保存，再显式捕获解码拒绝；独立以15位数位及小端规则重建builtin字节，并解析原生字节检查最高数位非零条件。复核没有重新调用任何编码器或重复性能测量。','',
                ('reference与candidate在五对象中逐位相同，共同输出已与builtin不同。因此不能归咎于128MiB容量；共同原生实现与本机解释器不兼容。' if common else '原生两路径也存在差异，失败原因仍须进一步定位。'),
                '底层ABI/编译定义原因UNKNOWN。同版本上游writer复制及有限小整数通过不足以证明完整编码等价；不能以研究fixture可能没有大整数为由删除覆盖。','',
                'v1.3一次编译成功后在原long_integers控制停止。字段变化、审计/深度/增长控制和成本尚未执行；语义与性能均未准入。此前DNS、定位字符串和链接路径失败保留；首收尾因未捕获原生解码拒绝停止，代码和失败也保留，本次仅修正失败记录方式。所有旧登记均未恢复。','',
                '原解释器、全局marshal、原SHA前缀/摘要及构造器未修改，候选未接入。下一步仅可只读定位本机整数表示与原生编译定义，建立可验证兼容性依据后才能另评估实现；不凭失败结果直接调容量或重测。','',
                '**研究前向/参数点/求解、训练、checkpoint语义读取、环境重放、新O或held-out语义开发访问均0。seed19超时解除及全18边界可靠纠错未知；原G8、训练/窗口、8C-5/V3关闭。**',''])
            with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
            io.seal(read(OUT/'entry.json'),'delivery_manifest.json')
            print(dict(review_passed=True,status='NATIVE_MARSHAL_BYTE_EQUIVALENCE_NO_GO',mismatches=mismatches,
                native_decoder_rejections=rejected,reference_candidate_equal=common,performance_measurements=0),flush=True)
        except BaseException as error:
            io.write('failure.json',dict(phase='review',error=repr(error),no_retry=True));raise


if __name__=='__main__':main()
