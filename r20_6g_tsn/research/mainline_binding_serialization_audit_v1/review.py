"""Independent BytesIO reconstruction and frozen arithmetic; no retiming."""
import gc
import hashlib
import io
import marshal
from statistics import median
from time import monotonic
import torch
from .common import OUT,PLAN,read,write,verify,check,seal
from ..mainline_binding_copy_preflight_v1.fixtures import full_basis
from ..mainline_binding_guard_repair_v1_1.constructor import full_fields


def main():
    begin=monotonic();cfg=read(PLAN);end=begin+cfg['review_seconds'];entry=read(OUT/'primary_manifest.json');verify(entry,end)
    if (OUT/'failure.json').exists() or (OUT/'review.json').exists():raise FileExistsError('closed audit')
    try:
        primary=read(OUT/'primary.json');rows=[];torch.set_num_threads(1)
        for row in primary['costs']:
            check(end);c=full_basis(cfg['states'],row['active_states'],cfg['parameters']);fields=full_fields(c)
            expected=marshal.dumps(fields,2);sink=io.BytesIO();sink.write(b'{')
            reference=row['rounds'][-1]['fields'];order=list(fields)
            for key,value in fields.items():
                part=io.BytesIO();marshal.dump((key,value),part,2);encoded=part.getvalue()
                assert encoded[:5]==bytes((40,2,0,0,0))
                body=encoded[5:];record=next(v for v in reference if v['field']==key)
                assert len(body)==record['bytes'] and hashlib.sha256(body).hexdigest()==record['sha256']
                sink.write(body)
            sink.write(b'0');assert sink.getvalue()==expected
            assert len(row['rounds'])==cfg['repetitions']
            for i,r in enumerate(row['rounds']):
                assert r['order']==(['whole','split'] if i%2==0 else ['split','whole'])
                assert [v['field'] for v in r['fields']]==order
                assert r['whole_bytes']==len(expected) and r['whole_sha256']==hashlib.sha256(expected).hexdigest()
                assert r['split_encoding_seconds']==sum(v['seconds'] for v in r['fields'])
            assert row['whole_median_seconds']==sorted(r['whole_seconds'] for r in row['rounds'])[1]
            for key in fields:
                assert row['field_median_seconds'][key]==sorted(next(v['seconds'] for v in r['fields'] if v['field']==key) for r in row['rounds'])[1]
                assert row['field_bytes'][key]==next(v['bytes'] for v in reference if v['field']==key)
            mem=row['memory'];assert mem['traced_peak_bytes']>=mem['traced_current_bytes']>=len(expected)
            assert mem['traced_excess_over_output_bytes']==mem['traced_peak_bytes']-len(expected)
            assert sum(row['field_bytes'].values())+2==len(expected)
            rows.append(dict(active_states=row['active_states'],full_bytes_equal=True,all_field_bytes_and_hashes_equal=True,
                independent_timing_arithmetic=True,trace_arithmetic_verified_not_remeasured=True))
            del expected,sink,part,encoded,body,fields,c;gc.collect()
        depth=primary['controls']['depth_counterexample']['depth'];value=0
        for _ in range(depth):value=[value]
        outcome=[]
        for x in ({'v':value},value,('v',value)):
            try:marshal.dumps(x,2);outcome.append('PASS')
            except ValueError:outcome.append('ValueError')
        assert outcome==['ValueError','PASS','ValueError']
        probes=primary['controls']['isolated_audit_probes']
        assert probes[0]['audit_events']==[dict(type='dict',version=2)]
        assert probes[1]['audit_events']==[dict(type='tuple',version=2)]*2
        assert probes[0]['data_after']=={'a':[1],'b':[2]} and probes[1]['data_after']=={'a':[1],'b':[999]}
        old=marshal.dumps({'a':[1],'b':[2]},2);new=marshal.dumps({'a':[1],'b':[999]},2)
        assert bytes.fromhex(probes[0]['body_hex'])==old and bytes.fromhex(probes[1]['body_hex'])==new
        verify(entry,end);check(end)
        write('review.json',dict(passed=True,cells=rows,seconds=monotonic()-begin,
            inherited_fixtures_and_full_fields_shared=True,independent_BytesIO_reconstruction=True,
            performance_and_memory_not_remeasured=True,depth_and_hook_payload_independently_checked=True))
        eligibility=[r['whole_median_seconds']/median(v['split_encoding_seconds'] for v in r['rounds']) for r in primary['costs']]
        capacity=all(q>=cfg['whole_to_field_encoding_median_min_for_capacity_candidate'] for q in eligibility)
        write('decision.json',dict(status='SERIALIZATION_DIAGNOSIS_PASSED',python_chunked_replacement='NO_GO_AUDIT_AND_SNAPSHOT',
            whole_to_field_encoding_ratios=eligibility,capacity_candidate_eligible=capacity,
            selected_next_candidate=('native marshal2 writer with prospective fixed initial capacity; preserve one traversal and audit event' if capacity else None),
            native_candidate_implemented=False,native_cost_benefit='UNKNOWN',real_timeout_resolution='UNKNOWN',
            original_digest_unchanged=True,training_permission=False,window_permission=False,
            G8_original=False,G8_claims_closure=True,V3=False,Stage8C5_allowed=False))
        lines=['# 完整绑定：序列化字段、内存与反例','',
            '**固定字段分解及独立字节重构通过。直接Python分块存在审计与快照反例，不能作为校验替代。**','',
            '|控制active|完整marshal中位数秒|metadata字段中位数秒|batch字段中位数秒|derived字段中位数秒|输出MiB|可追踪峰值MiB|',
            '|---|---:|---:|---:|---:|---:|---:|']
        for r in primary['costs']:
            d=r['field_median_seconds'];m=r['memory']
            lines.append(f"|{r['active_states']}|{r['whole_median_seconds']:.6f}|{d['metadata']:.6f}|{d['batch']:.6f}|{d['derived']:.6f}|{m['output_bytes']/2**20:.3f}|{m['traced_peak_bytes']/2**20:.3f}|")
        lines.extend(['',
            '每控制固定3轮，仅诊断原序列化；没有重测前缀复制候选。逐字段tuple包装的编码拼接与原完整marshal字节逐位一致，各字段字节量、摘要、顺序及中位数由另一种BytesIO路径复核。字段合计不等于原完整writer中各字段的独占成本，不能用相差时间直接指认内部分配器。', '',
            '临时内存观察只覆盖tracemalloc可追踪分配，输入在追踪前构造；不等于进程RSS或全部原生分配。它与对应上游writer的渐进扩容机制共同支持继续检查缓冲增长，尚不能确定本机二进制的每一次重分配或实际复制耗时。', '',
            f"深度{depth}的合成嵌套value独立序列化成功，但置于原dict中拒绝；tuple包装恢复原根深度。这说明不能直接逐value编码。更强反例是分块有多个审计事件，回调可在块间改变下一字段；原一次编码输出b=[2]，分块输出b=[999]，两个摘要不同。没有并发线程也能破坏相同快照。", '',
            '本机marshal.dump只调用一次write。对应上游同版本实现也先生成完整字符串，再调用file.write，因此直接换dump接口不是流式缓冲修复。上游源码不是已证明与Anaconda本机二进制逐位相同的源码。', '',
            (f'两个完整/字段编码中位数比例为{eligibility[0]:.4f}/{eligibility[1]:.4f}，通过事前1.20定位门槛。下一项只选择原完整marshal2 writer的固定初始容量候选：保持一次遍历、一个原marshal.dumps审计边界、原深度/类型/失败语义及完整输出字节，只改变初始缓冲容量。先冻结独立实现、编译依赖、反例和合成成本门槛；本审查没有实现或准入该候选，不修改解释器或原构造器。容量收益、超额峰值和本机可用性均待验证，不能因缓冲峰值高就认定一定提速。' if capacity else
             f'完整/字段编码中位数比例为{eligibility[0]:.4f}/{eligibility[1]:.4f}，未同时达到事前1.20定位门槛；本轮不选择容量修复，不根据结果放宽门槛或继续试探。'), '',
            '源码依据：[CPython v3.10.20 marshal.c](https://github.com/python/cpython/blob/v3.10.20/Python/marshal.c)，w_reserve、PyMarshal_WriteObjectToString与marshal_dump_impl。', '',
            '**无新研究前向/参数点/求解、训练、环境重放、新O或checkpoint语义读取。G8_original=false、G8_claims_closure=true；训练/窗口、8C-5/V3继续关闭。**',''])
        with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
        seal(read(OUT/'entry.json'),'delivery_manifest.json')
        print(dict(review_passed=True,python_chunked_rejected=True,capacity_candidate_eligible=capacity,ratios=eligibility),flush=True)
    except BaseException as error:
        write('failure.json',dict(phase='review',error=repr(error),no_retry=True));raise


if __name__=='__main__':main()
