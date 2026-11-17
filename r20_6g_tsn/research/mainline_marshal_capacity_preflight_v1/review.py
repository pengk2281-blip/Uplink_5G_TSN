import hashlib
import marshal
from time import monotonic
from .common import OUT,PLAN,read,write,verify,check,seal
from .loader import load


def main():
    begin=monotonic();cfg=read(PLAN);end=begin+cfg['review_seconds'];entry=read(OUT/'primary_manifest.json');verify(entry,end)
    if (OUT/'failure.json').exists() or (OUT/'review.json').exists():raise FileExistsError('closed preflight')
    try:
        native=load();fixtures=[{'其他':(2**150,-0.,b'\x00\xff')},[['repeat']]*3,[['repeat'],['repeat'],['repeat']],
            {0:None,1:True,2:[1.,2.]},frozenset((3,7,9)),memoryview(b'independent-buffer'),
            compile('q=(1,2,3)','independent-synthetic','exec')]
        for value in fixtures:
            check(end);original=marshal.dumps(value,2);assert native.reference(value)==native.candidate(value)==original
        for depth in (997,999,1000):
            value=0
            for _ in range(depth):value={'v':value}
            results=[]
            for fn in (lambda x:marshal.dumps(x,2),native.reference,native.candidate):
                try:results.append(('PASS',fn(value)))
                except ValueError as error:results.append(('REJECT',type(error).__name__,str(error)))
            assert results[0]==results[1]==results[2]
        primary=read(OUT/'primary.json');rows=[]
        for row in primary['costs']:
            assert len(row['rounds'])==cfg['repetitions'];labels=['builtin','reference','candidate']
            for i,r in enumerate(row['rounds']):
                assert r['order']==labels[i%3:]+labels[:i%3]
                assert len({v['digest'] for v in r['records'].values()})==1
            med={kind:sorted(r['records'][kind]['seconds'] for r in row['rounds'])[2] for kind in labels}
            assert med==row['medians'];ratios={kind:med['candidate']/med[kind] for kind in labels[:2]}
            assert ratios==row['ratios'];passed=all(q<=cfg['candidate_to_baseline_median_max'] for q in ratios.values())
            assert passed==row['cost_gate_passed']
            assert len({v['output_sha256'] for v in row['memory']})==1
            assert all(v['traced_peak_bytes']>=v['traced_current_bytes']>=v['output_bytes'] for v in row['memory'])
            rows.append(dict(active_states=row['active_states'],medians=med,ratios=ratios,cost_gate_passed=passed))
        tests=primary['controls'];assert all(v['results']['builtin']==v['results']['reference']==v['results']['candidate'] for v in tests['cases'])
        assert len(tests['full_field_mutations'])==22 and all(len(set(v['digests']))==1 for v in tests['full_field_mutations'])
        for behavior in ('mutate','raise'):
            group=[v for v in tests['isolated_hooks'] if v['behavior']==behavior]
            assert len(group)==3 and all(v['events']==[dict(root_identity=True,root_type='dict',version=2)] for v in group)
            assert group[0]['result']==group[1]['result']==group[2]['result']
            if behavior=='mutate':
                body=marshal.dumps({'a':[1],'b':[999]},2);assert all(bytes.fromhex(v['result']['bytes_hex'])==body for v in group)
            else:assert group[0]['result']==dict(error_class='RuntimeError',error_message='synthetic audit denial')
        raw=(OUT/'marshal.original.c').read_text(encoding='utf-8');generated=(OUT/'binding_marshal2.c').read_text(encoding='utf-8')
        a=raw.index('static void\nw_complex_object(PyObject *v, char flag, WFILE *p)\n{');b=raw.index('static void\nw_decref_entry',a)
        assert raw[a:b] in generated and 'Py_BEGIN_ALLOW_THREADS' not in generated
        assert '(void)self; return binding_write_object(value, 2, 50);' in generated
        assert '(void)self; return binding_write_object(value, 2, 134217728);' in generated
        benefit=all(r['cost_gate_passed'] for r in rows);assert benefit==primary['cost_benefit']
        verify(entry,end);check(end)
        write('review.json',dict(passed=True,independent_fixtures=len(fixtures),independent_depth_controls=3,
            upstream_type_traversal_independently_checked=True,one_audit_and_hook_output_checked=True,
            frozen_all_timing_medians_recomputed=True,benchmark_not_repeated=True,shared_original_marshal_and_native_binary=True,
            primary_full_basis_coverage_inherited=True,seconds=monotonic()-begin))
        status='MARSHAL_CAPACITY_SYNTHETIC_PREFLIGHT_PASSED' if benefit else 'MARSHAL_CAPACITY_EQUIVALENT_COST_NO_GO'
        write('decision.json',dict(status=status,finite_byte_and_audit_equivalence=True,synthetic_cost_benefit=benefit,
            constructor_integration_preflight_allowed=benefit,research_registered=False,real_timeout_resolution='UNKNOWN',
            global_feasibility='UNKNOWN',training_permission=False,window_permission=False,
            G8_original=False,G8_claims_closure=True,V3=False,Stage8C5_allowed=False))
        lines=['# 原marshal2 writer：固定初始容量合成预检','',
            f'**{status}。有限输出/审计/失败对照通过；成本门槛{"通过" if benefit else "未通过"}。**','',
            '唯一差异是同一原writer的初始容量50字节→固定128MiB。原类型遍历、增长、深度、最终缩短与失败检查保留；reference与candidate共享同一适配代码。builtin作为本机独立对照，原解释器/绑定函数/构造器未改。','',
            '|active|builtin中位数秒|native reference秒|candidate秒|candidate/builtin|candidate/reference|',
            '|---|---:|---:|---:|---:|---:|']
        for r in rows:
            m=r['medians'];q=r['ratios'];lines.append(f"|{r['active_states']}|{m['builtin']:.6f}|{m['reference']:.6f}|{m['candidate']:.6f}|{q['builtin']:.4f}|{q['reference']:.4f}|")
        lines.extend(['',f"每控制固定5组三路径测量，轮转顺序；{len(tests['cases'])}个类型/编码/拒绝案例、22个完整字段变化及末张量/metadata变化对照通过。6个独立hook子进程均保持一个根对象/version=2审计事件，事件修改及异常传播与builtin一致。独立另核7个不同对象和3个深度边界；仍是有限覆盖，不宣称所有可序列化对象域已形式证明。",'',
            '## 内存代价','', '|active|builtin可追踪峰值MiB|reference峰值MiB|candidate峰值MiB|','|---|---:|---:|---:|'])
        for r in primary['costs']:
            p={v['mode']:v['traced_peak_bytes']/2**20 for v in r['memory']};lines.append(f"|{r['active_states']}|{p['builtin']:.3f}|{p['reference']:.3f}|{p['candidate']:.3f}|")
        lines.extend(['',
            '预分配增加可追踪临时峰值，尤其小输入；不是免费优化。上表只测输入外的序列化可追踪分配，不是进程RSS或真实研究峰值。资源耗尽时可能更早失败，不能宣称OOM接受域完全等同或自动提高研究内存预算。', '',
            ('候选通过本次两个固定合成控制的双基线≤0.90门槛，具备下一轮独立构造器接入预检条件。尚未接入，没有真实研究求解，不证明seed19超时已解除。' if benefit else
             '候选未同时通过两个规模/双基线的事前≤0.90门槛。计算收益No-Go，不接入、不改容量/门槛、不重测；有限字节相同不替代成本准入。'), '',
            '官方源及LICENSE按URL/大小/SHA256封存；同一已封存GCC和本机Python头文件/import library/DLL绑定。上游适配正确性依赖有限builtin对照，不冒充Anaconda源码身份已认证。独立复核共享同一native二进制和Python基础实现，主全部fixture覆盖继承，性能不重复测量。', '',
            '来源：[CPython v3.10.20 marshal.c](https://github.com/python/cpython/blob/v3.10.20/Python/marshal.c)。','',
            '**无研究前向/参数点/求解、训练、模型保存、环境重放、新O或held-out语义读取。G8_original=false、G8_claims_closure=true；训练/窗口、8C-5/V3保持关闭。**',''])
        with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
        seal(read(OUT/'entry.json'),'delivery_manifest.json');print(dict(status=status,ratios=[r['ratios'] for r in rows]),flush=True)
    except BaseException as error:
        write('failure.json',dict(phase='review',error=repr(error),no_retry=True));raise


if __name__=='__main__':main()
