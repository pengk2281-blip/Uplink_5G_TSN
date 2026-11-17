"""Separate expected-byte assembly and independently recomputed cost decision."""
import hashlib
import io
import marshal
from statistics import median
from time import monotonic
import numpy as np
import torch
from .digest import tree_digest
from .common import OUT,PLAN,read,write,verify,check,seal


def expected(value):
    sink=io.BytesIO();sink.write(b'full-binary-tree-sha256-v1\x00');marshal.dump(value,sink,2)
    return hashlib.new('sha256',sink.getvalue()).hexdigest()


def main():
    begin=monotonic();cfg=read(PLAN);end=begin+cfg['review_seconds'];entry=read(OUT/'primary_manifest.json');verify(entry,end)
    if (OUT/'failure.json').exists() or (OUT/'review.json').exists():raise FileExistsError('closed preflight')
    try:
        cases=[{'x':(-0.,2**100,b'complete'),'中文':[1,True,None]},[float('-inf'),complex(-0.,4)],
            ['a','b','c'],[['a']]*2,{'b':2,'a':1},(),b'full-read'*1100]
        for value in cases:check(end);assert tree_digest(value)==expected(value)
        independent=np.array([[0.,-0.,float('inf')],[1.,2.,3.]],dtype=np.float64)[:,::-1]
        numerical=[('NumpyArray','ndarray',str(independent.dtype),independent.shape,independent.tobytes()),
            ('TorchTensor','Tensor','torch.float64',(2,3),'cpu',np.ascontiguousarray(independent).tobytes())]
        for value in numerical:assert tree_digest(value)==expected(value)
        assert tree_digest([0.])!=tree_digest([-0.])
        assert tree_digest([True])!=tree_digest([1])
        assert tree_digest([['a']]*2)==tree_digest([['a'],['a']])
        assert tree_digest({'a':1,'b':2})!=tree_digest({'b':2,'a':1})
        primary=read(OUT/'primary.json');rows=[]
        for row in primary['costs']:
            assert len(row['pairs'])==cfg['paired_repetitions']
            old=[];new=[];digests=[]
            for i,pair in enumerate(row['pairs']):
                assert pair['order']==(['original','candidate'] if i%2==0 else ['candidate','original'])
                assert pair['original']['digest']==pair['candidate']['digest']
                old.append(pair['original']['seconds']);new.append(pair['candidate']['seconds']);digests.append(pair['candidate']['digest'])
            assert len(set(digests))==1
            om=sorted(old)[len(old)//2];cm=sorted(new)[len(new)//2];ratio=cm/om
            assert om==row['original_median_seconds'] and cm==row['candidate_median_seconds'] and ratio==row['ratio']
            passed=ratio<=cfg['candidate_to_original_median_max'];assert passed==row['cost_gate_passed']
            rows.append(dict(active_states=row['active_states'],ratio=ratio,cost_gate_passed=passed))
        fields=primary['controls']['full_basis_fields'];mut=primary['controls']['field_mutations']
        assert fields==sorted(v['field'] for v in mut)
        baseline=primary['controls']['original_digest']
        assert all(v['original_changed']==v['candidate_changed']!=baseline for v in mut)
        assert all(v.get('original')==v.get('candidate') for v in primary['controls']['cases'])
        benefit=all(r['cost_gate_passed'] for r in rows);assert benefit==primary['cost_benefit']
        verify(entry,end);check(end)
        write('review.json',dict(passed=True,costs=rows,independent_plain_tree_cases=len(cases),independent_numerical_token_cases=len(numerical),
            original_bytes_assembled_by_marshal_dump=True,decision_recomputed_from_all_frozen_pairs=True,
            shared_Python_marshal_and_SHA256=True,primary_fixture_coverage_inherited_not_independently_recreated=True,
            no_repeated_benchmark=True,seconds=monotonic()-begin))
        status='EXACT_DIGEST_COPY_PREFLIGHT_PASSED' if benefit else 'EXACT_DIGEST_EQUIVALENT_COST_NO_GO'
        write('decision.json',dict(status=status,exact_digest_equivalence=True,synthetic_cost_benefit=benefit,
            constructor_integration_allowed=benefit,research_registered=False,real_timeout_resolution='UNKNOWN',
            original_function_unchanged=True,training_permission=False,window_permission=False,
            G8_original=False,G8_claims_closure=True,V3=False,Stage8C5_allowed=False))
        lines=['# 完整绑定摘要：前缀复制消除合成预检','',f'**{status}。摘要保持通过；合成整体成本门槛{"通过" if benefit else "未通过"}。**','',
            '唯一候选保留原完整marshal2字节与SHA256摘要，分块输入前缀和完整字节，避免原拼接复制。原token/full_fields、每次全量扫描及原函数保持；候选未接入构造器。','',
            '|控制|原完整绑定中位数秒|候选中位数秒|候选/原|冻结≤0.90门槛|','|---|---:|---:|---:|---|']
        for row in primary['costs']:
            lines.append(f"|7680状态 / active={row['active_states']}|{row['original_median_seconds']:.6f}|{row['candidate_median_seconds']:.6f}|{row['ratio']:.4f}|{row['cost_gate_passed']}|")
        lines.extend(['',f"固定每控制5对测量，交替顺序；{len(primary['controls']['cases'])}个类型/异常控制及{len(mut)}个完整字段变化检查通过。末张量字节及末metadata记录变化继续改变摘要；全部记录及计时中位数独立复核。",'',
            '独立期望值使用marshal.dump及独立字节组合，另有7个不同普通树和2个数值token控制；仍共享Python marshal及SHA256实现。原主fixture全部字段覆盖继承，没有宣称另一套完整构造器独立复核。','',
            '序列化字节流相同，同一SHA256连续输入prefix和body等于输入它们的串接，因此不改变数值、digest类型域或字段保护。性能证据只对应这些固定合成对象，不能解释真实binary_binding内部占比，不能直接预测seed19能否返回。','',
            ('候选具备下一轮独立构造器接入预检条件；未登记研究求解，不能跳过接入检查或恢复旧登记。' if benefit else
             '虽然内存复制减少，当前两个完整绑定控制未同时达到事前成本门槛。该候选成本No-Go，不接入、不重测、不改门槛。本次负结果不能说明全部完整绑定优化无效。'),'',
            '**无研究前向、参数点、求解、训练或模型保存。G8_original=false、G8_claims_closure=true；训练/窗口、8C-5/V3保持关闭。**',''])
        with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
        seal(read(OUT/'entry.json'));print(dict(status=status,ratios=[r['ratio'] for r in rows]),flush=True)
    except BaseException as error:
        write('failure.json',dict(phase='review',error=repr(error),no_retry=True));raise


if __name__=='__main__':main()
