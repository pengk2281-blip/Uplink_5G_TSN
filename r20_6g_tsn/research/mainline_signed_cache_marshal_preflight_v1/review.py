import hashlib
import marshal
from time import monotonic
from statistics import median
import numpy as np
import torch
from .common import *
from .numeric import cache_hash
from ..mainline_marshal_abi_guard_preflight_v1_1.loader import load

def own(v):
    # Independently spell out the original full token domain and dictionary order.
    out={}
    for k,x in v.items():
        if k=='hash':continue
        if isinstance(x,torch.Tensor):
            a=x.detach().cpu().contiguous()
            out[k]=('TorchTensor',type(x).__name__,str(a.dtype),tuple(a.shape),str(x.device),a.numpy().tobytes())
        elif isinstance(x,np.ndarray):out[k]=('NumpyArray',type(x).__name__,str(x.dtype),x.shape,x.tobytes())
        else:out[k]=('PlainValue',x)
    return hashlib.sha256(b'full-binary-tree-sha256-v1\0'+marshal.dumps(out,2)).hexdigest()

def main():
    begin=monotonic();cfg=read(PLAN);end=begin+cfg['review_seconds'];e=read(OUT/'entry.json')
    pm=read(OUT/'primary_manifest.json');verify(pm['bindings'],pm['external']);p=read(OUT/'primary.json');assert p['passed']
    module=load();names=[]
    for dtype in ('float64','float32','int64','int16','bool'):
        for shape in ((0,7),(1,2305),(19,23)):
            a=(np.arange(np.prod(shape)).reshape(shape)%7).astype(dtype)
            for transpose in (False,True):
                limits(end);v=dict(detail={'last':(-2**401,complex(-0.,-1),[True,None])},J=a.T if transpose else a,key=b'\x00k')
                expected=own(v);assert cache_hash(v,module.candidate)==expected
                v['hash']='forged';assert cache_hash(v,module.candidate)==expected
                v['key']=b'\x00K';assert cache_hash(v,module.candidate)==own(v)!=expected
                names.append(f'{dtype}_{shape}_{transpose}_tokens_hash_key')
    v={'theta':torch.arange(14,dtype=torch.float64)[::2],'J':np.zeros((3,2305))}
    a=cache_hash(v,module.candidate);v['theta'][-1]+=1
    assert a!=own(v)==cache_hash(v,module.candidate);names.append('noncontiguous_tensor_last_element_mutation')
    v={'J':np.array([0.,-0.])};a=own(v);v['J'][1]=0.
    assert a!=cache_hash(v,module.candidate)==own(v);names.append('signed_zero_bytes_preserved')
    v={'J':np.arange(6,dtype=np.int64)};a=own(v);v['J']=v['J'].view(np.float64)
    assert a!=cache_hash(v,module.candidate)==own(v);names.append('same_bytes_different_dtype_detected')
    a=own(v);v['J']=v['J'].reshape(2,3)
    assert a!=cache_hash(v,module.candidate)==own(v);names.append('same_bytes_different_shape_detected')
    a=own(v);v['added_field']='bound'
    assert a!=cache_hash(v,module.candidate)==own(v);names.append('new_field_detected')
    ratios=[]
    assert [v['rows'] for v in p['timing']]==cfg['rows']
    for v in p['timing']:
        assert (v['columns'],v['states'],v['J_bytes'])==(2305,7680,v['rows']*2305*8)
        assert len(v['batches'])==cfg['rounds']
        ref=median(b['reference'] for b in v['batches']);cand=median(b['candidate'] for b in v['batches'])
        assert (ref,cand,cand/ref)==(v['reference_median_seconds'],v['candidate_median_seconds'],v['ratio'])
        ratios.append(cand/ref)
    names.append('prospective_two_workload_cost_gate_no_remeasurement')
    passed=all(r<=cfg['maximum_ratio'] for r in ratios)
    verify(e['bindings'],e['external']);limits(end)
    write_at(OUT,'review.json',dict(passed=True,checks=len(names),names=names,seconds=monotonic()-begin,
        independent_token_encoding=True,reference_marshal_primitive_disclosed=True,benchmark_repeated=False))
    write_at(OUT,'decision.json',dict(status='SIGNED_CACHE_MARSHAL_PREFLIGHT_PASSED' if passed else 'SIGNED_CACHE_MARSHAL_COST_NO_GO',
        semantic_controls_passed=True,synthetic_cost_benefit=passed,ratios=ratios,
        constructor_integration_preflight_allowed=passed,research_trial_registration_allowed=False,
        old_trials_resumed=False,training_permission=False,complete18_reliable_correction='UNKNOWN',
        G8_original=False,G8_claims_closure=True,V3=False,Stage8C5_allowed=False))
    text=['# 完整有符号缓存：原生序列化合成预检','',
        '**语义检查通过；预登记成本门槛'+('通过。**' if passed else '未通过，候选停止。**'),'',
        f'主检查{p["checks"]}项、独立检查{len(names)}项。完整Token、marshal2字节、SHA前缀与摘要保持；不缓存指纹、不抽样。每次重新读取全部字段和完整矩阵。','',
        *[f'{v["rows"]}×2305导数矩阵与7680状态值缓存：九轮交替中位数{v["reference_median_seconds"]:.6f}→{v["candidate_median_seconds"]:.6f}秒，比例{v["ratio"]:.6f}。' for v in p['timing']],'',
        '计时包括原layout摘要、全部Token构造、数组字节复制、完整序列化及原前缀拼接和SHA。两种规模均须≤0.90。完整数值缓存创建时的原摘要算法未变，本轮未接入构造器。','',
        '新字段、形状/类型、末行末列、嵌套明细、非连续Tensor、符号零及审计事件/拒绝/快照反例通过。已有17项ABI和原生128MiB增长/类型/深度控制继承，不重新编译或修改原marshal。独立复核另写Token编码，明确复用同一原marshal参考。','',
        '全部输入为确定性合成数组，没有研究checkpoint读取、研究前向/导数/求解、新参数点、环境、新O、训练或模型保存。不能推断真实超时解除、后端加速或整体可靠纠错；既有2/18证书与停止状态保留。下一步仅在成本通过后接入完整构造器，再作全2305列与五事务分支独立预检。','']
    with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(text))
    seal(OUT,e);m=read(OUT/'delivery_manifest.json');verify(m['bindings'],m['external'])
    print(dict(status=read(OUT/'decision.json')['status'],primary_checks=p['checks'],review_checks=len(names),ratios=ratios),flush=True)

if __name__=='__main__':
    try:main()
    except BaseException as ex:
        if OUT.exists():write_at(OUT,'review_failure.json',dict(error=repr(ex),no_retry=True))
        raise
