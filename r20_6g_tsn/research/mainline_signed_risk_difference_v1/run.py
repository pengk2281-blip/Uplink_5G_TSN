import argparse
from collections import Counter
from decimal import Decimal,Context,ROUND_FLOOR,ROUND_CEILING
from fractions import Fraction as F
from pathlib import Path
from time import monotonic
import gzip
import json
import math
import os
import numpy as np
from ..mainline_native_guidance_adapter_v1.common import ROOT,BASE,read,sha,verify,write_at,save_at,deadline,seal
from ..mainline_behavior_contract_review_20261008.common import load_metadata
from ..mainline_behavior_repair_trial_v1.resource_guard import working_set
from ..mainline_behavior_repair_trial_v1.review import directions,intervals,scalar
from ..mainline_stored_risk_diagnostic_v1.common import layout,cells,rows
from .checks import main as checks
from .core import replace_risk_rows

OUT=BASE/'artifacts/mainline_signed_risk_difference_v1'
PLAN=BASE/'configs/mainline_signed_risk_difference_v1.json'
PROTO=BASE/'docs/MAINLINE_SIGNED_RISK_DIFFERENCE_V1_PROTOCOL.md'
SOURCE=BASE/'artifacts/mainline_stored_risk_diagnostic_v1'

def guard(end):
    deadline(end);c=read(PLAN)
    if working_set(os.getpid())>c['worker_memory_bytes']:raise MemoryError('frozen prototype cap')
    if sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())>c['output_bytes']:raise MemoryError('frozen output cap')

def write_rows(cell,data):
    p=OUT/'rows'/f'{cell}.jsonl.gz';p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as raw,gzip.GzipFile(fileobj=raw,mode='wb',mtime=0) as f:
        for r in data:f.write((json.dumps(r,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode())

def primary():
    start=monotonic();end=start+read(PLAN)['static_seconds'];entry=read(OUT/'entry.json');verify(entry['bindings'],entry['external'])
    meta,_=load_metadata();results=[]
    for cell in cells():
        guard(end)
        with np.load(SOURCE/'primary/proposals'/f'{cell}.npz',allow_pickle=False) as f:a={k:f[k].copy() for k in f.files}
        lay=layout(meta,a['logits_before']);original=a['full_proxy'];new,detail=replace_risk_rows(original,lay,meta,
            a['logits_before'],a['logits_after'],a['weights_before'],a['weights_after'])
        counts=Counter()
        for d in detail:
            counts['risk_rows']+=1;counts['ideal_increase']+=d['status']=='CERTIFIED_INCREASE'
            counts['new_ideal_negative']+=d['value']<0;counts['unresolved']+=d['status']=='UNRESOLVED_REJECT'
            counts['binary_increase']+=not d['binary_nonincrease_gate'];counts['binary_negative']+=d['binary_value']<0
            counts['old_false_pass_caught']+=original[d['row']]>=0 and d['status']=='CERTIFIED_INCREASE' and d['value']<0
            counts['old_false_reject_resolved']+=original[d['row']]<0 and d['status']!='CERTIFIED_INCREASE' and d['nonincrease_gate'] and d['binary_nonincrease_gate']
            assert not (d['nonincrease_gate'] and d['status']=='CERTIFIED_INCREASE')
        write_rows(cell,detail);save_at(OUT,'vectors/'+cell+'.npz',dict(original=original,signed=new))
        result=dict(cell=cell,counts=dict(counts),all_rows=len(new),nonrisk_rows_bitwise_equal=True,new_forwards=0,solver_calls=0,old_admission_unchanged=True)
        write_at(OUT,'primary/'+cell+'.json',result);results.append(result);print(cell,dict(counts),flush=True)
    guard(end);verify(entry['bindings'],entry['external'])
    write_at(OUT,'execution.json',dict(complete=True,cells=18,results=results,seconds=monotonic()-start,forwards=0,solver_calls=0))

def own_lower(q):
    x=float(q)
    if F(x)>F(q):x=math.nextafter(x,-math.inf)
    assert F(x)<=F(q)
    return x

def review():
    start=monotonic();end=start+read(PLAN)['review_seconds'];entry=read(OUT/'entry.json');verify(entry['bindings'],entry['external'])
    assert read(OUT/'execution.json')['complete'];meta,_=load_metadata();reviewed=[];total=Counter()
    for cell in cells():
        guard(end)
        with np.load(SOURCE/'primary/proposals'/f'{cell}.npz',allow_pickle=False) as f:a={k:f[k].copy() for k in f.files}
        with np.load(OUT/'vectors'/f'{cell}.npz',allow_pickle=False) as f:vector={k:f[k].copy() for k in f.files}
        detail=rows(OUT/'rows'/f'{cell}.jsonl.gz');lay=layout(meta,a['logits_before']);count=Counter();at=len(lay['witness']);cache={}
        for kind in ('expected','high'):
            for i,k in lay[kind]:
                d=detail[at-len(lay['witness'])];m=meta[i]
                assert (d['row'],d['global_index'],d['kind'])==(at,i,kind)
                if i not in cache:
                    old=a['logits_before'][i];new=a['logits_after'][i]
                    cache[i]=(directions(old,new,m),scalar(old,a['weights_before'][i],m),scalar(new,a['weights_after'][i],m),{})
                dd,bs,ns,ii=cache[i]
                if dd[kind]=='IDENTITY':lower=upper=Decimal(0)
                else:
                    precision=d['precision']
                    if precision not in ii:ii[precision]=(intervals(a['logits_before'][i],m,precision),intervals(a['logits_after'][i],m,precision))
                    b,n=ii[precision];low=Context(prec=precision,rounding=ROUND_FLOOR);up=Context(prec=precision,rounding=ROUND_CEILING)
                    lower=low.subtract(b[kind][0],n[kind][1]);upper=up.subtract(b[kind][1],n[kind][0])
                assert F(lower)==F(d['lower']) and F(upper)==F(d['upper']) and dd[kind]==d['status']
                value=own_lower(lower);idx=2 if kind=='expected' else 3;binary=bs[idx]-ns[idx]
                assert value==vector['signed'][at]==d['value'] and str(binary)==d['binary_exact'] and own_lower(binary)==d['binary_value']
                assert d['nonincrease_gate']==(value>=0) and d['binary_nonincrease_gate']==(binary>=0)
                count['risk_rows']+=1;count['ideal_increase']+=dd[kind]=='CERTIFIED_INCREASE';count['new_ideal_negative']+=value<0
                count['unresolved']+=dd[kind]=='UNRESOLVED_REJECT';count['binary_increase']+=binary<0;count['binary_negative']+=d['binary_value']<0
                count['old_false_pass_caught']+=vector['original'][at]>=0 and dd[kind]=='CERTIFIED_INCREASE' and value<0
                count['old_false_reject_resolved']+=vector['original'][at]<0 and dd[kind]!='CERTIFIED_INCREASE' and value>=0 and binary>=0
                at+=1
        assert dict(count)==read(OUT/'primary'/f'{cell}.json')['counts']
        assert at+3==len(vector['signed']) and len(detail)==at-len(lay['witness'])
        assert vector['original'].tobytes()==a['full_proxy'].tobytes()
        assert vector['signed'][:len(lay['witness'])].tobytes()==vector['original'][:len(lay['witness'])].tobytes()
        assert vector['signed'][-3:].tobytes()==vector['original'][-3:].tobytes()
        total.update(count);reviewed.append(dict(cell=cell,all_rows_verified=at+3,counts=dict(count)));print(cell,'independently reviewed',flush=True)
    guard(end);verify(entry['bindings'],entry['external'])
    write_at(OUT,'review.json',dict(passed=True,cells=reviewed,counts=dict(total),seconds=monotonic()-start,
        independent_endpoint_and_Fraction_impl=True,shared_Decimal_exp_kernel=True,solver_calls=0,new_forwards=0,
        new_parameter_points=0,old_admission_unchanged=True,full_runtime_adapter_tested=False,reliable_correction_verified=False))

def freeze():
    if OUT.exists():raise FileExistsError('one numerical prototype; no overwrite/retry')
    end=monotonic()+read(PLAN)['preflight_seconds'];parent=ROOT/read(PLAN)['parent'];m=read(parent);verify(m['bindings'],m['external'])
    c=checks();deadline(end)
    paths=[PLAN,PROTO,parent,*sorted(Path(__file__).parent.glob('*.py'))]
    e=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in paths}},external=m['external'])
    write_at(OUT,'entry.json',e);write_at(OUT,'preflight.json',c)

def finish():
    end=monotonic()+180;entry=read(OUT/'entry.json');verify(entry['bindings'],entry['external']);r=read(OUT/'review.json');assert r['passed']
    c=r['counts'];text=['# 概率保护约束有符号差分：单项数值接口修复','',
        '**修复原数学风险差的数值表示；未重新求解、运行网络、产生参数点或训练。**','',
        f"数据无关预检{read(OUT/'preflight.json')['count']}项通过。18个既有点全部{c['risk_rows']}个风险行经主计算和独立外向endpoint/Fraction实现复核；其余排序、损失和范数行逐位保持。",'',
        f"新差分识别{c['ideal_increase']}个理想风险增加行，负值数{c['new_ideal_negative']}；二进制风险增加{c['binary_increase']}行，其有符号负值{c['binary_negative']}。数值未决{c['unresolved']}。原非负代理吞掉的{c['old_false_pass_caught']}个理想风险增加均检出，原{c['old_false_reject_resolved']}个假拒绝风险行恢复为非增。",'',
        '核心接口使用精确teacher G、原返回logit和已冻结80→160位外向区间，先计算风险差区间，再向负无穷取binary64下界。负的下溢值保持为负，完全相同相对logit/常风险精确为0。数学约束仍为R(old)-R(new)≥0，无容忍放宽。', '',
        '**已修复的是概率风险差分的符号接口，尚未修复候选构造的严格可行性。** 本轮是静态数值原型，未接入完整2305参数/18边界构造器；二动作解析导数控制不能替代真实全量Jacobian接入检查。新接口按全状态部署logit求值，运行接入必须继续核对原完整行映射、精确G与浮点系数差、缓存/绑定、原解析导数和120秒预算。', '',
        '原SLSQP源码以acc及10*acc检查收敛，success不会保证零容忍约束合规。即使差分符号正确，最终点仍可能有微小风险回升。下一步应将这一唯一数值接口接入原保护构造器，并先做完整原目标/导数/事务预检；不能凭本轮符号检查自动登记研究求解或开放训练。若原约束没有严格可行内点，应如实停止，不另加自适应安全margin或选择结果最好的倍率。','',
        '本轮不追认旧候选、不删除保守排序条件、不改变loss/reward/架构，不宣称可靠纠错、闭环收益或RL独有作用。G8_original=false，训练、40位置窗口、V3及8C-5继续关闭。','']
    with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(text))
    write_at(OUT,'decision.json',dict(status='STATIC_SIGN_REPAIR_VERIFIED_RUNTIME_NOT_ADMITTED',signed_difference_verified=True,
        runtime_adapter_admitted=False,reliable_correction_verified=False,scientific_trial_registered=False,
        training_permission=False,G8_original=False,G8_claims_closure=True,V3=False,Stage8C5_allowed=False))
    deadline(end);seal(OUT,entry);print(dict(static_sign_repair_passed=True,counts=c,bindings=len(read(OUT/'delivery_manifest.json')['bindings'])))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['preflight','register','execute','review','finalize']);a=p.parse_args()
    {'preflight':lambda:print(checks()),'register':freeze,'execute':primary,'review':review,'finalize':finish}[a.mode]()
