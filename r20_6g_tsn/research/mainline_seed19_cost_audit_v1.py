"""Read sealed observations and frozen logits; no policy/solver/checkpoint access."""
from collections import Counter,defaultdict
from fractions import Fraction as F
from pathlib import Path
from time import monotonic
import json
import numpy as np
import torch
from .mainline_interior_guard_trial_v1.common import ROOT,BASE,RUN,read,sha,verify,write_at,seal
from .mainline_behavior_contract_review_20261008.common import load_metadata
from .mainline_signed_risk_trial_v1.oracle import layout
from .mainline_behavior_repair_design_v1.numeric_spec import risks
from .mainline_behavior_repair_trial_v1.math_core import action_inputs
OUT=BASE/'artifacts/mainline_seed19_cost_audit_v1'
PROTO=BASE/'docs/MAINLINE_SEED19_COST_AUDIT_V1_PROTOCOL.md'

def guard(end):
    if monotonic()>=end:raise TimeoutError('fixed 300-second audit phase')

def main():
    if OUT.exists():raise FileExistsError('no overwrite/resume')
    begin=monotonic();end=begin+300;m=read(RUN/'delivery_manifest.json');verify(m['bindings'],m['external'])
    source=[Path(__file__),PROTO,RUN/'delivery_manifest.json']
    e=dict(bindings={**m['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in source}},external=m['external'],
        stage='READ_ONLY_DIAGNOSIS',authorization='2026-10-11用户：继续',no_new_points=True)
    write_at(OUT,'entry.json',e);answers=[]
    try:
        for cell in ('B4_seed42_cp0','B4_seed7_cp0','B4_seed19_cp0'):
            events=[json.loads(s) for s in (RUN/'telemetry'/f'{cell}.jsonl').read_text(encoding='utf-8').splitlines()]
            start=next(v['since'] for v in events if v['kind']=='enter' and v['stage']=='solver')
            enters={v['id']:v for v in events if v['kind']=='enter' and v['since']>=start};tot=defaultdict(lambda:[0,0.,0.]);modes=[];finished=set()
            for ev in events:
                if ev['kind']=='exit' and ev['id'] in enters:
                    finished.add(ev['id']);a=tot[ev['stage']];a[0]+=1;a[1]+=ev['seconds'];a[2]+=ev['exclusive_seconds']
                    if ev['stage']=='slsqp_backend':modes.append(dict(before=enters[ev['id']]['details'],after=ev['after'],seconds=ev['seconds']))
            per_major=defaultdict(Counter)
            for ev in modes:per_major[ev['after']['major_iteration_after']][str(ev['after']['mode_after'])]+=1
            answers.append(dict(cell=cell,returned_stage_times={k:dict(calls=v[0],inclusive=v[1],exclusive=v[2]) for k,v in tot.items()},
                backend_returned=len(modes),backend_mode_after=dict(Counter(str(v['after']['mode_after']) for v in modes)),
                major_request_groups={str(k):dict(v) for k,v in per_major.items()},pending=[v for k,v in enters.items() if k not in finished],
                backend_internal_trace_not_available=True))
        meta,_=load_metadata();cell='B4_seed19_cp0'
        path=BASE/'artifacts/mainline_boundary_attribution_v1/bundles'/f'{cell}.npz'
        with np.load(path,allow_pickle=False) as a:
            old=a['logits_before'].copy();new=a['logits_after'].copy();x=a['dx'].copy();present=a['dp'].copy()
        lay=layout(meta,old);plan=read(RUN/'representation'/f'{cell}.json');eta=plan['interior_guard']['guard'];ids=set(plan['retained_row_ids'])
        # Existing public features only, no network call.
        inputs=action_inputs(torch.tensor(x),torch.tensor(present)).numpy()
        reverse=[];edges={};zero=[]
        for row,(i,k,q,j) in enumerate(lay['witness']):
            guard(end)
            if row not in ids:continue
            a=inputs[i,q].tobytes();b=inputs[i,j].tobytes()
            if a==b:zero.append(dict(row=row,state=i,q=q,j=j))
            if (b,a) in edges:reverse.append(dict(first=edges[(b,a)],second=dict(row=row,state=i,q=q,j=j)))
            edges.setdefault((a,b),dict(row=row,state=i,q=q,j=j))
        necessary=[];before_time=after_time=0.;expected_begin=len(lay['witness']);high_begin=expected_begin+len(lay['expected'])
        for kind,begin_row in (('expected',expected_begin),('high',high_begin)):
            for n,(i,k) in enumerate(lay[kind]):
                if n%64==0:guard(end)
                if begin_row+n not in ids:continue
                s=meta[i];count=len(s['mask']);t=monotonic();before=risks(old[i,:count].tolist(),s['guidance'],s['mask'],80);before_time+=monotonic()-t
                t=monotonic();after=risks(new[i,:count].tolist(),s['guidance'],s['mask'],80);after_time+=monotonic()-t
                if F(before[kind].upper)<F(eta):necessary.append(dict(row=begin_row+n,state=i,kind=kind,upper=str(before[kind].upper),guard=eta))
        necessary_result=dict(guard=eta,zero_input_witness_pairs=zero,reversed_identical_input_witness_pairs=reverse,
            baseline_risk_upper_below_guard=necessary,ideal_real_network_input_condition_only=True,
            absence_of_these_conflicts_does_not_prove_global_feasibility=True,
            old_Adam_deployment_logits_used_no_new_forward=True,single_sequential_baseline_interval_seconds=before_time,
            single_sequential_after_interval_seconds=after_time,timing_scope='retained rows, may recompute states with both kinds; single diagnostic not stable speedup')
        guard(end);verify(e['bindings'],e['external'])
        write_at(OUT,'analysis.json',dict(cells=answers,necessary_conditions=necessary_result,seconds=monotonic()-begin,
            no_checkpoint_load=True,new_forward_calls=0,new_parameter_points=0,new_solver_calls=0,training_updates=0))
        # Alternative full-event recomputation of exclusive time, using children.
        rbegin=monotonic();rend=rbegin+300
        for row in answers:
            ev=[json.loads(s) for s in (RUN/'telemetry'/f"{row['cell']}.jsonl").read_text(encoding='utf-8').splitlines()]
            beginning=next(v['since'] for v in ev if v['kind']=='enter' and v['stage']=='solver')
            ent={v['id']:v for v in ev if v['kind']=='enter' and v['since']>=beginning};ex={v['id']:v for v in ev if v['kind']=='exit' and v['id'] in ent}
            sums=defaultdict(float);calls=Counter()
            for key,v in ex.items():
                guard(rend);children=[z['seconds'] for ck,z in ex.items() if ent[ck]['parent']==key]
                independent=v['seconds']-sum(children)
                assert abs(max(0.,independent)-v['exclusive_seconds'])<1e-8
                sums[v['stage']]+=max(0.,independent);calls[v['stage']]+=1
            assert all(abs(sums[k]-v['exclusive'])<1e-8 and calls[k]==v['calls'] for k,v in row['returned_stage_times'].items())
        # Independent metadata/feature preparation and witness reversal count.
        # Separate construction; same Torch reduction kernel is disclosed.
        rx=torch.from_numpy(x.copy());rp=torch.from_numpy(present.copy())
        px=(rx*rp.unsqueeze(-1)).sum(1)/rp.sum(1).unsqueeze(-1)
        own=torch.cat((rx,px.unsqueeze(1).expand(-1,rx.shape[1],-1)),dim=-1).numpy()
        assert own.tobytes()==inputs.tobytes()
        independent_edges=defaultdict(list)
        for row,(i,k,q,j) in enumerate(lay['witness']):
            if row in ids:independent_edges[(tuple(own[i,q]),tuple(own[i,j]))].append(row)
        zero2=sum(len(v) for (a,b),v in independent_edges.items() if a==b)
        # Primary records one entry per later occurrence, not all Cartesian pairs.
        reverse2=0;seen=set()
        for row,(i,k,q,j) in enumerate(lay['witness']):
            if row in ids:
                edge=(tuple(own[i,q]),tuple(own[i,j]));reverse2+=edge[::-1] in seen;seen.add(edge)
        assert zero2==len(zero) and reverse2==len(reverse)
        verify(e['bindings'],e['external']);guard(rend)
        write_at(OUT,'review.json',dict(passed=True,seconds=monotonic()-rbegin,exclusive_times_from_independent_child_subtraction=True,
            exact_input_pairs_independently_reconstructed=True,shared_Torch_pool_reduction_kernel=True,
            risk_endpoints_reused_frozen_primary_not_new_independent_implementation=True,
            new_solver_calls=0,new_forward_calls=0))
        lines=['# seed19：共同保护与成本审查','',
            '**这是既有日志及冻结logits的只读分析，无新求解或参数点。**','',
            '|边界|已返回后端调用|后端专属秒|风险值专属秒|完整二进制绑定专属秒|','|---|---:|---:|---:|---:|']
        for r in answers:
            d=r['returned_stage_times'];lines.append(f"|{r['cell']}|{r['backend_returned']}|{d['slsqp_backend']['exclusive']:.3f}|{d['signed_risk_values']['exclusive']:.3f}|{d['binary_binding']['exclusive']:.3f}|")
        lines.extend(['',f'必要条件检查：相同输入的零排序对{len(zero)}，相反的严格排序对{len(reverse)}，基线风险上界低于余量的行{len(necessary)}。未发现这些特定矛盾不证明全部非线性保护共同可行。原最后迭代参数/J未保存，仍不能确定具体冲突行。','',
            f'保留风险行一次顺序计算中，基线80位区间{before_time:.3f}秒、原Adam提议区间{after_time:.3f}秒。源码确认每个新参数callback重新算相同基线及静态score/mask结构；可研究固定基线风险表复用。该分项测量可能重复同状态两种风险，不能直接外推总节省或宣称稳定提速。','',
            'seed19在第9/10轮有连续mode=1请求，这是重复函数评估的证据；没有内部线搜索完整跟踪，不把请求数等同内部主迭代数或不可行证明。后端仍占主要成本，基线缓存不会消除全部求解成本。完整校验没有降级或取消。','',
            '下一项仅允许固定基线风险表的等价复用验证：80→160选择、全部端点字符串、binary64下界、导数、内部余量及最终证书逐项保持。若未保持则拒绝，不以调参修补。G8原口径及训练关闭。',''])
        with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
        seal(OUT,e);print(dict(passed=True,conflicts=len(zero)+len(reverse)+len(necessary),baseline_seconds=before_time,after_seconds=after_time),flush=True)
    except BaseException as exc:
        write_at(OUT,'failure.json',dict(error=repr(exc),no_retry=True));raise

if __name__=='__main__':main()
