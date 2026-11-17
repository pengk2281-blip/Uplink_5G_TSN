"""Read-only classification of existing final full-proxy archives; no model calls.

Threshold is the already frozen exact zero gate. Does not reinterpret tiny
negative values as harmless or generate a candidate beyond the rejection gate.
"""
from fractions import Fraction
from time import monotonic
from pathlib import Path
import numpy as np
from .mainline_native_guidance_adapter_v1.common import ROOT,BASE,read,sha,verify,write_at,deadline,seal

SOURCE=BASE/'artifacts/mainline_native_guidance_compiled_trial_v1'
OUT=BASE/'artifacts/mainline_native_guidance_proxy_audit_v1'

def main():
    end=monotonic()+180
    if OUT.exists():raise FileExistsError('one read-only audit registration; no overwrite')
    parent=SOURCE/'delivery_manifest.json';m=read(parent);verify(m['bindings'],m['external']);deadline(end)
    entry=dict(bindings={**m['bindings'],parent.relative_to(ROOT).as_posix():sha(parent),
        Path(__file__).relative_to(ROOT).as_posix():sha(Path(__file__))},external=m['external'],
        scope='existing full-proxy vectors only',model_forwards=0,solver_calls=0,updates=0)
    write_at(OUT,'entry.json',entry);execution=read(SOURCE/'execution.json');reviews=read(SOURCE/'representation_review.json')
    validated={x['cell'] for x in reviews['cells'] if x['proxy_recomputed']};rows=[]
    for cell in execution['completed']:
        r=read(SOURCE/'cells'/f'{cell}.json');s=r['setup'];path=SOURCE/'screen'/f'{cell}.npz'
        row=dict(cell=cell,status=r['status'],raw_solver_success=r['solver']['raw_solver']['success'],
            full_proxy_independently_recomputed=cell in validated,actual_finite_certificate=r['finite'] is not None)
        if path.exists():
            assert cell in validated
            with np.load(path,allow_pickle=False) as a:v=a['full_proxy'].copy()
            widths=[s['witness'],s['expected'],s['high'],3];labels=['witness','expected','high','loss_and_norm']
            assert sum(widths)==len(v) and np.isfinite(v).all()
            cursor=0;groups=[]
            for label,n in zip(labels,widths):
                block=v[cursor:cursor+n];indices=(np.flatnonzero(block<0)+cursor).tolist()
                # A second scalar pass checks membership and exact binary value signs.
                own=[cursor+i for i,x in enumerate(block) if Fraction.from_float(float(x))<0]
                assert own==indices
                groups.append(dict(kind=label,rows=n,negative_rows=len(indices),negative_indices=indices,
                    minimum=float(block.min()) if n else None,
                    negative_binary_values=[str(Fraction.from_float(float(v[i]))) for i in indices]))
                cursor+=n
            total=sum(x['negative_rows'] for x in groups)
            assert (total==0)==(r['representation_screen']['full_proxy_status']=='FULL_PROXY_PASS')
            row.update(groups=groups,negative_rows=total,minimum=float(v.min()),archive_sha256=sha(path))
        rows.append(row);deadline(end)
    result=dict(passed=True,rows=rows,complete_cells=len(execution['completed']),expected_cells=18,
        original_stop_reason=execution['stop_reason'],threshold=0,original_zero_tolerance_unchanged=True,
        model_forwards=0,solver_calls=0,new_candidates=0,updates=0,
        negative_proxy_not_proof_of_actual_deployed_regret_increase=True,
        small_negative_not_proof_of_roundoff_only=True,
        global_feasibility='UNKNOWN',long_term_SLA='NOT_TESTED')
    write_at(OUT,'review.json',result)
    lines=['# 原指导更新：既有完整约束结果的只读归因','',
        '**只分类已归档且独立重算通过的完整代理向量；不新建候选、不运行网络或求解、不更改零门槛。**','',
        '|边界|正式结果|排序负值|期望风险负值|高风险概率负值|损失/范数负值|',
        '|---|---|---:|---:|---:|---:|']
    for row in rows:
        counts=[str(g['negative_rows']) for g in row['groups']] if 'groups' in row else ['N/A']*4
        lines.append('|'+row['cell']+'|'+row['status']+'|'+'|'.join(counts)+'|')
    lines.extend(['','witness是防止原正确动作被更差动作覆盖的排序条件；expected与high分别保护关键状态的期望结构regret和高regret概率。损失/范数组含原损失非增及位移上下界。所有负值均按原严格门槛拒绝。','',
        '负值说明当前浮点完整代理未取得合规证书。仅凭数值很小，不能认定是无害舍入误差；代理负值也不能直接证明实际部署regret恶化或全局无解。对应逐状态实际存储证书未执行时，其风险方向仍未知。','',
        '后续应先定位这些既有最终点的真实排序/风险与数值符号边界，再选择同一更新保护接口的一项修复；不能直接扩大容忍、删除关键约束、增加步数或改变loss/reward。','',
        '**可靠纠错尚未通过；G8_original=false，训练、V3、8C-5与认证开发访问关闭。** 当前只读归因不赋予新研究执行权限。',''])
    with (OUT/'RESULTS.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines))
    verify(entry['bindings'],entry['external']);deadline(end);seal(OUT,entry)
    print(dict(read_only_audit=True,cells=len(rows),model_forwards=0,solver_calls=0,bindings=len(read(OUT/'delivery_manifest.json')['bindings'])))

if __name__=='__main__':main()
