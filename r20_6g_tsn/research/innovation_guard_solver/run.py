import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import sys
import subprocess
import time
from .common import *


def worker(variant,seed):
    import numpy as np
    from scipy.optimize import nnls
    c=read(CONFIG);input_path=PARENT/f'cells/{variant}_seed{seed}.npz';inputs=np.load(input_path)
    a=inputs['A'];u=inputs['raw_unit'];assert a.shape==(2996,2305) and len(u)==2305
    before=sha(input_path);start=time.perf_counter()
    y,rnorm=nnls(a.T,-u,maxiter=3*len(a));elapsed=time.perf_counter()-start
    d=u+a.T@y;q=quality(a,u,d,y,c);obj=objectives(a,u,d,y)
    assert abs(rnorm-obj['projected_norm'])<=c['identity_tolerance'] and obj['gap_identity_residual']<=c['identity_tolerance']
    assert np.isfinite(y).all() and np.isfinite(d).all() and before==sha(input_path)
    p=OUT/f'cells/{variant}_seed{seed}.npz';p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as f:np.savez(f,projected=d,dual=y)
    write(f'cells/{variant}_seed{seed}.json',dict(variant=variant,seed=seed,computed=True,quality=q,objectives=obj,
        scipy_residual_norm=float(rnorm),solver_seconds=elapsed,maxiter=3*len(a),actual_iterations_exposed=False,
        input_sha_before=before,input_sha_after=sha(input_path),original_pair_count=len(a),parameter_count=a.shape[1],
        known_input_and_transpose_bytes=2*a.nbytes,full_process_peak_memory_measured=False))


def main():
    freeze()
    from .test_design import checks
    c=read(CONFIG);write('design_tests.json',checks(c));cells=[]
    for v in c['variants']:
        for seed in c['seeds']:
            start=time.perf_counter();print('solving',v,seed,flush=True)
            command=[sys.executable,'-m','r20_6g_tsn.research.innovation_guard_solver.run','--worker',v,str(seed)]
            try:
                proc=subprocess.run(command,cwd=REPO,capture_output=True,text=True,timeout=c['per_cell_seconds'],
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
                log=dict(returncode=proc.returncode,stdout=proc.stdout,stderr=proc.stderr,timed_out=False,wall_seconds=time.perf_counter()-start)
            except subprocess.TimeoutExpired as e:
                def decode(x):return x.decode('utf-8',errors='replace') if isinstance(x,bytes) else x or ''
                log=dict(returncode=None,stdout=decode(e.stdout),stderr=decode(e.stderr),timed_out=True,wall_seconds=time.perf_counter()-start)
            write(f'logs/{v}_seed{seed}.json',log)
            p=OUT/f'cells/{v}_seed{seed}.json'
            if not log['timed_out'] and log['returncode']==0:
                result=read(p)
            else:
                result=dict(variant=v,seed=seed,computed=False,failure='timeout' if log['timed_out'] else 'solver_process_error',candidate_pass=False)
                write(f'failures/{v}_seed{seed}.json',result)
            cells.append(result)
            print(v,seed,'computed',result['computed'],'quality',result.get('quality'),flush=True)
    assert not integrity()
    allpass=all(r['computed'] and r['quality']['candidate_pass'] for r in cells)
    write('analysis.json',dict(cells=cells,all_nine_candidate_feasibility_pass=allpass,training_permission=False,G8=False,
        original_E5_N1_failure_preserved=True,exact_same_problem=True))
    write('completion.json',dict(complete=True,cells=9,solver_attempts=9,computed_cells=sum(r['computed'] for r in cells),
        policy_updates=0,environment_steps=0,teacher_replays=0,held_out_reads=0,input_mismatches=[],G8=False,original_No_Go_unchanged=True))
    report(cells,allpass)


def report(cells,allpass):
    lines=['# E5-S1：同一投影的NNLS工程修复结果','',
        f'原离线可行性门槛全部通过={allpass}；训练授权=false；G8=false。E5-N1原失败保留。',
        '封存输入A/u、2996动作对、2305参数及门槛均保持，仅采用数学等价NNLS求解。无新训练、环境重放或认证数值读取。','',
        '|方法|seed|求解完成|KKT认证|范数保留|最大约束违反|最大互补残差|残留违反pair数|solver秒|','|---|---:|---|---|---:|---:|---:|---:|---:|']
    for r in cells:
        if r['computed']:
            q=r['quality'];lines.append(f"|{r['variant']}|{r['seed']}|True|{q['certified']}|{q['retention']:.6g}|{q['max_violation']:.3g}|{q['max_complementarity']:.3g}|{q['guarded_negative_unique_pairs']}|{r['solver_seconds']:.3f}|")
        else:lines.append(f"|{r['variant']}|{r['seed']}|False|False|未知|未知|未知|未知|{r['failure']}|")
    lines+=['','NNLS并未报告实际迭代数，8988是预定maxiter而非实际次数。solver时间包括其输入转换，不包含原Jacobian、teacher恢复或完整训练。已知A及转置合计约105.37MiB/模型，额外workspace及进程峰值未测。',
        '只有通过原KKT条件的解才可称为数值认证的近似最近可行方向；solver异常或超时不表示数学不可行。范数保留门槛仍为0.05，未以结果调整。',
        '通过仅证明冻结teacher训练状态的一阶保护方向可求解且未被强制压为零，不证明有限步、greedy纠错、闭环SLA、样本效率、泛化或RL独立必要性。BC/B6同等纳入，无RL专属保护。',
        '本轮不创建V3、不进入8C-5、不启动训练。']
    p=OUT/'RESULTS.md'
    if p.exists():raise FileExistsError(p)
    p.write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':
    if '--worker' in sys.argv:worker(sys.argv[-2],int(sys.argv[-1]))
    else:main()
