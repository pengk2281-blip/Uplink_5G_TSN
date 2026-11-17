"""CP8 development description only; never evaluates the original CP16 gate."""
import json
from pathlib import Path
import statistics as S

from ..thesis_message_service_v1.engine import SPEC,flow_ids
from ..thesis_message_service_v1_io_v1.storage import atomic_json

ARMS,SEEDS,FLOWS = SPEC['policy']['arms'],SPEC['policy']['seeds'],flow_ids()


def mean(rows, field='P_s'):
    return S.mean(r[field] for r in rows) if rows else None


def cluster(rows):
    return {e:mean([r for r in rows if r['environment']==e]) for e in sorted({r['environment'] for r in rows})}


def paired(a,b):
    aa,bb = cluster(a),cluster(b)
    keys = sorted(set(aa)&set(bb))
    if len(keys)!=8 or set(aa)!=set(bb):
        return {'complete':False,'mean':None}
    ds = [aa[k]-bb[k] for k in keys]
    avg = S.mean(ds)
    deletes = {str(k):S.mean(d for j,d in zip(keys,ds) if j!=k) for k in keys}
    return {'complete':True,'mean':avg,'environment_differences':dict(zip(map(str,keys),ds)),
        'leave_one_min':min(deletes.values()),'leave_one_max':max(deletes.values()),
        'leave_one_environment_out':deletes,'positive_environments':sum(d>0 for d in ds),
        'negative_environments':sum(d<0 for d in ds),
        'positive_mean_lost_when_deleting_one':avg>0 and min(deletes.values())<=0,
        'largest_abs_single_contribution':max(abs(d) for d in ds)/8}


def summarize(art):
    state = json.loads((art/'state.json').read_text(encoding='utf-8'))
    stop = json.loads((art/'stop_record.json').read_text(encoding='utf-8'))
    rows,reference = state['records'],state['reference']
    def select(arm,seed=None,cp=8):
        return [r for r in rows if r['purpose']==('initial' if cp==0 else 'development') and
                r['episode']==cp and r['arm']==arm and (seed is None or r['seed']==seed)]
    refrows = [r for r in rows if r['purpose']=='reference_development' and r['control']==state['reference_name']]
    models = []
    for arm in ARMS:
        for seed in SEEDS:
            dev,initial = select(arm,seed),select(arm,seed,0)
            complete = len(dev)==16 and len({(r['environment'],r['stream']) for r in dev})==16
            flows = {f:S.mean(v) if (v:=[r['per_flow'][f] for r in dev if r['per_flow'][f] is not None]) else None for f in FLOWS}
            margins = {f:flows[f]-(reference['per_flow'][f]-.01) if flows[f] is not None else None for f in FLOWS}
            failed = [f for f in FLOWS if margins[f] is None or margins[f]<0]
            total = mean(dev)
            models.append({'arm':arm,'seed':seed,'count':len(dev),'complete':complete,
                'P_s':total,'initial':mean(initial),'trained_minus_initial':paired(dev,initial),
                'against_reference':paired(dev,refrows),'reference_gap':total-reference['P_s'] if dev else None,
                'overall_boundary_margin':total-(reference['P_s']-.005) if dev else None,
                'per_flow':flows,'flow_boundary_margins':margins,'failed_flows':failed,
                'protected_at8':complete and not failed,
                'qualified_at8':complete and not failed and total>=reference['P_s']-.005,
                'worst_flow':min(margins,key=lambda f:float('-inf') if margins[f] is None else margins[f]),
                'fixed_weight_train_minus_development':None,
                'generalization_gap_reason':'No fixed-weight training probe authorized/completed; collection returns cannot replace it.',
                'business_costs':{f:mean(dev,f) for f in ('timely_byte_ratio','attempts','RB_symbols','wasted_bytes','report_bytes','seconds')}})
    comparisons = {}
    for a,b in (('VQ_state','history'),('VQ_guided','VQ_state'),('VQ_guided','history')):
        comparisons[a+'-'+b] = {'all_seed_mean':paired(select(a),select(b)),
                              'per_seed':{str(s):paired(select(a,s),select(b,s)) for s in SEEDS}}
    averages = {a:{'P_s':mean(select(a)),'initial':mean(select(a,cp=0)),
                   'trained_minus_initial':paired(select(a),select(a,cp=0)),
                   'against_reference':paired(select(a),refrows),
                   'qualified_seed_count':sum(x['qualified_at8'] for x in models if x['arm']==a)} for a in ARMS}
    analysis = {'scope':'checkpoint-eight development only; exploratory, no CP16 gate or confirmation claims',
        'reference_name':state['reference_name'],'reference':reference,'seeds':models,'averages':averages,
        'comparisons':comparisons,'confirmation_unsealed':False,'original_CP16_gate':'not_evaluated',
        'learning_efficiency':'not_certified; original CP16 curve and confirmation incomplete',
        'dependence_unit':'one development environment (both fixed policy streams; pooled comparisons also average three seeds)',
        'generalization_gap':None,'fixed_training_probe_completed':0,
        'count_grid_complete':all(x['complete'] for x in models),'new_execution_count':stop['new_completed']}
    atomic_json(art/'analysis.json',analysis)
    pp = lambda x:'未知' if x is None else f'{x*100:.4f}%'
    delta = lambda x:'未知' if x is None else f'{x*100:+.4f}pp'
    text = ['# 消息级v1：8回合开发评价补全','',
        '本报告只描述已封存8回合权重的开发表现；原16回合门未评价，确认继续封存。没有训练、重放或优化器构造。','',
        f'新增完整评价{stop["new_completed"]}/124；合并原20项后，开发网格完整={analysis["count_grid_complete"]}。',
        f'累计{stop["budget"]["starts"]}次启动，{stop["budget"]["completed"]}完成、{stop["budget"]["failed"]}失败，约{stop["budget"]["compute_seconds"]/60:.4f}分钟；真实优化仍72步。','',
        f'原锁定参考{state["reference_name"]}：总按期率{pp(reference["P_s"])}；总体经验边界{pp(reference["P_s"]-.005)}，各流参考减1pp。','',
        '|臂|种子|开发按期率|较初始化|较参考|逐流保护通过|CP8经验资格|',
        '|---|---:|---:|---:|---:|---:|---|']
    for x in models:
        text.append(f'|{x["arm"]}|{x["seed"]}|{pp(x["P_s"])}|{delta(x["trained_minus_initial"]["mean"])}|{delta(x["reference_gap"])}|{10-len(x["failed_flows"])}/10|{x["qualified_at8"]}|')
    text += ['','## 逐臂均值与相同信息的差分','',
             '|臂|开发均值|较初始化|较参考|合格种子|','|---|---:|---:|---:|---:|']
    for a,x in averages.items():
        text.append(f'|{a}|{pp(x["P_s"])}|{delta(x["trained_minus_initial"]["mean"])}|{delta(x["against_reference"]["mean"])}|{x["qualified_seed_count"]}/3|')
    text += ['','|比较|三种子均值差|删单环境最小差|删单环境最大差|正差是否依赖单环境|',
             '|---|---:|---:|---:|---|']
    for name,x in comparisons.items():
        p = x['all_seed_mean']
        text.append(f'|{name}|{delta(p["mean"])}|{delta(p["leave_one_min"])}|{delta(p["leave_one_max"])}|{p["positive_mean_lost_when_deleting_one"]}|')
    text += ['','上述是原部署定义下的固定采样评价，没有新增贪心评价或按结果选择权重。比较只对应开发样本，不认证确认集提升。','',
             '## 逐流保护','',
             '以下是按期交付率；边界均由原固定参考逐流减1pp得到。某些事件流在单环境可能无消息，沿原协议对有定义的流比率取均值。']
    for arm in ARMS:
        text += ['',f'### {arm}','','|流|原保护边界|seed19|seed43|seed67|','|---|---:|---:|---:|---:|']
        for f in FLOWS:
            vals = [next(x for x in models if x['arm']==arm and x['seed']==s)['per_flow'][f] for s in SEEDS]
            text.append('|'+f+'|'+pp(reference['per_flow'][f]-.01)+'|'+'|'.join(pp(v) for v in vals)+'|')
    text += ['','## 逐种子单环境依赖','',
             '每次删除同一开发环境及其两条固定策略采样流，比较同键配对差，不删单个有利报文、不混入确认。','',
             '|比较|种子|均值差|删一最小|删一最大|正差是否失去|','|---|---:|---:|---:|---:|---|']
    for name,x in comparisons.items():
        for seed,p in x['per_seed'].items():
            text.append(f'|{name}|{seed}|{delta(p["mean"])}|{delta(p["leave_one_min"])}|{delta(p["leave_one_max"])}|{p["positive_mean_lost_when_deleting_one"]}|')
    for x in models:
        p = x['trained_minus_initial']
        text.append(f'|{x["arm"]}:CP8-CP0|{x["seed"]}|{delta(p["mean"])}|{delta(p["leave_one_min"])}|{delta(p["leave_one_max"])}|{p["positive_mean_lost_when_deleting_one"]}|')
    text += ['','## 业务代价与证据边界','',
             '|臂|种子|按期字节比|无线尝试数|RB-symbols|浪费字节|报告字节|每评价秒|',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for x in models:
        c=x['business_costs']
        text.append(f'|{x["arm"]}|{x["seed"]}|{pp(c["timely_byte_ratio"])}|{c["attempts"]:.2f}|{c["RB_symbols"]:.2f}|{c["wasted_bytes"]:.2f}|{c["report_bytes"]:.2f}|{c["seconds"]:.3f}|')
    text += ['','固定权重训练集复测仍0项，逐种子训练—开发泛化差距未知；不能用训练期间不断变化的权重采样回报代替。',
             '8回合的CP8经验资格仅描述当前权重，不替代原16回合正式门；学习效率、RL业务独立增量和VQ贡献仍需按各自质量、跨种子、初始化与确认要求判定。',
             '本轮完成即停止，原Adam缺失和实际更新上限冲突没有被评价补全解决，不自动恢复第9—16回合。']
    (art/'REPORT.md').write_text('\n'.join(text)+'\n',encoding='utf-8')

