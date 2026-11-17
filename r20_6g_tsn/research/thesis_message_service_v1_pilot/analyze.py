"""Read-only evidence summary; missing evaluations remain unknown."""
from pathlib import Path
import json
import numpy as np

from ..thesis_message_service_v1.engine import SPEC,flow_ids

ARMS,SEEDS,FLOWS = SPEC['policy']['arms'],SPEC['policy']['seeds'],flow_ids()


def summarize(art):
    state = json.loads((art/'state.json').read_text(encoding='utf-8'))
    stop = json.loads((art/'stop_record.json').read_text(encoding='utf-8'))
    rows = state['records'];ref = state['reference'];ref_name = state['reference_name']
    def select(purpose,arm=None,seed=None,episode=None,control=None):
        return [r for r in rows if r['purpose']==purpose and r['arm']==arm and r['seed']==seed and
                (episode is None or r['episode']==episode) and (control is None or r['control']==control)]
    def avg(rs,field='P_s'):
        return float(np.mean([r[field] for r in rs])) if rs else None
    def flows(rs):
        return {f:float(np.mean(v)) if (v:=[r['per_flow'][f] for r in rs if r['per_flow'][f] is not None]) else None for f in FLOWS}
    def cluster(rs):
        ids = sorted({r['environment'] for r in rs})
        return {k:avg([r for r in rs if r['environment']==k]) for k in ids}
    def paired(a,b,bootstrap=False):
        aa,bb = cluster(a),cluster(b)
        keys = sorted(set(aa)&set(bb))
        if not keys: return None
        d = np.array([aa[k]-bb[k] for k in keys])
        out = {'environments':keys,'differences':d.tolist(),'mean':float(d.mean()),
               'leave_one_min':float(min((d.sum()-x)/(len(d)-1) for x in d)) if len(d)>1 else None,
               'largest_abs_single_contribution':float(abs(d).max()/len(d))}
        if bootstrap:
            expected_a = 6 if a and a[0]['arm'] is not None else 1
            expected_b = 6 if b and b[0]['arm'] is not None else 1
            complete = len(keys)==12 and all(sum(r['environment']==k for r in a)==expected_a and sum(r['environment']==k for r in b)==expected_b for k in keys)
            if not complete:
                out.update(paired_95_interval=None,incomplete=True)
                return out
            rng = np.random.default_rng(20261018)
            means = d[rng.integers(0,len(d),(10000,len(d)))].mean(1)
            out['paired_95_interval'] = np.quantile(means,[.025,.975]).tolist()
        return out
    seed_rows = []
    for arm in ARMS:
        for seed in SEEDS:
            cp = state['chosen_checkpoints'].get(f'{arm}/{seed}')
            probe_rows = select('train_probe',arm,seed)
            if cp is None and probe_rows:
                cps = {r['episode'] for r in probe_rows}
                if len(cps)==1: cp = next(iter(cps))
            dev16 = select('development',arm,seed,16)
            dev = select('initial' if cp==0 else 'development',arm,seed,cp) if cp is not None else []
            train = select('train_probe',arm,seed,cp) if cp is not None else select('train_probe',arm,seed)
            conf = select('confirmation',arm,seed,cp) if cp is not None else []
            flow = flows(dev16)
            deficits = {f:flow[f]-(ref['per_flow'][f]-.01) for f in FLOWS
                        if ref is not None and flow[f] is not None and ref['per_flow'][f] is not None}
            seed_rows.append({'arm':arm,'seed':seed,'selected_checkpoint':cp,'development16':avg(dev16),
                'development16_count':len(dev16),'development16_complete':len(dev16)==16,
                'selected_development':avg(dev),'fixed_training_probe':avg(train),'confirmation':avg(conf),
                'train_minus_development':avg(train)-avg(dev) if len(train)==16 and len(dev)==16 else None,
                'development16_reference_gap':avg(dev16)-ref['P_s'] if dev16 and ref else None,
                'per_flow_development16':flow,'protected_at16':(len(deficits)==10 and min(deficits.values())>=0) if len(dev16)==16 else None,
                'flow_boundary_margins':deficits,'per_flow_train':flows(train),'per_flow_confirmation':flows(conf),
                'timely_bytes_development16':avg(dev16,'timely_byte_ratio'),'attempts_development16':avg(dev16,'attempts'),
                'RB_symbols_development16':avg(dev16,'RB_symbols'),'wasted_bytes_development16':avg(dev16,'wasted_bytes'),
                'report_bytes_development16':avg(dev16,'report_bytes'),'seconds_development16':avg(dev16,'seconds')})
    comparisons = {}
    for a,b in (('VQ_state','history'),('VQ_guided','VQ_state'),('VQ_guided','history')):
        comparisons[a+'-'+b] = {'development16':paired([r for r in rows if r['purpose']=='development' and r['episode']==16 and r['arm']==a],
                                                      [r for r in rows if r['purpose']=='development' and r['episode']==16 and r['arm']==b]),
            'per_seed_development16':{str(s):paired(select('development',a,s,16),select('development',b,s,16)) for s in SEEDS},
            'confirmation_selected':paired([r for r in rows if r['purpose']=='confirmation' and r['arm']==a],
                                          [r for r in rows if r['purpose']=='confirmation' and r['arm']==b],True)}
    reference_dev = [r for r in rows if r['purpose']=='reference_development' and r['control']==ref_name]
    reference_conf = [r for r in rows if r['purpose']=='reference_confirmation' and r['control']==ref_name]
    business = {'development16':paired([r for r in rows if r['purpose']=='development' and r['episode']==16 and r['arm']=='VQ_guided'],reference_dev),
                'confirmation_selected':paired([r for r in rows if r['purpose']=='confirmation' and r['arm']=='VQ_guided'],reference_conf,True)}
    learning_efficiency = {}
    gate = state['gate']
    if gate:
        for comparison,item in gate['savings'].items():
            unresolved = any(v['guided_first_hit'] is None for v in item['per_seed'].values())
            learning_efficiency[comparison] = {'saving_lower_bound':None if unresolved else item['saving_lower_bound'],
                'guided_right_censored':unresolved,
                'meaning':'达标未观测，不能用16回合占位成本估算效率' if unresolved else '按预登记开发首次达标前缀计算；确认质量另核验'}
    report = {'status':stop['status'],'reference_name':ref_name,'reference':ref,'budget':stop['budget'],
              'confirmation_unsealed':stop['confirmation_unsealed'],'real_update_verified':stop['real_update_verified'],
              'development_gate':state['gate'],'learning_efficiency':learning_efficiency,'seeds':seed_rows,'VQ_comparisons':comparisons,'RL_business':business,
              'scope':'Development comparisons exploratory; confirmation absent means independent generalization/claims unknown. Three fixed optimizer seeds, environment-cluster inference only.'}
    (art/'analysis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    def pp(x): return '未完成' if x is None else f'{100*x:.3f}%'
    def delta(x): return '未知' if x is None else f'{100*x:+.3f}pp'
    budget = stop['budget']
    text = ['# 消息级v1公平小试：自动证据汇总','',
        f'状态：{stop["status"]}。累计{budget["starts"]}次启动、{budget["compute_seconds"]/60:.2f}分钟；'
        f'真实优化更新{budget["training_updates"]}次。计入既有35次和363.074秒。','',
        f'开发锁定参考：{ref_name}，总按期率{pp(ref["P_s"] if ref else None)}。',
        f'首次真实更新核验：{stop["real_update_verified"]}；确认解封：{stop["confirmation_unsealed"]}。','',
        '|种子|方法|选择回合|开发16|所选权重开发|训练复测|同权重训练−开发|16回合逐流保护|',
        '|---|---|---:|---:|---:|---:|---:|---|']
    for r in seed_rows:
        text.append(f'|{r["seed"]}|{r["arm"]}|{r["selected_checkpoint"]}|{pp(r["development16"])}|{pp(r["selected_development"])}|{pp(r["fixed_training_probe"])}|{delta(r["train_minus_development"])}|{r["protected_at16"]}|')
    text += ['','## 分项结论','']
    gate = state['gate']
    if gate:
        text.append(f'开发门：{gate["confirmation_admissible"]}；指导三种子质量：{gate["guided_quality_at16"]}；'
                    f'非初始化改进：{gate["noninitialization_signal"]}；样本效率候选：{gate["efficiency_candidate"]}。')
    else: text.append('开发门尚未完整评价；不得把预算中断当成方法无效。')
    for k,v in comparisons.items():
        d = v['development16']
        text.append(f'- {k}：开发均值差{delta(d["mean"] if d else None)}；删单环境后的最小均值差{delta(d["leave_one_min"] if d else None)}。')
    d = business['development16']
    text.append(f'- RL指导相对固定强参考：开发均值差{delta(d["mean"] if d else None)}；'
                f'删单最小均值差{delta(d["leave_one_min"] if d else None)}。')
    text += ['','普通历史/VQ状态分离表征作用，VQ状态/VQ指导分离动作投影输入；改善若不满足质量和逐流边界，不认证效率或业务独立增量。',
        '开发16回合是等训练预算比较；确认使用预登记首次达标权重，若回合数不同，确认差值不能单独解释为等预算的纯表征/指导效应。',
        '若指导臂未达到质量，达标成本右删失，学习效率未知；原开发门内部的16回合占位成本不代表观测到0%节省。',
        '训练复测与开发使用同一预选权重，正值表示训练环境表现更好；确认若未解封，只能报告开发侧差距，不能给出独立确认泛化结论。',
        '逐流按期率、字节/资源/反馈/计算代价及逐种子删单结果见analysis.json；表中未知项不以别的权重或样本补齐。','',
        '本轮研究证据不证明优化上限、RL普遍无效或收益空间为零；停止后不自动加回合、换种子、改场景或做局部修补。']
    if any(not r['development16_complete'] for r in seed_rows):
        text += ['','存在未完成的16回合开发评价；对应均值仅为已有记录的描述，不判保护失败、不认证优势，完成数量见analysis.json。']
    if stop['reason']: text += ['',f'停止原因：{stop["reason"]}。']
    (art/'REPORT.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    return report


if __name__=='__main__':
    import sys
    summarize(Path(sys.argv[1]))
