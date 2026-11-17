"""Read-only audit and summary of the frozen pilot; never launches trajectories."""
from pathlib import Path
import hashlib
import json
import math
import statistics as st

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'r20_6g_tsn'
OUT=BASE/'artifacts/thesis_batch_learning_v1'


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def mean(values):
    values=[x for x in values if x is not None]
    return None if not values else st.mean(values)


def aggregate(rows):
    if not rows:return None
    return {'n':len(rows),'P_s':mean([r['P_s'] for r in rows]),
            'flow':{f:mean([r['flow'][f] for r in rows]) for f in ('A0','A1','B0','B1','E1')},
            'flow_sessions':{f:sum(r['flow'][f] is not None for r in rows) for f in ('A0','A1','B0','B1','E1')},
            'attempts':mean([r['attempts'] for r in rows]),'RB_symbols':mean([r['RB_symbols'] for r in rows]),
            'report_payload_bytes':mean([r['report_payload_bytes'] for r in rows]),
            'inference_mean_seconds':mean([r['inference_mean_seconds'] for r in rows]),
            'inference_max_seconds':max(r['inference_max_seconds'] for r in rows)}


def main():
    if not any((OUT/n).exists() for n in ('result.json','failure.json','watchdog_stop.json')):
        raise RuntimeError('pilot still running or no terminal evidence; do not summarize partial as final')
    entry=read(OUT/'entry.json')
    cfg=read(BASE/'configs/thesis_batch_learning_v1.json')
    prep=read(BASE/'artifacts/thesis_batch_learning_v1_preparation/prepared.json')
    records={p.relative_to(OUT/'records').with_suffix('').as_posix():read(p) for p in (OUT/'records').rglob('*.json')}
    lines=[json.loads(s) for s in (OUT/'executions.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
    begins=[r for r in lines if r['event']=='begin'];completes=[r for r in lines if r['event']=='physical_complete']
    terminal=next(read(OUT/n) for n in ('result.json','failure.json','watchdog_stop.json') if (OUT/n).exists())
    budget=read(OUT/'budget.json') if (OUT/'budget.json').exists() else terminal['budget']
    result=read(OUT/'result.json') if (OUT/'result.json').exists() else None
    pending=[r['active'] for r in begins if r['active'] not in {x['active'] for x in completes}]
    def key(seed,arm,namespace,i,mode='greedy',k=1):return f'{seed}/{arm}/{namespace}/{i}/{mode}/K{k}'
    dependency_ok=all(sha(ROOT/p)==h for p,h in prep['dependencies_sha256'].items())
    source_ok=all(sha(BASE/'research/thesis_batch_learning_v1'/p)==h for p,h in entry['source_sha256'].items())
    counts={}
    for row in begins:
        bits=row['active'].split('/')
        category=f'{bits[0]}/{bits[1]}/{bits[2]}/{bits[4]}/{bits[5]}'
        counts[category]=counts.get(category,0)+1
    phases={};gaps=[]
    for namespace in ('development','confirmation'):
        ids=cfg['datasets'][namespace+'_ids']
        phase={}
        for rule in cfg['rules']:
            for k in (1,2):
                rows=[records[key('rule',rule,namespace,i,k=k)] for i in ids if key('rule',rule,namespace,i,k=k) in records]
                if rows:phase[f'rule/{rule}/K{k}']=aggregate(rows)
        for arm in cfg['arms']:
            for mode in ('greedy','sampled'):
                for k in (1,2):
                    rows=[records[key(seed,arm,namespace,i,mode,k)] for seed in cfg['seeds'] for i in ids
                          if key(seed,arm,namespace,i,mode,k) in records]
                    if rows:phase[f'{arm}/{mode}/K{k}']=aggregate(rows)
        if phase:phases[namespace]=phase
    for seed in cfg['seeds']:
        train_ids=cfg['datasets']['train_ids_by_seed'][str(seed)][:2]
        for arm in cfg['arms']:
            train=[records[key(seed,arm,'train',i)] for i in train_ids if key(seed,arm,'train',i) in records]
            row={'seed':seed,'arm':arm,'train_greedy':aggregate(train),'train_scope':'fixed first two training sessions only'}
            for namespace in ('development','confirmation'):
                ids=cfg['datasets'][namespace+'_ids']
                for mode in ('greedy','sampled'):
                    rs=[records[key(seed,arm,namespace,i,mode)] for i in ids if key(seed,arm,namespace,i,mode) in records]
                    row[f'{namespace}_{mode}']=aggregate(rs)
                if row['train_greedy'] and row[f'{namespace}_greedy']:
                    row[f'train_minus_{namespace}_pp']=100*(row['train_greedy']['P_s']-row[f'{namespace}_greedy']['P_s'])
            if row['train_greedy'] or row['development_greedy'] or row['confirmation_greedy']:gaps.append(row)
    dependence={}
    development=(result or {}).get('development')
    if development is None and (OUT/'development_gate.json').exists():
        development=read(OUT/'development_gate.json')
    if development:
        baseline=development['locked_rule']
        for namespace in phases:
            ids=cfg['datasets'][namespace+'_ids']
            namespace_effects={}
            for name,left,right in [('guided-rule','VQ_guided',baseline),('guided-history','VQ_guided','history'),
                                    ('guided-plain','VQ_guided','VQ_plain'),('plain-history','VQ_plain','history')]:
                matrix=[]
                for seed in cfg['seeds']:
                    row=[]
                    for i in ids:
                        ka=key(seed,left,namespace,i);kb=key('rule' if name=='guided-rule' else seed,right,namespace,i)
                        if ka not in records or kb not in records:break
                        row.append(records[ka]['P_s']-records[kb]['P_s'])
                    matrix.append(row)
                if any(len(row)!=len(ids) for row in matrix):continue
                scenario_effect=[mean([r[j] for r in matrix]) for j in range(len(ids))]
                leave=[mean([x for row in matrix for j,x in enumerate(row) if j!=removed]) for removed in range(len(ids))]
                namespace_effects[name]={'effect_pp':100*mean(scenario_effect),
                    'seed_effect_pp':[100*mean(row) for row in matrix],
                    'positive_sessions':sum(x>1e-12 for x in scenario_effect),
                    'negative_sessions':sum(x< -1e-12 for x in scenario_effect),
                    'zero_sessions':sum(abs(x)<=1e-12 for x in scenario_effect),
                    'leave_one_min_pp':100*min(leave),'leave_one_max_pp':100*max(leave),
                    'per_session_pp':dict(zip(map(str,ids),[100*x for x in scenario_effect])),
                    'per_seed_leave_one_min_pp':[100*min(mean([x for j,x in enumerate(row) if j!=removed]) for removed in range(len(ids))) for row in matrix]}
            dependence[namespace]=namespace_effects
    completed_training=sum('/train/' in x['active'] and '/sampled/K1' in x['active'] for x in completes)
    confirmation=(result or {}).get('confirmation')
    if confirmation is None and (OUT/'confirmation.json').exists():
        confirmation=read(OUT/'confirmation.json')
    planned={}
    def plan(name):planned[name]=True
    for seed in cfg['seeds']:
        for arm in cfg['arms']:
            for i in cfg['datasets']['train_ids_by_seed'][str(seed)]:plan(key(seed,arm,'train',i,'sampled'))
            for i in cfg['datasets']['train_ids_by_seed'][str(seed)][:2]:plan(key(seed,arm,'train',i))
            for i in cfg['datasets']['development_ids']:
                for mode in ('greedy','sampled'):plan(key(seed,arm,'development',i,mode))
                plan(key(seed,arm,'development',i,k=2))
            for i in cfg['datasets']['confirmation_ids']:
                for mode in ('greedy','sampled'):plan(key(seed,arm,'confirmation',i,mode))
    for rule in cfg['rules']:
        for i in cfg['datasets']['development_ids']:
            for k in (1,2):plan(key('rule',rule,'development',i,k=k))
        for i in cfg['datasets']['confirmation_ids']:plan(key('rule',rule,'confirmation',i))
    missing=[name for name in planned if name not in records]
    record_invariants=all(r['generated']>0 and 0<=r['on_time']<=r['generated']
                          and abs(r['P_s']-r['on_time']/r['generated'])<1e-12
                          and r['RB_symbols']==24*r['attempts'] for r in records.values())
    report={'terminal_status':'completed_protocol' if result else 'stopped_incomplete',
            'budget':budget,'ledger_starts':len(begins),'ledger_completes':len(completes),
            'record_count':len(records),'incomplete_started_jobs':pending,'categories':counts,
            'completed_training_executions':completed_training,
            'confirmation_started':sum('/confirmation/' in x['active'] for x in begins),
            'development':development,'confirmation':confirmation,
            'planned_jobs':len(planned),'missing_frozen_job_records':missing,
            'public_record_count_and_resource_invariants':record_invariants,
            'phases':phases,'seed_generalization':gaps,'sample_dependence':dependence,
            'source_unchanged':source_ok,'dependencies_unchanged':dependency_ok,
            'spec_unchanged':sha(BASE/'configs/thesis_batch_learning_v1.json')==entry['spec_sha256'],
            'protocol_unchanged':sha(BASE/'docs/THESIS_BATCH_LEARNING_V1_PROTOCOL.md')==entry['protocol_sha256'],
            'within_start_budget':len(begins)<=800,'within_time_budget':budget['elapsed_seconds']<=1800.1,
            'unmeasured':['gateway-drop reason decomposition was not retained in learning records; do not infer it from P_s',
                          'train gap uses only two predeclared train replays; no train-distribution guarantee'],
            'stop_reason':(result or terminal).get('stop_reason',terminal.get('reason'))}
    if len(begins)!=budget['started'] or len(completes)!=budget['completed']:
        raise AssertionError('budget and append-only execution ledger mismatch')
    review=OUT/'review';review.mkdir(exist_ok=True)
    (review/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({'status':report['terminal_status'],'starts':len(begins),'completed':len(completes),
                      'training_executions':completed_training,'confirmation_started':report['confirmation_started'],
                      'elapsed_seconds':budget['elapsed_seconds'],'stop_reason':report['stop_reason']},ensure_ascii=False))


if __name__=='__main__':main()
