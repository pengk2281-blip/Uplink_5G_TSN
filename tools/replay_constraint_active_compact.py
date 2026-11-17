"""Same finite evaluation, lossless prefix storage and independent case shards.

This adapter changes no policy, physics, training or evaluation input. Expanded
contexts can be reconstructed byte-for-byte in semantic JSON from two tables.
"""
from collections import defaultdict
from dataclasses import asdict
import json
import math
from time import perf_counter_ns
from r20_6g_tsn.mechanisms.constraint_active import ActiveEnvironment
from r20_6g_tsn.experiments.stage8_constraint_active import OUT,protocol,bindings,load_cases,summary,analyze,verify_precommit
from r20_6g_tsn.experiments.stage7_suite import load_suite
from r20_6g_tsn.experiments.stage8_constraint_final import read
from r20_6g_tsn.experiments.run_stage7 import portable,digest
from r20_6g_tsn.experiments.run_stage8 import normalized
from r20_6g_tsn.verification.stage7_integrity import WORKSPACE,sha,write
from r20_6g_tsn.verification.stage7_bounds import audit_report
from r20_6g_tsn.verification.validate_stage8_constraint_active import independent
from r20_6g_tsn.model.config import load_model_config
from rl_training.constraint_active_runtime import ActivePPO

META=('template','trace_seed','policy_seed','audit','causal_audit','storage_encoding','decision_history_tables')


def compact(report):
    if report.get('storage_encoding')=='lossless_prefix_v1':return report
    result=dict(report);tables={};decisions=[]
    for name in ('feedback_history','service_history'):
        tables[name]=max((r['context'][name] for r in report['decisions']),key=len,default=[])
    for row in report['decisions']:
        ctx=dict(row['context'])
        for name,table in tables.items():
            history=ctx.pop(name)
            if history!=table[:len(history)]:raise ValueError('history is not a stable prefix')
            ctx[name+'_prefix_length']=len(history)
        decisions.append(dict(row,context=ctx))
    result.update(decisions=decisions,storage_encoding='lossless_prefix_v1',decision_history_tables=tables)
    return result


def expand(report):
    if report.get('storage_encoding')!='lossless_prefix_v1':return report
    result={k:v for k,v in report.items() if k not in ('storage_encoding','decision_history_tables')};rows=[]
    for row in report['decisions']:
        ctx=dict(row['context'])
        for name,table in report['decision_history_tables'].items():
            n=ctx.pop(name+'_prefix_length')
            if type(n) is not int or not 0<=n<=len(table):raise ValueError('bad prefix length')
            ctx[name]=table[:n]
        rows.append(dict(row,context=ctx))
    result['decisions']=rows;return result


def rollout(s,c,targets,arm,actor):
    env=ActiveEnvironment(c,arm,targets);o,i=env.reset(s,seed=0);cpu=[];ps=[]
    while not i['terminated']:
        begin=perf_counter_ns();prob=actor.probabilities(o);a,_,_=actor.act(o,deterministic=True)
        cpu.append(perf_counter_ns()-begin);ps.append(prob)
        o,_,done,truncated,_=env.step(a)
        if truncated:raise ValueError('complete drain required')
        i={'terminated':done}
    raw=env.report();report=portable(compact(raw));report['actor_cpu_ns']=cpu;report['policy_probabilities']=ps
    from r20_6g_tsn.experiments.stage8_constraint_active import serialize_case
    report['shared_environment_sha256']=digest(dict(scenario=serialize_case(s,targets,'',0),model=asdict(c)))
    return report


def cases():
    c=load_model_config();_,official=load_suite()
    return [(s,c,t,r['template'],r['trace_seed']) for s,t,r in load_cases(OUT/'evaluation_dataset.json')]+[(s,model,{},'official83',seed) for s,model,_,seed,_ in official]


def fingerprint(report,s):
    return digest(dict(packet_specs=[portable(asdict(p)) for p in s.packets],TB_outcomes=s.outcome_mapping(),
        gateway_entries=dict(s.gateway_entries),integer_model=report['effective_integer_config'],evaluation_seed=0))


def shard(index,total):
    verify_precommit();p=protocol();actors={};records={};envhash={};reloads=[];auditcounts=defaultdict(int)
    frozen=read(WORKSPACE/'artifacts/stage7/evaluation/review.json')['shared_environment_fingerprints']
    for seed in p['seeds']:
        for arm in p['arms']:
            folder=OUT/'training'/arm/f'seed{seed}';m=read(folder/'manifest.json')
            if sha(folder/'last.pt')!=m['checkpoint_sha256']:raise ValueError('checkpoint changed')
            actors[arm,seed]=ActivePPO.load(folder/'last.pt',expected_bindings=bindings(arm))
    for k,(s,c,t,template,trace_seed) in enumerate(cases()):
        if k%total!=index:continue
        records[s.name]={};envhash[s.name]={}
        for seed in p['seeds']:
            for arm in p['arms']:
                key=f'{arm}:{seed}';actor=actors[arm,seed];path=OUT/'evaluation/replays'/f'{s.name}_{arm}_{seed}.json'
                reuse=path.exists()
                if reuse:
                    try:report=read(path)
                    except json.JSONDecodeError:reuse=False # interrupted output only, not a new evaluation choice
                if not reuse:report=rollout(s,c,t,arm,actor)
                original=report
                report=compact(report)
                if reuse and 'storage_encoding' not in original:
                    if normalized(expand(report))!=normalized(original):raise ValueError('lossless encoding failed')
                audit=audit_report(report,s,c);ind=independent(report,c)
                if not audit['passed'] or not ind['passed']:raise ValueError('physics/causality audit')
                radio={packet.packet_id for packet in s.packets}-set(dict(s.gateway_entries))
                ids=[pid for row in report['proxy_settlements'] for pid in row['packet_ids']]
                if set(ids)!=radio or len(ids)!=len(set(ids)):raise ValueError('proxy denominator mismatch')
                if template=='official83' and fingerprint(report,s)!=frozen[s.name]['PPO_without_VQ']:raise ValueError('old environment input mismatch')
                report.update(template=template,trace_seed=trace_seed,policy_seed=seed,audit=audit,causal_audit=ind)
                write(path,report)
                records[s.name][key]=summary(report,t);envhash[s.name][key]=report['shared_environment_sha256']
                auditcounts['decisions']+=ind['decisions'];auditcounts['batches']+=ind['batches'];auditcounts['proxy_errors']+=ind['proxy_disagreements']
                auditcounts['replays']+=1;auditcounts['reused_outputs']+=reuse
                if template==p['primary_templates'][0] and trace_seed==p['evaluation_trace_seeds'][0]:
                    fresh=ActivePPO.load(OUT/'training'/arm/f'seed{seed}/last.pt',expected_bindings=bindings(arm))
                    repeated=rollout(s,c,t,arm,fresh)
                    expected={k:v for k,v in report.items() if k not in ('template','trace_seed','policy_seed','audit','causal_audit')}
                    reloads.append(normalized(expected)==normalized(repeated))
        print(f'shard{index} evaluated {s.name}',flush=True)
    write(OUT/f'evaluation/shard{index}.json',dict(metrics=records,environment_hashes=envhash,reload_checks=reloads,
        audit_counts=dict(auditcounts),passed=all(reloads) and auditcounts['proxy_errors']==0))


def merge(total):
    parts=[read(OUT/f'evaluation/shard{i}.json') for i in range(total)];metrics={};envhash={};counts=defaultdict(int);reloads=[]
    for part in parts:
        if set(metrics)&set(part['metrics']):raise ValueError('duplicate scenario shard')
        metrics.update(part['metrics']);envhash.update(part['environment_hashes']);reloads.extend(part['reload_checks'])
        for k,v in part['audit_counts'].items():counts[k]+=v
    same=all(len(set(values.values()))==1 for values in envhash.values())
    result=dict(passed=same and all(part['passed'] for part in parts) and all(reloads),same_environment=same,
        metrics=metrics,cases=len(metrics),replays=counts['replays'],reload_checks=reloads,independent_cases=counts['replays'],
        environment_hashes=envhash,official83_preserved=True,independent_counts=dict(counts),
        storage='lossless_prefix_v1; shared tables restore every original context history',
        execution='one same finite evaluation partitioned by scenario modulo4; no policy/source/budget change')
    if len(metrics)!=101 or counts['replays']!=2525 or len(reloads)!=25:raise ValueError('incomplete suite')
    write(OUT/'evaluation/review.json',result);write(OUT/'analysis.json',analyze(metrics))
    print(json.dumps({k:v for k,v in result.items() if k not in ('metrics','environment_hashes')},ensure_ascii=False,indent=2))


if __name__=='__main__':
    import sys
    if sys.argv[1]=='shard':shard(int(sys.argv[2]),int(sys.argv[3]))
    else:merge(int(sys.argv[2]))
