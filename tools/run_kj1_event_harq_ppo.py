"""Frozen-budget autonomous industrial HARQ comparison. Use a new output for a new run."""
import argparse
from collections import Counter
from contextlib import ExitStack
import copy
import csv
from fractions import Fraction
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from tools import check_kj1_event_harq as rules
from r20_6g_tsn.research import kj1_industrial_event_harq_ppo_v1 as p

OUT = rules.OUT.parent/'kj1_industrial_event_harq_ppo_v1_20261114'
PROTOCOL = '4bdb97879e9782155d0cd319eb6eee0369aac8a1fbc9fc1e395fedcd2806372f'
REPS = (73,137)
CASES = (('oai',0),('oai',500),('low',0),('low',500))
ARMS = ('bc','no_vq','vq','masked','no_undecoded')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    temp = path.with_suffix('.part')
    temp.write_text(json.dumps(obj,ensure_ascii=False,separators=(',',':'))+'\n', encoding='utf-8')
    temp.replace(path)


def check_time(start):
    if time.monotonic()-start > 2700:
        raise TimeoutError('registered 45-minute budget reached')


def source(seed, case):
    first, second = rules.failure_rates(json.loads((rules.OUT/'source_counts.json').read_text('utf-8')))
    tag,lag = case
    status, events = rules.make_traffic('control',seed)
    radio = p.harq.Radio(seed+100000, first if tag=='oai' else Fraction(1,100), second)
    return status+events,radio,p.harq.cross.Clock('freeze_500',notify_us=lag,freeze_us=500)


def episode(env, ctrl, audit=False):
    ms,radio,clock = env
    ep = p.Episode(rules.PROFILE,ms,ctrl,clock,radio)
    ep.public.audit = audit
    while not ep.complete:
        ep.step()
    journal = ep.result()
    if len(ep.grant_log) != sum(x.action!=p.STOP for x in ctrl.decisions):
        raise ValueError('policy and radio grant count mismatch')
    return ep,journal


def initial_parity(bc, rows):
    max_error = 0.
    with torch.no_grad():
        for i in range(0,len(rows),128):
            x,q,mask,_ = p.ppo.packed(rows[i:i+128],True)
            on, val = bc(x,q,mask)
            off, val0 = bc(x,torch.zeros_like(q),mask)
            if not torch.equal(on,off) or not torch.equal(val,val0):
                raise ValueError('initial physical action distributions differ')
            max_error = max(max_error,float((on.softmax(1)-off.softmax(1)).abs().max()))
    return max_error


def fit(out,start):
    demos, demo_rows = [], []
    for i in range(32):
        check_time(start)
        seed = 91000+i
        env = source(seed,CASES[i%4])
        ctrl = p.Policy(None,'no_vq',env[1].first_failure)
        _,journal = episode(env,ctrl)
        demo_rows.append(dict(seed=seed,radio=env[1].seed,case=CASES[i%4],
                              decisions=len(ctrl.decisions), grants=sum(x.action!=p.STOP for x in ctrl.decisions),
                              regrants=sum(x.action!=p.STOP and x.action%4>=2 for x in ctrl.decisions),
                              timely=sum(ok for m,(_,ok) in journal.items() if not m.periodic)))
        demos.extend(r for r in ctrl.decisions if r.mask.sum()>1)
    logs = dict(demos=demo_rows,demonstration_seconds=time.monotonic()-start,replicas={})
    write(out/'training.json',logs)
    for rep in REPS:
        torch.manual_seed(rep)
        bc = p.ppo.GrantNet(p.RAW,p.VQ)
        tick = time.monotonic()
        stats = p.ppo.clone_teacher(bc,demos,torch.Generator().manual_seed(rep))
        stats.update(max_initial_probability_error=initial_parity(bc,demos),seconds=time.monotonic()-tick)
        torch.save(bc.state_dict(),out/f'bc_{rep}.pt')
        record = logs['replicas'][rep] = dict(bc=stats)
        print('Frozen demonstration',rep,stats,flush=True)
        for mode in ('no_vq','vq'):
            model = copy.deepcopy(bc)
            optimizer = torch.optim.Adam(model.parameters(),lr=.0003)
            rng = torch.Generator().manual_seed(rep+1)
            updates = record[mode] = []
            for off in range(0,64,4):
                batch = []
                outcomes = []
                for j,case in enumerate(CASES):
                    check_time(start)
                    seed = 92000+off+j
                    env = source(seed,case)
                    ctrl = p.Policy(model,mode,env[1].first_failure,draw=f'{rep}/{seed}')
                    ep,journal = episode(env,ctrl)
                    batch.append((ctrl.decisions,journal))
                    n = sum(not m.periodic for m in journal)
                    on = sum(ok for m,(_,ok) in journal.items() if not m.periodic)
                    outcomes.append(dict(seed=seed,radio=env[1].seed,case=case,events=n,timely=on,
                                         max_sr=ep.runtime.max_run,grants=len(ep.grant_log),
                                         regrant=ep.runtime.resource['regrant']))
                metrics = p.ppo.update(model,optimizer,batch,mode=='vq',rng,minibatches=8)
                updates.append(dict(**metrics,episodes=outcomes,optimizer_steps=32))
            if bool(torch.count_nonzero(model.queues.weight)) != (mode=='vq'):
                raise ValueError('queue branch updated in wrong arm')
            torch.save(model.state_dict(),out/f'{mode}_{rep}.pt')
            write(out/'training.json',logs)
            print('Frozen autonomous model',rep,mode,'16 updates, 64 episodes',flush=True)


def frozen(out):
    models = {}
    for rep in REPS:
        for arm in ('bc','no_vq','vq'):
            net = p.ppo.GrantNet(p.RAW,p.VQ)
            net.load_state_dict(torch.load(out/f'{arm}_{rep}.pt',weights_only=True))
            models[rep,arm] = net.eval()
    return models


def learn_trace(env, model, arm, *, override=None, inspect=False):
    mode = {'masked':'no_vq','bc':'no_vq'}.get(arm,arm)
    c = p.Policy(model,mode,env[1].first_failure,inspect=inspect,override=override)
    ep,journal = episode(env,c,audit=inspect)
    a = rules.capture(ep,journal,env[0],c.mix_batches,c.changes)
    steps = c.choices
    return a,steps,c.changes,ep.public.entries


def grant_diffs(left,right):
    def batches(attempts):
        teams = {}
        for slot,ue,retry,*_ in attempts:
            teams.setdefault(slot//2,[]).append([slot%2,ue,int(retry)])
        return teams
    a,b = batches(left[2]),batches(right[2])
    return [[k,a.get(k,[]),b.get(k,[])] for k in sorted(a.keys()|b.keys())
            if a.get(k,[])!=b.get(k,[])]


def line(stream,data):
    stream.write(json.dumps(data,separators=(',',':'))+'\n')


def audit_entries(entries,arm):
    actual = {r[0]:r for r in arm[2]}
    recorded = [v for v in entries if v[2]=='undecoded']
    needed = {s for s,u,retry,pid,ndi,attempt,seq,ok in arm[2] if not retry and not ok}
    if {v[4] for v in recorded} != needed or len(recorded)!=len(needed):
        raise ValueError('missing or repeated negative report')
    totals = Counter()
    outcomes = {}
    for at,decision,kind,u,slot,req,ready,issued in entries:
        row = actual[slot]
        if row[1]!=u or row[7]:
            raise ValueError('negative obligation was not an undecoded original grant')
        if kind=='undecoded':
            totals['negative'] += 1
            totals['actual_old'] += int(row[5]==1)
            totals['actual_empty'] += int(row[5]==0)
            outcomes[slot] = [kind]
        else:
            outcomes[slot].append(kind)
            totals[kind] += 1
    for seq in outcomes.values():
        if seq[-1] not in ('superseded','retry_ok','retry_undecoded','source_closed','no_timely_slot'):
            raise ValueError('open public obligation after horizon')
    return dict(totals)


def evaluate(out,start):
    models = frozen(out)
    rows, local = [], []
    with ExitStack() as stack:
        def stream(name):
            return stack.enter_context(gzip.open(out/name,'wt',encoding='utf-8'))
        traces = stream('episodes.jsonl.gz')
        decisions = stream('vq_decisions.jsonl.gz')
        ledger = stream('ledger.jsonl.gz')
        batches = stream('grant_differences.jsonl.gz')
        diffs = csv.writer(stack.enter_context((out/'event_differences.csv').open('w',newline='',encoding='utf-8')))
        diffs.writerow('condition lag_us seed replica baseline batch micro alternative ue seq born_us due_us effect baseline_exit_ns vq_exit_ns baseline_attempts vq_attempts'.split())
        for seed in range(93000,93008):
            for case in CASES:
                check_time(start)
                env = source(seed,case)
                stamps = [*case,seed]
                ref = {}
                for arm in rules.RULES:
                    ref[arm] = rules.execute(*env,arm)
                    rules.record(traces,stamps,arm,ref[arm])
                cell = dict(case=case,seed=seed,radio=env[1].seed,rules={k:v[0] for k,v in ref.items()},replicas={})
                for rep in REPS:
                    arms = ref.copy()
                    for name in ARMS:
                        net = models[rep,'vq' if name in ('masked','no_undecoded') else name]
                        a,steps,views,entries = learn_trace(env,net,name,inspect=name=='vq')
                        arms[name] = a
                        rules.record(traces,[*stamps,rep],name,a)
                        if name=='vq':
                            full_steps,full_views = steps,views
                            counts = audit_entries(entries,a)
                            line(ledger,[[*stamps,rep],entries,counts])
                            line(decisions,[[*stamps,rep],steps,
                                            [[*k,v] for k,v in sorted(views.items())]])
                    vq = arms['vq']
                    record = cell['replicas'][rep] = dict(metrics={k:v[0] for k,v in arms.items() if k not in ref},
                                                         pairs={},ledger=counts)
                    for name,other in arms.items():
                        if name=='vq':
                            continue
                        where = [*stamps,rep,name,'','','']
                        record['pairs'][name] = rules.compare(other,vq,diffs,where)
                        line(batches,[where,grant_diffs(other,vq)])
                    seen=Counter()
                    for ix,(b,m,chosen,all_off,unpaid_off,history) in enumerate(full_steps):
                        if chosen==all_off and chosen==unpaid_off:
                            continue
                        for act in sorted({all_off,unpaid_off}-{chosen}):
                            check_time(start)
                            alt,steps,_,_ = learn_trace(env,models[rep,'vq'],'vq',override=(b,m,act))
                            if ([s[:3] for s in steps[:ix]] != [s[:3] for s in full_steps[:ix]] or
                                    steps[ix][:3]!=[b,m,act] or steps[ix][-1]!=history or
                                    [x for x in alt[2] if x[0]//2<b]!=[x for x in vq[2] if x[0]//2<b]):
                                raise ValueError('unmatched counterfactual prefix')
                            origins = [k for k,v in (('all',all_off),('undecoded',unpaid_off)) if v==act]
                            pair = rules.compare(alt,vq,diffs,[*stamps,rep,'one_action',b,m,act])
                            local.append(dict(case=case,seed=seed,rep=rep,batch=b,micro=m,
                                              vq=chosen,alt=act,origins=origins,pair=pair))
                            rules.record(traces,[*stamps,rep],f'one_{b}_{m}_{act}',alt)
                            seen.update(origins)
                    record['same_state_flips'] = dict(seen)
                rows.append(cell)
                write(out/'results.json',rows)
                write(out/'interventions.json',local)
            print('Settled all four conditions',seed,'cumulative single-action replays',len(local),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    args=parser.parse_args()
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    if (out/'run.json').exists():
        raise ValueError('use a fresh output directory for a new run')
    if digest(OUT/'PROTOCOL.md')!=PROTOCOL:
        raise ValueError('registration mismatch')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    start=time.monotonic()
    sources=[Path(__file__),Path(p.__file__),Path(p.ppo.__file__),Path(p.harq.__file__),
             Path(rules.__file__),rules.OUT/'source_counts.json']
    receipt=dict(protocol=PROTOCOL,python=sys.version.split()[0],torch=str(torch.__version__),
                 numpy=np.__version__,code={x.name:digest(x) for x in sources},status='running')
    write(out/'run.json',receipt)
    try:
        fit(out,start)
        receipt['frozen_before_evaluation']={f.name:digest(f) for f in sorted(out.glob('*.pt'))}
        receipt['training_seconds']=time.monotonic()-start
        write(out/'run.json',receipt)
        evaluate(out,start)
        check_time(start)
        receipt['status']='complete'
    except Exception as exc:
        receipt['status']='incomplete'
        receipt['reason']=repr(exc)
        raise
    finally:
        receipt['seconds']=time.monotonic()-start
        write(out/'run.json',receipt)


if __name__=='__main__':
    main()
