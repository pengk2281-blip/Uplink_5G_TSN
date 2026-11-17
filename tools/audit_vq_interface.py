"""Read-only predecessor diagnosis; all new evidence lives in one successor pack."""
from pathlib import Path
from fractions import Fraction
from collections import Counter, defaultdict
import hashlib
import json
import math
import statistics as st
import sys

ROOT = Path(__file__).resolve().parents[1]
WS = ROOT / 'r20_6g_tsn'
OUT = WS / 'artifacts/stage8_vq_interface'
OLD = WS / 'artifacts/stage8_constraint_active'
SEEDS = [42, 7, 19, 101, 202]
TEMPLATES = ['heterogeneous_SLA', 'mixed_period_deadline', 'burst_recovery', 'light_attempt_overload']


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''): h.update(b)
    return h.hexdigest()


def write(p, value):
    if not p.resolve().is_relative_to(OUT.resolve()): raise ValueError('successor only')
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8', newline='\n')


def capture():
    target = OUT/'entry.json'
    if target.exists(): return read(target)
    predecessor = WS/'artifacts/stage8_evidence_closure'
    hashes = dict(read(predecessor/'entry.json')['hashes'])
    hashes.update(read(predecessor/'review.json')['input_hashes'])
    for name in ['entry.json', 'review.json']:
        p = predecessor/name; hashes[p.relative_to(ROOT).as_posix()] = sha(p)
    mismatches = [p for p,h in hashes.items() if sha(ROOT/p) != h]
    if mismatches: raise ValueError('predecessor changed '+repr(mismatches[:5]))
    value = dict(id='G8-VQ-INTERFACE-v1', hashes=hashes, protected_files=len(hashes),
        G8=False, old_stop_locks_preserved=True,
        authorization='one final bounded interface attempt; no historical overwrite or tuning search')
    write(target, value); return value


def stats(values):
    return dict(n=len(values), mean=st.mean(values) if values else None,
        sd=st.pstdev(values) if values else None,
        min=min(values) if values else None, max=max(values) if values else None)


def audit():
    capture()
    totals = Counter(); classes = Counter(); by_seed = {}; flow_data = defaultdict(list)
    lags_first = []; lags_last = []; values = defaultdict(list); raw_by_class = defaultdict(list)
    inputs = {}
    for seed in SEEDS:
        counts = Counter()
        for template in TEMPLATES:
            for trace in [801, 802, 803]:
                path = OLD/f'evaluation/replays/active_{template}_trace{trace}_L2_Z_{seed}.json'
                inputs[path.relative_to(ROOT).as_posix()] = sha(path)
                r = read(path); steps = r['active_cost_steps']; obs = r['active_observations'][:-1]
                future = {}; returns = [None]*len(steps)
                for j in reversed(range(len(steps))):
                    for f,g in steps[j]['increments'].items(): future[f] = future.get(f,0.)+float(Fraction(g))
                    returns[j] = dict(future)
                eligible = defaultdict(list)
                settle_index = {}
                for j,step in enumerate(steps):
                    for k in range(step['settlement_start'],step['settlement_end']):
                        for pid in r['proxy_settlements'][k]['packet_ids']: settle_index[pid] = j
                    candidates = obs[j]['candidates']; legal = [p for p in candidates if obs[j]['mask'][p['action']]]
                    raw_weights = [float(Fraction(p['weight'])) for p in legal]
                    if not candidates: group='1_empty'
                    elif len(legal)==1: group='2_single_legal'
                    elif min((p['tier'] for p in candidates), default=2)<2: group='3_multiple_critical'
                    elif len(set(raw_weights))>1: group='5_multiple_debt_different'
                    else: group='4_multiple_same_debt'
                    classes[group] += 1; counts[group] += 1
                    for p in candidates: eligible[p['packet_id']].append(j)
                    weights = {f:float(Fraction(w)) for f,w in step['weights'].items()}
                    for w in weights.values(): values['raw_multiplier'].append(w); values['log_multiplier'].append(math.log1p(w))
                    c0 = sum(w*returns[j].get(f,0.) for f,w in weights.items())
                    conditioned = sum(math.log1p(w)*returns[j].get(f,0.) for f,w in weights.items())
                    values['C0_zero_baseline_return'].append(c0)
                    values['log_zero_baseline_return'].append(conditioned)
                    raw_by_class[group].append(c0)
                    counts['decision_steps'] += 1
                    counts['cost_windows_nonzero'] += any(Fraction(g)!=0 for g in step['increments'].values())
                    counts['cost_windows_positive'] += any(Fraction(g)>0 for g in step['increments'].values())
                    counts['multiplier_nonzero_windows'] += any(w>0 for w in weights.values())
                for row in r['proxy_settlements']:
                    counts['settlement_batches'] += 1
                    counts['Z_changed_batches'] += row['Z_before'] != row['Z_after']
                    counts['positive_miss_batches'] += row['M']>0
                for pid,p in r['packets'].items():
                    f=p['spec']['flow_id']; flow_data[f].append(dict(template=template, seed=seed, trace=trace,
                        generated=1, miss=int(not p['on_time'])))
                    if p['on_time']: continue
                    counts['miss_packets'] += 1
                    j=settle_index[pid]; generation=p['spec']['generation_tick']
                    prior=[k for k in range(j+1) if Fraction(steps[k]['weights'].get(f,'0'))>0]
                    counts['positive_weight_prior_windows_per_miss'] += len(prior)
                    counts['prior_windows_before_generation_per_miss'] += sum(steps[k]['tick']<generation for k in prior)
                    chain=eligible[pid]
                    if chain:
                        lags_first.append(j-chain[0]); lags_last.append(j-chain[-1])
                        counts['miss_with_candidate_chain'] += 1
                        counts['prior_windows_not_candidate_per_miss'] += sum(k not in chain for k in prior)
                    else: counts['miss_without_ready_candidate'] += 1
                for f,z in r['final_debt'].items(): values['final_raw_Z'].append(float(Fraction(z)))
                counts['replays'] += 1
        by_seed[str(seed)] = dict(counts); totals.update(counts)
    training = {}
    for seed in SEEDS:
        path = OLD/f'training/L2_Z/seed{seed}/manifest.json'
        inputs[path.relative_to(ROOT).as_posix()] = sha(path)
        m=read(path); logs=[u for row in m['rows'] for u in row['updates']]
        training[str(seed)] = {key:stats([u[key] for u in logs]) for key in
            ['gradient_norm','max_abs_cost_advantage','constraint_loss','reward_scale','entropy']}
    result=dict(scope='all 60 L2-Z core eval replays, all five seeds; 120 historical training episodes logs',
        totals=dict(totals), decision_classes=dict(classes), by_seed=by_seed,
        deadline_lag_steps=dict(first_ready_candidate=stats(lags_first),last_ready_candidate=stats(lags_last)),
        replay_cost_dispersion={k:stats(v) for k,v in values.items()},
        cost_by_class={k:stats(v) for k,v in raw_by_class.items()},training=training,
        inputs=inputs, limitations=[
            'Replay return dispersion is not policy-gradient variance. Full historical training trajectories/gradient vectors were not saved.',
            'Candidate membership establishes opportunity exposure, not proof that a decision caused a miss.',
            'Earlier decisions can affect later packets indirectly. Pre-generation return credit is not automatically incorrect.',
            'Raw packet-count debt and rate statistics have distinct scales. A common monotone map cannot remove rate dependence while preserving all debt ranks.'])
    write(OUT/'diagnosis.json', result)
    return {k:v for k,v in result.items() if k not in ['inputs','cost_by_class','training']}


if __name__=='__main__':
    value={'capture':capture,'audit':audit}[sys.argv[1]]()
    if sys.argv[1]=='capture': value={k:v for k,v in value.items() if k!='hashes'}
    print(json.dumps(value,ensure_ascii=False,indent=2))
