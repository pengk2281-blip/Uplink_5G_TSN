"""Read-only predecessor audit and statistics; no simulation or training entry.

All outputs go to the successor evidence pack. Historical experiments, gate
receipts, precommit hypotheses and their failed outcomes are never rewritten.
"""
from pathlib import Path
import hashlib
import json
import math
import statistics as st
import sys
import zipfile
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
WS = ROOT / 'r20_6g_tsn'
OLD = WS / 'artifacts/stage8_constraint_active'
OUT = WS / 'artifacts/stage8_evidence_closure'
SEEDS = [42, 7, 19, 101, 202]
ARMS = ['L0', 'L1', 'L2_Z', 'L2_E', 'L2_C']
DOCS = ['G8_ACCEPTANCE_DEFINITION_REVIEW.md', 'STAGE8_FINAL_CONTRIBUTIONS.md',
        'STAGE8_FINAL_STATISTICAL_SUMMARY.md', 'STAGE8_EVIDENCE_CLOSURE_INDEX.md']


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write(path, data):
    if not path.resolve().is_relative_to(OUT.resolve()):
        raise ValueError('only successor evidence may be written')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')


def capture():
    target = OUT / 'entry.json'
    if target.exists():
        return read(target)
    old = read(OLD / 'review.json'); completion = read(OLD / 'completion_manifest.json')
    if sha(OLD / 'review.json') != completion['review_sha256']:
        raise ValueError('stale predecessor review')
    hashes = {}
    for source in [read(OLD / 'entry.json')['hashes'], old['input_hashes'], completion['evidence']]:
        for p, h in source.items():
            if p in hashes and hashes[p] != h:
                raise ValueError('conflicting predecessor binding: ' + p)
            hashes[p] = h
    paths = [OLD / 'review.json', OLD / 'completion_manifest.json',
             ROOT / 'docs/proposal/current/开题报告_彭坤鹏.docx']
    paths += sorted((WS / 'docs').glob('STAGE8_*.md'))
    for p in paths:
        relative = p.relative_to(ROOT).as_posix()
        current = sha(p)
        if relative in hashes and hashes[relative] != current:
            raise ValueError('changed predecessor: ' + relative)
        hashes[relative] = current
    failures = [p for p, h in hashes.items() if not (ROOT / p).is_file() or sha(ROOT / p) != h]
    if failures:
        raise ValueError('entry protection failed: ' + repr(failures))
    result = dict(id='G8-EVIDENCE-CLOSURE-v1', G8=False,
                  authorization='evidence grading and acceptance review only; stop algorithm search',
                  hashes=hashes, protected_files=len(hashes),
                  predecessor_independent_VQ_supported=False, stop_VQ_optimization=True)
    write(target, result)
    return result


def paired(values, scale=100):
    xs = [scale * x for x in values]
    mean = st.mean(xs); sd = st.stdev(xs)
    radius = 2.7764451051977987 * sd / math.sqrt(len(xs))
    return dict(n=5, units='percentage_points' if scale == 100 else 'original_units',
                seed_order=SEEDS, differences=xs, mean=mean, sample_sd=sd,
                paired_t95=[mean-radius, mean+radius],
                standardized_paired_effect_dz=mean/sd if sd else None,
                less_than_zero=sum(x < -1e-12 for x in xs),
                ties=sum(abs(x) <= 1e-12 for x in xs),
                greater_than_zero=sum(x > 1e-12 for x in xs))


def summarize():
    capture()
    ev = read(OLD / 'evaluation/review.json'); saved = read(OLD / 'analysis.json')
    protocol = read(WS / 'configs/stage8_constraint_active.json')
    if protocol['seeds'] != SEEDS or protocol['arms'] != ARMS:
        raise ValueError('fixed cohort identity changed')
    recomputed = {}; count = 0
    for name, methods in ev['metrics'].items():
        recomputed[name] = {}
        for identity, row in methods.items():
            m = row['metrics']; flows = list(row['flow']['flows'].values())
            n = sum(f['generated'] for f in flows); ot = sum(f['on_time'] for f in flows)
            if n != m['generated'] or ot != m['on_time'] or len(set(m['denominator_packet_ids'])) != n:
                raise ValueError('denominator mismatch: ' + name + identity)
            rates = [(f['generated'] - f['on_time']) / f['generated'] for f in flows]
            if any(abs(a - f['miss_rate']) > 1e-12 for a, f in zip(rates, flows)):
                raise ValueError('rate mismatch: ' + name + identity)
            excess = [max(0, r - f['epsilon']) for r, f in zip(rates, flows)]
            primary = st.mean(excess) if excess else 0.
            satisfied = sum(x <= 1e-12 for x in excess) / len(excess) if excess else 1.
            if abs(primary - row['primary']) > 1e-12 or abs(satisfied - row['satisfied_fraction']) > 1e-12:
                raise ValueError('saved endpoint mismatch')
            recomputed[name][identity] = dict(primary=primary, worst_flow_miss=max(rates, default=0),
                satisfied_fraction=satisfied, generated=n, on_time=ot,
                violation_count=sum(x > 1e-12 for x in excess), Jain=row['flow']['Jain_on_time'])
            count += 1
    subsets = dict(constraint_active=[n for n in recomputed if any(n.startswith('active_'+t+'_') for t in protocol['primary_templates'])],
                   negative_controls=[n for n in recomputed if any(n.startswith('active_'+t+'_') for t in protocol['negative_controls'])],
                   official83=[n for n in recomputed if not n.startswith('active_')])
    if [len(subsets[k]) for k in subsets] != [12, 6, 83] or count != 2525:
        raise ValueError('cohort or arm missing')
    result = {}
    for subset, names in subsets.items():
        averages = {}
        for seed in SEEDS:
            averages[str(seed)] = {}
            for arm in ARMS:
                rows = [recomputed[n][f'{arm}:{seed}'] for n in names]
                value = {k: st.mean(r[k] for r in rows) for k in ['primary', 'worst_flow_miss', 'satisfied_fraction', 'Jain']}
                value.update(on_time=sum(r['on_time'] for r in rows),
                             generated=sum(r['generated'] for r in rows),
                             violation_count=sum(r['violation_count'] for r in rows))
                value['on_time_ratio'] = value['on_time'] / value['generated']
                reference = saved['endpoints'][subset]['averages'][str(seed)][arm]
                if any(abs(value[k] - reference[k]) > 1e-12 for k in value if k != 'generated'):
                    raise ValueError('saved aggregate mismatch')
                averages[str(seed)][arm] = value
        comparisons = {}
        for other in ['L1', 'L2_E', 'L2_C']:
            rows = {}
            for key in ['primary', 'worst_flow_miss', 'satisfied_fraction', 'on_time_ratio', 'Jain', 'violation_count']:
                rows[key] = paired([averages[str(s)]['L2_Z'][key] - averages[str(s)][other][key] for s in SEEDS],
                                   scale=1 if key in ['Jain', 'violation_count'] else 100)
            original = saved['endpoints'][subset]['comparisons'][other]
            if any(abs(a/100 - b) > 1e-12 for a, b in zip(rows['primary']['paired_t95'], original['paired_seed_t95'])):
                raise ValueError('saved CI mismatch')
            rows['predeclared_success'] = original['success']
            comparisons[other] = rows
        h = paired([averages[str(s)]['L1']['on_time_ratio'] - averages[str(s)]['L0']['on_time_ratio'] for s in SEEDS])
        result[subset] = dict(cases=len(names), seed_averages=averages, Z_minus=comparisons, H_minus_L0_on_time=h)
    output = dict(id='G8-EVIDENCE-CLOSURE-v1', independently_recomputed_summaries=count,
                  method='raw generated/on-time counts -> per-flow rates -> fixed cohort averages -> paired seed t95',
                  primary_hypothesis_unchanged=True, predeclared_independent_VQ_supported=False,
                  additional_statistics='secondary/exploratory, unadjusted pointwise intervals, no new hypothesis acceptance',
                  uncertainty='five training seeds conditional on fixed trace suite; no population reliability guarantee',
                  no_cohort_pooling=True, cohorts=result, G8=False, stop_VQ_optimization=True)
    write(OUT / 'statistics.json', output)
    return output


def review():
    entry = read(OUT / 'entry.json')
    mismatches = [p for p, h in entry['hashes'].items() if not (ROOT / p).is_file() or sha(ROOT / p) != h]
    data = read(OUT / 'statistics.json'); claims = read(OUT / 'claims.json')
    from r20_6g_tsn.verification.stage7_readiness import verified_stage7
    title_path = ROOT / 'docs/proposal/current/开题报告_彭坤鹏.docx'
    ns = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    with zipfile.ZipFile(title_path) as z:
        tree = ET.fromstring(z.read('word/document.xml'))
    paragraphs = [''.join(t.text or '' for t in p.findall('.//w:t', ns)) for p in tree.findall('.//w:p', ns)]
    title = '面向6G-TSN混合流的虚拟队列引导强化学习调度研究'
    reg = read(OLD / 'regression.json'); old = read(OLD / 'review.json')
    checks = dict(protected_bytes=not mismatches, G1_G7=verified_stage7(),
                  title_verified_unchanged=title in paragraphs,
                  all_2525_summaries=data['independently_recomputed_summaries']==2525,
                  primary_success_not_reclassified=not old['independent_VQ_supported'] and not data['predeclared_independent_VQ_supported'],
                  original_518_receipts_authenticated=reg==dict(ordinary_passed=True, ordinary_tests=518, formal_passed=True, formal_tests=518),
                  no_search_lock_preserved=old['stop_VQ_optimization'] and claims['stop_VQ_optimization'],
                  no_gate_revision_adopted=claims['acceptance_review']['status']=='proposal_not_adopted' and not claims['G8'],
                  modeling_not_claimed_original=not claims['virtual_queue']['classical_recursion_is_original'],
                  mechanism_not_equated_to_performance=claims['virtual_queue']['constraint_channel_implemented'] and not claims['virtual_queue']['stable_independent_performance_verified'],
                  no_theoretical_guarantee=not claims['virtual_queue']['stability_proved'],
                  documents_present=all((WS / 'docs' / n).is_file() for n in DOCS))
    paths = [OUT / 'entry.json', OUT / 'statistics.json', OUT / 'claims.json', Path(__file__).resolve()]
    paths += [WS / 'docs' / n for n in DOCS]
    value = dict(id='G8-EVIDENCE-CLOSURE-v1', evidence_closure_passed=all(checks.values()),
                 G1_G7=checks['G1_G7'], G8=False, independent_VQ_supported=False,
                 stop_VQ_optimization=True, acceptance_revision_adopted=False,
                 checks=checks, protected_files=len(entry['hashes']), mismatches=mismatches,
                 software_tests='518 prior ordinary + formal tests authenticated; not rerun; no algorithm/test change',
                 input_hashes={p.relative_to(ROOT).as_posix():sha(p) for p in paths})
    write(OUT / 'review.json', value)
    return {k:v for k,v in value.items() if k != 'input_hashes'}


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'capture':
        r = capture(); print(json.dumps({k:v for k,v in r.items() if k != 'hashes'}, ensure_ascii=False))
    elif mode == 'summarize':
        r = summarize(); print(json.dumps({k:v for k,v in r.items() if k != 'cohorts'}, ensure_ascii=False))
    elif mode == 'review':
        r = review(); print(json.dumps(r, ensure_ascii=False, indent=2)); raise SystemExit(0 if r['evidence_closure_passed'] else 2)
    else:
        raise ValueError('only capture, summarize, review are permitted; no training mode')
