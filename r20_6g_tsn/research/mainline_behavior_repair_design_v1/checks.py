"""Independent rational fixtures and immutable state-machine counterexamples."""
from decimal import Decimal
from fractions import Fraction as F
import ast
import json
import math
from pathlib import Path
from time import monotonic
from .numeric_spec import risks, compare, greedy, binary_weight_risks, relative_identity, validate, Interval
from .transaction_spec import FIELDS, Payload, Plan, Audit, Proposal, attempt
from .gate_spec import displacement_safe, objective_safe, witness_constraints, classify, window_verdict

ROOT = Path(__file__).resolve().parents[3]


def exp_negative_reference(x):
    """Independent exact Taylor bound, only for fixed |logit gap| <= 10 fixtures."""
    assert 0 <= x <= 10
    term = total = F(1)
    for n in range(1, 257):
        term = term * x / n
        total += term
    next_term = term * x / 257
    remainder = next_term / (1 - x / 258)
    return F(1) / (total + remainder), F(1) / total


def reference_risks(logits, scores, mask):
    # No primary interval arithmetic, exp function or risk routine is reused.
    domain = [j for j in range(len(mask)) if mask[j]]
    topz = max(F.from_float(float(logits[j])) for j in domain)
    topg = max(F(scores[j]) for j in domain)
    weighted = [(exp_negative_reference(topz - F.from_float(float(logits[j]))), topg - F(scores[j])) for j in domain]
    denominator = (sum(w[0] for w, _ in weighted), sum(w[1] for w, _ in weighted))
    out = {}
    for name in ('expected', 'high'):
        coefficients = [r if name == 'expected' else F(int(r > F(1, 20))) for _, r in weighted]
        numerator = (sum(w[0] * c for (w, _), c in zip(weighted, coefficients)),
                     sum(w[1] * c for (w, _), c in zip(weighted, coefficients)))
        out[name] = (numerator[0] / denominator[1], numerator[1] / denominator[0])
    return out


def main():
    start = monotonic()
    names = []

    def check(name, value):
        if not value:
            raise AssertionError(name)
        names.append(name)

    def rejected(name, call):
        try:
            call()
        except ValueError:
            names.append(name)
            return
        raise AssertionError(name)

    inf = -math.inf
    keys = ((10, 'p1'), (20, 'p2'), (30, 'p3'))
    check('teacher optimal set allows a different optimal action', greedy([0., 1., inf], ['1', '1', '0'], [True, True, False], keys) == (1, F(0)))
    check('exact tie uses deadline and packet ID', greedy([0., 0.], ['1', '0'], [True, True], ((20, 'p1'), (10, 'p2')))[0] == 1)
    check('strict nextafter logit beats deadline without tolerance', greedy([0., math.nextafter(0., 1.)], ['1', '0'], [True, True], ((0, 'p1'), (1, 'p2')))[0] == 1)
    rejected('empty legal set rejected', lambda: validate([inf], ['0'], [False]))
    rejected('nonfinite legal logit rejected', lambda: validate([math.nan], ['0'], [True]))
    rejected('finite illegal logit rejected', lambda: validate([0., 0.], ['1', '0'], [True, False]))
    rejected('sampling illegal mass rejected', lambda: binary_weight_risks([.9, .1], ['1', '0'], [True, False]))
    rejected('zero sampling mass rejected', lambda: binary_weight_risks([0., 0.], ['1', '0'], [True, True]))

    fixtures = [([0., -2.], ['1', '0'], [True, True]),
                ([0., -.1, -.1], ['1', '0', '99/100'], [True]*3),
                ([0., -.2, -10.], ['1', '0', '99/100'], [True]*3),
                ([0., 2., 1.], ['100', '99', '0'], [True]*3),
                ([0., 1., inf], ['1', '1', '0'], [True, True, False]),
                ([0., -1.], ['1', '19/20'], [True, True])]
    for index, (logits, scores, mask) in enumerate(fixtures):
        ref = reference_risks(logits, scores, mask)
        for precision in (80, 160):
            actual = risks(logits, scores, mask, precision)
            check(f'independent rational exp/ratio enclosure fixture {index} precision {precision}',
                  all(F(actual[k].lower) <= ref[k][0] <= ref[k][1] <= F(actual[k].upper) for k in ref))

    old = [0., -2.]; new = [0., -1.]
    result = compare(old, new, ['1', '0'], [True, True])
    check('greedy unchanged can increase both sampling risks', greedy(old, ['1','0'], [True]*2, keys[:2])[0] ==
          greedy(new, ['1','0'], [True]*2, keys[:2])[0] and all(q['status'] == 'CERTIFIED_INCREASE' for q in result.values()))
    old = [0., -.1, -.1]; new = [0., -.2, -10.]
    result = compare(old, new, ['1', '0', '99/100'], [True]*3)
    check('all teacher margins improve but expected and high risk rise',
          all(new[0]-new[j] > old[0]-old[j] for j in (1,2)) and all(q['status'] == 'CERTIFIED_INCREASE' for q in result.values()))
    result = compare([0., 2., 1.], [0., 1., -10.], ['100','99','0'], [True]*3)
    check('distribution progress does not mean greedy correction', result['expected']['strict_decrease'] and
          greedy([0., 1., -10.], ['100','99','0'], [True]*3, keys)[1] == F(1))
    check('small positive teacher shift need not cross an error boundary',
          greedy([.1, 2.], ['1','0'], [True]*2, keys[:2])[1] == F(1))
    check('uniform shift is exact relative-logit identity',
          relative_identity([0., -2.], [4., 2.], (0,1)) and all(q['status'] == 'IDENTITY' for q in
          compare([0., -2.], [4., 2.], ['1','0'], [True]*2).values()))
    check('single legal domain has algebraic zero risk', all(q['status'] == 'IDENTITY' for q in
          compare([0., inf], [9., inf], ['1','0'], [True, False]).values()))
    check('all optimal domain has algebraic zero risk', all(q['status'] == 'IDENTITY' for q in
          compare([0., 1.], [2., -1.], ['1','1'], [True]*2).values()))
    check('strict 1/20 high-regret threshold excludes equality', binary_weight_risks([.5,.5], ['1','19/20'], [True]*2)['high'] == 0)
    bw = binary_weight_risks([.1, .2], ['1','0'], [True]*2)
    check('binary nominal weights normalized exactly without assuming sum=1', bw['expected'] == F.from_float(.2)/(F.from_float(.1)+F.from_float(.2)))
    # A non-identical shift far below 160-digit resolution must be rejected.
    result = compare([0., -1.], [1e-200, -1.], ['1','0'], [True]*2)
    check('near-zero nonidentity is unresolved, never tolerance-safe', all(q['status'] == 'UNRESOLVED_REJECT' and q['precision'] == 160 for q in result.values()))

    check('actual displacement below five percent is rejected', not displacement_safe([0.], [.049], [1.]))
    check('actual displacement above original radius is rejected', not displacement_safe([0.], [1.01], [1.]))
    check('actual nondegenerate displacement inside radius can pass', displacement_safe([0.], [.1], [1.]))
    check('rounded addition producing no actual move is rejected', not displacement_safe([1e20], [1e20+1.], [1.]))
    check('value improvement cannot compensate policy objective rise', not objective_safe(1., 1.01, 10., 0.))
    check('policy improvement cannot compensate value objective rise', not objective_safe(1., .9, 1., 1.01))
    check('BC omits rather than invents a value update', objective_safe(1., .9) and not objective_safe(1., .9, 0., None))
    check('finite policy scalar has no added numerical safety tolerance', not objective_safe(1., math.nextafter(1., math.inf)))
    q, ok = witness_constraints([2.,1.,0.], [.5,3.,.4], ['1','1','0'], [True]*3, keys)
    check('fixed witness permits another teacher-optimal winner', q == 0 and ok and greedy([.5,3.,.4], ['1','1','0'], [True]*3, keys)[0] == 1)
    q, ok = witness_constraints([2.,1.,0.], [.3,3.,.4], ['1','1','0'], [True]*3, keys)
    check('witness rejection is conservative and not global infeasibility', not ok and greedy([.3,3.,.4], ['1','1','0'], [True]*3, keys)[1] == 0)
    row = dict(old=[0.,1.], new=[.5,1.], old_weights=[.3,.7], new_weights=[.4,.6],
               scores=['1','0'], mask=[True]*2, keys=keys[:2], critical=True)
    check('full gate separates safe distribution progress from correction', classify([row], [0], True, True) == 'SAFE_PROGRESS')
    corrected = dict(row, new=[2.,1.], new_weights=[.7,.3])
    check('full gate requires actual entry error correction', classify([corrected], [0], True, True) == 'SAFE_CORRECTION')
    binary_bad = dict(corrected, new_weights=[.2,.8])
    check('ideal-softmax improvement cannot conceal nominal binary risk increase', classify([binary_bad], [0], True, True) == 'UNSAFE')
    binary_same = dict(row, new_weights=row['old_weights'])
    check('unchanged actual sampling weights are not effective distribution progress', classify([binary_same], [0], True, True) == 'SAFE_NO_PROGRESS')
    check('norm and objective failures veto otherwise correcting actions', classify([corrected], [0], False, True) == 'UNSAFE' and
          classify([corrected], [0], True, False) == 'UNSAFE')
    check('zero-error denominator is NA and cannot certify learning', classify([corrected], [], True, True) == 'PRESERVATION_ONLY_NA')
    check('all rejected positions fail at original window deadline', window_verdict(40,40,40,['1'],['1'],True) == 'FAIL_ALL_REJECTED')
    check('distribution-only progress cannot extend correction deadline', window_verdict(40,40,0,['1'],['1'],True) == 'FAIL_NO_CORRECTION')
    check('fixed complete window with a real correction can pass', window_verdict(40,40,2,['1'],['0'],True) == 'PASS_FINITE_CORRECTION')
    check('unfinished window is not filled with assumed success', window_verdict(40,39,0,['1'],['0'],True) == 'INCOMPLETE')
    check('endpoint correction cannot hide an uncertified intervening step', window_verdict(40,40,0,['1'],['0'],False) == 'FAIL_UNCERTIFIED_STEP')

    def payload(tag):
        return Payload(tuple((key, (tag + ':' + key).encode()) for key in FIELDS))

    live = payload('original')
    plan = Plan((('batch0', b'rng0'), ('batch1', b'rng1')))
    audit = Audit(plan.digest())
    rejected_proposal = Proposal(live.digest(), 0, 'batch0', payload('unsafe'), False)
    after, log = attempt(live, audit, plan, rejected_proposal)
    check('reject preserves complete policy/value/optimizer/RNG/counter payload', after is live and after.digest() == live.digest())
    check('reject advances external plan cursor once without committed RNG change', log.cursor == 1 and log.rejected == 1 and
          dict(after.entries)['learner_sampling_rng'] == dict(live.entries)['learner_sampling_rng'])
    rejected('old rejected sampling position cannot be retried', lambda: attempt(after, log, plan, rejected_proposal))
    entries = tuple((k, b'rng1' if k == 'learner_sampling_rng' else v) for k,v in payload('accepted').entries)
    candidate = Payload(entries)
    accepted_proposal = Proposal(live.digest(), 1, 'batch1', candidate, True)
    committed, done = attempt(live, log, plan, accepted_proposal)
    check('accept publishes complete payload and planned tail RNG', committed is candidate and done.cursor == 2 and done.accepted == 1)
    rejected('fixed schedule cannot append a third position', lambda: attempt(committed, done, plan, accepted_proposal))
    original_log = Audit(plan.digest(), cursor=1)
    rollback, failed = attempt(live, original_log, plan, accepted_proposal, fault=True)
    check('publish-fault reference rolls back all fields and retains failure record', rollback is live and
          failed.attempts[-1][2] == 'PUBLISH_EXCEPTION_ROLLBACK' and failed.rejected == 1)
    bad = Proposal('stale', 0, 'batch0', payload('bad'), True)
    rejected('stale parent cannot commit', lambda: attempt(live, audit, plan, bad))
    rejected('incomplete optimizer/RNG payload rejected', lambda: Payload(live.entries[:-1]))

    config = json.loads((ROOT/'r20_6g_tsn/configs/mainline_behavior_repair_design_v1.json').read_text(encoding='utf-8'))
    check('18 original cells and unchanged original 40-position window',
          len(config['variants'])*len(config['seeds'])*len(config['checkpoints']) == 18 and
          2*math.ceil(2560/128) == 40)
    check('all current research-operation permissions and counts remain zero', not config['training_permission'] and
          not config['adopted_for_execution'] and all(v == 0 for k,v in config['this_delivery'].items() if k != 'design_check_seconds'))
    tree = ast.parse((ROOT/'rl_training/stage8c4n_learning.py').read_text(encoding='utf-8'))
    methods = {node.name: node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    update = ast.get_source_segment((ROOT/'rl_training/stage8c4n_learning.py').read_text(encoding='utf-8'), methods['update'])
    check('original source commits policy before value and consumes sampling RNG',
          update.index('self.opt.step()') < update.index('self.vopt.step()') and
          'generator=self.rng' in update and 'self.teacher_exposures+=' in update)
    check('original optimizer radius remains distinct from safety tolerances',
          config['prospective_gate']['minimum_displacement_fraction_of_original_Adam'] == '1/20' and
          config['numerical_certificate']['tolerance_is_not_safety_allowance'])
    seconds = monotonic() - start
    assert seconds <= config['this_delivery']['design_check_seconds']
    return dict(passed=True, checks=len(names), names=names, seconds=seconds,
                independent_numeric_reference='exact 256-term rational Taylor exp bounds; no Decimal.exp reuse',
                transaction_scope='immutable byte-payload specification only; no real learner/tensor adapter',
                research_data_numeric_recomputations=0, policy_forwards=0, gradients=0, solver_calls=0,
                optimizer_steps=0, environment_replays=0)


if __name__ == '__main__':
    print(json.dumps(main(), ensure_ascii=False, indent=2))
