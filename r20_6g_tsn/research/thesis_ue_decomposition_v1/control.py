"""One frozen candidate: UE-local scores with original arithmetic near ties."""
import builtins
import math
from itertools import product

from ..thesis_message_service_v1 import controls as C
from ..thesis_message_service_v1.projection import transition


def original_score(obs, action):
    # Preserve the original closed score function's order and arithmetic exactly.
    value = 0.
    for bits in product((False,True),repeat=len(action)):
        weight = math.prod(.9 if b else .1 for b in bits)
        state = transition(obs,action,bits)
        value += weight*sum(C.completion_probability(state,m) for m in state.messages)
    return value,len(action),sum(p.size for c in action for p in c.parts)


def captured_original(obs, actions):
    """Observe the original max's score calls without changing evaluation order."""
    scores = {}
    if 'max' in C.__dict__:
        raise RuntimeError('unexpected control-module max override')
    def capture(items, *, key):
        def record(item):
            result = key(item)
            scores[item] = result
            return result
        return builtins.max(items,key=record)
    C.max = capture
    try:
        action = C.completion_marginal(obs,actions)
    finally:
        del C.max
    if len(scores)!=len(actions):
        raise RuntimeError('original score capture incomplete')
    return action,scores


def local_scores(obs, actions):
    baseline = transition(obs,(),())
    per_ue = {}
    base = 0.
    for m in baseline.messages:
        p = C.completion_probability(baseline,m)
        base += p
        per_ue.setdefault(m.ue,[]).append(m)
    increments = {}
    commands = sorted({c for action in actions for c in action})
    for cmd in commands:
        messages = per_ue[cmd.ue]
        old = sum(C.completion_probability(baseline,m) for m in messages)
        expect = 0.
        for success in (False,True):
            successor = transition(obs,(cmd,),(success,))
            expect += (.9 if success else .1)*sum(C.completion_probability(successor,m) for m in messages)
        increments[cmd] = expect-old
    scores = {a:(math.fsum([base]+[increments[c] for c in a]),
                 len(a),sum(p.size for c in a for p in c.parts)) for a in actions}
    if not all(math.isfinite(s[0]) for s in scores.values()):
        raise RuntimeError('nonfinite decomposed score')
    return scores,len(commands)


def choose(obs, actions, *, audit=False):
    local,ncommands = local_scores(obs,actions)
    tolerance = 1e-10*max(1,len(obs.messages))
    top = max(x[0] for x in local.values())
    contenders = tuple(a for a in actions if top-local[a][0]<=2*tolerance)
    exact = {a:original_score(obs,a) for a in contenders}
    selected = max(contenders,key=exact.get)
    info = {'actions':len(actions),'local_commands':ncommands,'recomputed':len(contenders),
            'tolerance':tolerance}
    if audit:
        original,scores = captured_original(obs,actions)
        error = max(abs(scores[a][0]-local[a][0]) for a in actions)
        raw = max(actions,key=local.get)
        info.update(max_score_error=error,raw_action_mismatch=raw!=original,
                    compatible_action_mismatch=selected!=original,
                    contender_score_bitwise_equal=all(exact[a]==scores[a] for a in contenders),
                    score_rows=[{'action':repr(a),'original':scores[a],'local':local[a]} for a in actions])
        info['equivalence_passed'] = (error<=tolerance and selected==original and info['contender_score_bitwise_equal'])
    return selected,info
