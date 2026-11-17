"""Hash-bound TRAIN public suffix only; no environment, learner or evaluation.

Warm-start the public adapter at an existing checkpoint and commit only the
recorded behavior metadata. Deliver feedback solely when its original public
timestamp is visible. Validate another saved boundary and the complete end.
The callback receives only public state, never private rewards or arrivals.
"""
import copy
import time
from r20_6g_tsn.research import kj1_deterministic_recovery_core_v1 as K
from r20_6g_tsn.research import kj1_bc_train_public_states_v2 as R


def selection(rows, windows_ms, per_window, start_index):
    result=[];windows=[]
    for ms in windows_ms:
        candidates=[i for i in range(start_index,len(rows))
                    if ms*K.A.MS <= rows[i]['tick'] < (ms+1)*K.A.MS]
        chosen=candidates[:per_window]
        if not chosen:raise ValueError('registered TRAIN window absent')
        result.extend(chosen)
        windows.append(dict(ms=ms,available=len(candidates),selected=chosen))
    if result != sorted(set(result)):raise ValueError('overlapping window selection')
    return result,windows


def reconstruct(start, middle, complete, *, selected, guard, callback, install):
    began=time.perf_counter()
    binding=complete['binding']
    R._validate_binding(complete,binding,complete=True)
    for item in (start,middle):R._validate_binding(item,binding,complete=False)
    first=start['loop']['journal_rows'];mid=middle['loop']['journal_rows']
    rows=complete['rows'];last=len(rows)
    if not first<mid<last or not selected or selected[0]<first or selected[-1]>=last:
        raise ValueError('invalid fixed suffix bounds')
    # Reuse exact complete-journal/action identity, not just endpoint counts.
    for item in (start,middle):
        n=item['loop']['journal_rows']
        if K.state_hash(item['rows']) != K.state_hash(rows[:n]):
            raise ValueError('saved behavior prefixes differ')
    owner=start['runner'].public
    owner.guard=guard;install(owner)
    loop={k:copy.deepcopy(start['loop'][k]) for k in ('control_index','open','grants','journal_rows')}
    cursor=start['runner'].cursor
    records=complete['runner'].runtime._public
    ticks=tuple(K.C.control_ticks(complete['end_tick']))
    selected=set(selected);checks=[];callbacks=0;callback_seconds=0.;observes=0

    def observe(point):
        nonlocal cursor,observes
        additions=[]
        while cursor<len(records) and records[cursor][0]<point:
            additions.append(records[cursor]);cursor+=1
        owner.observe(point,additions);observes+=1

    def open_control():
        observe(ticks[loop['control_index']]);loop['open']=True

    def compare(target,name):
        if target['loop']['open'] and not loop['open']:open_control()
        if any(loop[k]!=target['loop'][k] for k in loop):raise ValueError(name+' loop differs')
        if cursor!=target['runner'].cursor:raise ValueError(name+' feedback cursor differs')
        actual=R.public_fingerprint(owner);expected=R.public_fingerprint(target['runner'].public)
        if actual!=expected:raise ValueError(name+' complete public/debt state differs')
        checks.append(dict(boundary=name,actual=actual,expected=expected,passed=True))

    for index in range(first,last):
        guard()
        if index==mid:compare(middle,'independent_saved_995ms')
        if not loop['open']:open_control()
        row=rows[index]
        if (row['tick'],row['used'])!=(owner.tick,owner.used):raise ValueError('recorded tick/DCI mismatch')
        if index in selected:
            # Fingerprinting only the callback boundaries is adequate for this
            # new warm-start route; unchanged full menu algorithms are reused.
            marker=R.public_fingerprint(owner)
            t=time.perf_counter()
            callback(owner,dict(row_index=index,source_binding=binding,**row,
                                public_only=True,future_feedback_passed=False))
            callback_seconds+=time.perf_counter()-t;callbacks+=1
            if marker!=R.public_fingerprint(owner):raise ValueError('callback mutated public state')
        action=K.decode(row)
        if action.kind=='advance':
            if action!=owner.menu().advance:raise ValueError('recorded advance destination')
            loop['open']=False;loop['control_index']+=1
        else:owner.commit(action);loop['grants']+=1
        loop['journal_rows']+=1
    # The original complete runner performs its final observation at 1005 ms.
    if owner.tick<complete['end_tick']:observe(complete['end_tick'])
    compare(complete,'independent_complete_1005ms')
    if callbacks!=len(selected):raise ValueError('incomplete fixed coverage sample')
    return dict(passed=True,first_original_row=first,last_original_row=last,
        replayed_public_action_rows=last-first,callbacks=callbacks,observes=observes,
        source_binding=binding,checks=checks,full_business_denominator=11500,
        wall_seconds=time.perf_counter()-began,callback_seconds=callback_seconds,
        environment_steps=0,policy_actions_executed=0,optimizer_updates=0,
        arrivals_rewards_values_or_future_feedback_given_to_callback=False)
