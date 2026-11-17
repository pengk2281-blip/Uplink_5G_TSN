from .common import *

def main():
    t=read(OUT/'N1_tests.json');c=read(CONFIG);e=read(OUT/'entry.json')
    old=read(PRE/'review.json')
    checks=dict(history_unchanged=not integrity(),frozen_split=set(c['train']).isdisjoint(c['validation']),
        exact_O_frozen=sha(TRACES)==e['trace_sha'],tests=t['passed'],no_training=t['policy_optimizer_steps']==0,
        prior_review=old['evidence_complete'] and old['Stage8C4M']=='No-Go' and old['RL_role']=='E4',
        G1_G7=all(old['gates'][f'G{i}'] for i in range(1,8)),G8_false=not old['gates']['G8'],
        no_V3_or_8C5=not e['V3_created'] and not e['Stage8C5_allowed'],
        no_held_out=not e['held_out_semantic_access'],bounded_budget=c['episodes']==6 and c['seeds']==[42,7,19])
    r=dict(id='STAGE8C4N-N1-REVIEW-v1',passed=all(checks.values()),checks=checks,
           policy_optimizer_steps=0,N2_allowed=all(checks.values()),G8=False,Stage8C5_allowed=False,V3_allowed=False)
    write('N1_review.json',r);print(r,flush=True)
    if not r['passed']:raise SystemExit(2)

if __name__=='__main__':main()
