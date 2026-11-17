"""Isolated terminal-cost, proposal and qualification contracts. No environment."""
from fractions import Fraction as F
import math

COST_KEYS=('time_excess','average_excess','worst_flow_miss','on_time_ratio','satisfied_ratio')
SIGNS=(1,1,1,-1,-1)
TAU=F(1,100000000)
KL_LIMIT=F(1,100)
BACKTRACKING=(F(1),F(1,2),F(1,4),F(1,8))


def number(value):
    if isinstance(value,bool):raise ValueError('boolean is not a cost')
    if isinstance(value,float) and not math.isfinite(value):raise ValueError('nonfinite cost')
    return value if isinstance(value,F) else F(str(value))


def vector(values):
    if len(values)!=5:raise ValueError('five signed cost differences required')
    return tuple(number(v) for v in values)


def terminal_costs(summary,settings):
    """Accept only a terminal aggregate projection, not simulator/private records.

    Cost equivalence does not certify provenance or full delivery of raw reports.
    """
    if set(summary)!={'accounting_tick','final_release_tick','full_FLUSH','flows'}:
        raise ValueError('terminal aggregate schema mismatch')
    h=summary['accounting_tick']
    if summary['full_FLUSH'] is not True or type(h) is not int or h!=64*settings['ticks_per_ms']:
        raise ValueError('original horizon / full FLUSH required')
    if h%settings['receiver_cycle_ticks'] or summary['final_release_tick']!=h+settings['receiver_delay_ticks']:
        raise ValueError('original accounting/release clock required')
    flows=[]
    for row in sorted(summary['flows'],key=lambda r:r['flow']):
        if set(row)!={'flow','traffic_class','N','M','U_ticks'}:raise ValueError('public flow projection required')
        fid=row['flow'];kind=row['traffic_class'];n=row['N'];m=row['M'];u=row['U_ticks']
        if fid not in ('A0','A1','B0','B1') or kind!=fid[0]:raise ValueError('original four-flow contract required')
        if any(type(v) is not int for v in (n,m,u)) or n<=0 or not 0<=m<=n or not 0<=u<=h:
            raise ValueError('invalid cumulative counts')
        contract=settings['contracts'][kind];rate=F(m,n);epsilon=number(contract['epsilon'])
        time_ratio=F(u,h) if kind=='A' else None
        eta=number(contract['eta_time']) if kind=='A' else None
        if kind=='B' and u:raise ValueError('no B time channel')
        flows.append(dict(flow=fid,N=n,M=m,rate=rate,epsilon=epsilon,time_ratio=time_ratio,eta=eta,
            satisfied=rate<=epsilon and (time_ratio is None or time_ratio<=eta)))
    if [r['flow'] for r in flows]!=['A0','A1','B0','B1']:raise ValueError('missing/duplicate flow')
    aa=[r for r in flows if r['time_ratio'] is not None]
    total_n=sum(r['N'] for r in flows);total_m=sum(r['M'] for r in flows)
    return dict(time_excess=sum(max(F(0),r['time_ratio']-r['eta']) for r in aa)/len(aa),
        average_excess=sum(max(F(0),r['rate']-r['epsilon']) for r in flows)/len(flows),
        worst_flow_miss=max(r['rate'] for r in flows),on_time_ratio=F(total_n-total_m,total_n),
        satisfied_ratio=F(sum(r['satisfied'] for r in flows),len(flows)))


def cost_delta(values,reference):
    return tuple(100*s*(number(values[k])-number(reference[k])) for k,s in zip(COST_KEYS,SIGNS))


def mean_cost(deltas):
    if not deltas:raise ValueError('empty assessment')
    rows=[vector(r) for r in deltas]
    return tuple(sum(r[j] for r in rows)/len(rows) for j in range(5))


def feasible(deltas):
    return all(v<=TAU for v in vector(deltas)[1:])


def proposal_gate(mean,proxy,kl):
    """Evaluate one supplied proposal; never manufactures a new backtracking point."""
    m=vector(mean);p=vector(proxy);kl=number(kl)
    mode='TIME' if feasible(m) else 'REPAIR'
    reasons=[]
    if kl>KL_LIMIT:reasons.append('KL_LIMIT')
    caps=tuple(F(0) if mode=='TIME' or m[j]<=TAU else m[j] for j in range(1,5))
    failures=[j for j in range(1,5) if p[j]>caps[j-1]+TAU]
    if failures:reasons.append('SIDE_BOUNDARY')
    current_positive=sum(max(v,F(0)) for v in m[1:])
    proxy_positive=sum(max(v,F(0)) for v in p[1:])
    progress=feasible(p) or proxy_positive<current_positive-TAU
    if mode=='TIME' and p[0]>m[0]+TAU:reasons.append('TIME_REGRESSION')
    if mode=='REPAIR' and not progress:reasons.append('NO_REPAIR_PROGRESS')
    accepted=not reasons
    return dict(proposal_passed=accepted,mode=mode,reasons=reasons,side_caps=caps,
        side_boundary_failures=failures,proxy_feasible=feasible(p),repair_progress=progress,
        current_positive_violation=current_positive,proxy_positive_violation=proxy_positive,
        status=('PROPOSAL_PASS_'+mode) if accepted else 'PROPOSAL_REJECTED',
        deployment_qualified=False,qualification_evidence='not evaluated by proposal gate')


def aggregate_assessment(deltas):
    """Common assessment for sampled and greedy terminal results, if actually present."""
    rows=[vector(r) for r in deltas];mean=mean_cost(rows)
    if len(rows)<2:raise ValueError('deletion sensitivity requires at least two records')
    deletion=[mean_cost(rows[:j]+rows[j+1:]) for j in range(len(rows))]
    return dict(samples=len(rows),mean_cost_delta_pp=mean,side_feasible=feasible(mean),
        max_positive_side_residual_pp=max(F(0),*mean[1:]),
        substantive_time_gain=mean[0]<=-F(1,100),positive_time_samples=sum(r[0]<-TAU for r in rows),
        deletion_cost_vectors=deletion,
        all_deletions_joint_positive=all(feasible(r) and r[0]<-TAU for r in deletion),
        business_screen=feasible(mean) and mean[0]<=-F(1,100)
            and all(feasible(r) and r[0]<-TAU for r in deletion))


def deployment_eligibility(sampled,greedy,public_report_ingress_verified):
    """Three-valued eligibility. None is missing evidence, never a passing value."""
    missing=[];failed=[]
    for mode,evidence in (('sampled',sampled),('greedy',greedy)):
        if evidence is None:
            missing.append(mode+'_FIXED_POLICY_ASSESSMENT')
            continue
        if evidence['mode']!=mode or evidence['fixed_policy'] is not True:
            missing.append(mode+'_INVALID_FIXED_POLICY_EVIDENCE')
            continue
        if not evidence['complete_scope'] or not evidence['full_FLUSH']:
            missing.append(mode+'_INCOMPLETE_SCOPE_OR_FLUSH')
        if not evidence['assessment']['side_feasible']:failed.append(mode+'_SIDE_INFEASIBLE')
    if sampled is not None and greedy is not None:
        if sampled['actor_hash']!=greedy['actor_hash'] or sampled['scope']!=greedy['scope']:
            missing.append('POLICY_IDENTITY_OR_SCOPE_MISMATCH')
    if public_report_ingress_verified is not True:missing.append('PUBLIC_REPORT_INGRESS_UNVERIFIED')
    status='FAILED' if failed else 'UNKNOWN' if missing else 'QUALIFIED_EMPIRICALLY'
    gain=None if greedy is None else greedy['assessment']['business_screen']
    return dict(status=status,deployment_qualified=status=='QUALIFIED_EMPIRICALLY',missing=missing,failed=failed,
        greedy_business_screen=gain,strict_SLA_or_population_safety_certified=False)
