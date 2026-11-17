"""Uninstrumented-clock profile and exact calendar repair validation."""
import cProfile,pstats
from collections import defaultdict
from fractions import Fraction as F
from dataclasses import replace
from .common import *
from .data import source_states
from .exact import ExactOpportunity,identical,calendar_after
from .structure import calendar
from r20_6g_tsn.structured_rl.opportunity import JointOpportunity
from r20_6g_tsn.structured_rl.contracts import load_settings
from r20_6g_tsn.research.stage8c3c.test_structured import fixture
from rl_training.stage8c4f_approximator import MODEL,public_state

def main():
    counts=0
    for corpus,rid,group,ob,ct,ref,override in source_states():
        if not identical(ExactOpportunity(MODEL).calculate(ob,ct,window_override=override),ref):raise ValueError('calendar repair identity '+rid)
        old=public_state(ob,ct,window_override=override);new=public_state(ob,ct,window_override=calendar(MODEL,ob,ct,override))
        if old!=new:raise ValueError('input changed '+rid)
        counts+=1
    ob,ct,_=fixture(deadlines=(245760,)*8,z=(1,)*8);settings=deepcopy(load_settings());settings['opportunity']['depth']=6
    calculator=JointOpportunity(MODEL,settings);prof=cProfile.Profile();prof.enable();calculator.calculate(ob,ct);prof.disable();ps=pstats.Stats(prof)
    categories=defaultdict(float);functions=[]
    for (file,line,name),(primitive,calls,exclusive,cumulative,callers) in ps.stats.items():
        path=file.replace('\\','/');cat='runtime_other'
        if path.endswith('/fractions.py') or 'math.gcd' in name:cat='exact_rational_arithmetic'
        elif name in ('optimistic_delivery','cqf_boundary'):cat='CQF_queries'
        elif path.endswith('/opportunity.py') and (name in ('h','maximum','tier','protected') or name=='<genexpr>' and line==90):cat='H_retry_scanning'
        elif path.endswith('/opportunity.py') and (name=='legal' or name=='<genexpr>' and line==103):cat='candidate_enumeration'
        elif path.endswith('/opportunity.py') and name=='terminal':cat='terminal_service_time_integral'
        elif path.endswith('/opportunity.py') and (name=='forced' or name=='follow'):cat='TB_rollout_state_control'
        elif path.endswith('/opportunity.py') and name=='calculate':cat='state_calendar_setup'
        elif path.endswith('/opportunity.py') and name=='<genexpr>' and line in (167,168,174,175):cat='vector_assembly'
        categories[cat]+=exclusive
        functions.append(dict(file=file,line=line,name=name,calls=calls,exclusive_sec=exclusive,cumulative_sec=cumulative,category=cat))
    total=sum(categories.values());functions.sort(key=lambda f:-f['exclusive_sec'])
    write('complexity.json',dict(cProfile_total_sec=ps.total_tt,categories_exclusive_sec=dict(categories),category_fraction={k:v/total for k,v in categories.items()},
        functions=functions,calendar_repair_equal_states=counts,causal_input_equal_states=counts,
        identified_late_tick_overhead='Reference calendar regenerates all cycles from zero. Successor starts at tick//period with identical opportunity IDs/resources.',
        clock_scope='cProfile inflation; exclusive partitions sum once; never sum nested cumulative times or substitute for uninstrumented runtime'))
    print('4G calendar repair:',counts,'O and causal-input identities; exclusive profile:',dict(categories),flush=True)

if __name__=='__main__':
    from copy import deepcopy
    main()
