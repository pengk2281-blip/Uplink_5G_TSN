from decimal import Context,Decimal,ROUND_FLOOR,ROUND_CEILING,ROUND_HALF_EVEN,Inexact,Overflow
from time import monotonic,perf_counter
from statistics import median
import math
from .common import *
from .fixtures import cases,workload
from .numeric import ExpMemo,risks,coefficients
from .difference import difference
from ..mainline_behavior_repair_design_v1.numeric_spec import risks as original_risks
from ..mainline_baseline_risk_cache_v1.numeric import Baseline
from ..mainline_signed_risk_adapter_v1.constructor import coefficients as original_coefficients

def same(a,b):
    return {k:(str(v.lower),str(v.upper)) for k,v in a.items()}=={k:(str(v.lower),str(v.upper)) for k,v in b.items()}

def evaluate(rows,candidate):
    counts=dict(requests=0,calls=0,hits=0)
    for entry,new,m in rows:
        if candidate:
            memo=ExpMemo();d=difference(entry,new,memo);c=coefficients(new,m,memo)
            for key in counts:counts[key]+=getattr(memo,key)
        else:d=entry.difference(new);c=original_coefficients(new,m)
    return counts

def main():
    cfg,e=freeze();begin=monotonic();end=begin+cfg['seconds'];names=[];records=[]
    for i,(old,new,m) in enumerate(cases()):
        limits(end);entry=Baseline.prepare(old,m['guidance'],m['mask']);memo=ExpMemo()
        a=entry.difference(new);b=difference(entry,new,memo)
        assert a==b,(i,'difference')
        assert original_coefficients(new,m).tobytes()==coefficients(new,m,memo).tobytes(),(i,'coefficients')
        for precision in (80,160):
            assert same(original_risks(new,m['guidance'],m['mask'],precision),risks(new,m['guidance'],m['mask'],precision,ExpMemo()))
        names.extend(str(i)+'_'+k for k in ('difference_detail_equal','coefficients_bitwise_equal','both_precisions_endpoint_strings_equal'))
        records.append(dict(case=i,proof=b,requests=memo.requests,calls=memo.calls,hits=memo.hits))
    # Direct exp adversaries preserve results, flags and trapped exceptions.
    for precision in (80,160):
        for operand in map(Decimal,('0','-0','-0.125','-1e-90','-1000000','1000000')):
            for trap in (False,True):
                memo=ExpMemo()
                for rounding in (ROUND_FLOOR,ROUND_CEILING,ROUND_HALF_EVEN):
                    a=Context(prec=precision,rounding=rounding);a.traps[Inexact]=trap;b=a.copy()
                    ae=be=None;av=bv=None
                    try:av=a.exp(operand)
                    except BaseException as ex:ae=type(ex)
                    try:bv=memo.exp(b,operand)
                    except BaseException as ex:be=type(ex)
                    assert ae is be and (ae is not None or av.as_tuple()==bv.as_tuple()) and a.flags==b.flags
                names.append(f'exp_{precision}_{operand}_{trap}_result_flags_traps')
    bad=[([math.nan,0.],['0','1'],[True,True]),([0.,0.],['0','1'],[True,False]),([0.],['0','1'],[True]),([0.],['0'],[False])]
    for i,args in enumerate(bad):
        for fn in (lambda:original_risks(*args,80),lambda:risks(*args,80,ExpMemo())):
            try:fn()
            except ValueError:pass
            else:raise AssertionError('invalid domain accepted')
        names.append('invalid_domain_'+str(i))
    timing=[]
    for n in cfg['sizes']:
        rows=[(Baseline.prepare(old,m['guidance'],m['mask']),new,m) for old,new,m in workload(n)]
        # One untimed semantic control; all state rows retained in every run.
        for entry,new,m in rows:
            memo=ExpMemo();assert entry.difference(new)==difference(entry,new,memo)
            assert original_coefficients(new,m).tobytes()==coefficients(new,m,memo).tobytes()
        batches=[]
        for rotation in range(cfg['rounds']):
            v={}
            for candidate in ((False,True) if rotation%2==0 else (True,False)):
                limits(end);t=perf_counter();counts=evaluate(rows,candidate);seconds=perf_counter()-t
                v['candidate' if candidate else 'reference']=dict(seconds=seconds,counts=counts)
            batches.append(v)
        ref=median(v['reference']['seconds'] for v in batches);cand=median(v['candidate']['seconds'] for v in batches)
        timing.append(dict(states=n,batches=batches,reference_median_seconds=ref,candidate_median_seconds=cand,ratio=cand/ref))
        print(dict(states=n,ratio=cand/ref,counts=batches[-1]['candidate']['counts']),flush=True)
    verify(e['bindings'],e['external']);limits(end)
    write_at(OUT,'primary.json',dict(passed=True,checks=len(names),names=names,cases=records,timing=timing,
        seconds=monotonic()-begin,research_reads=0,research_solves=0,training_updates=0,new_parameter_points=0))
    manifest(OUT,e,'primary_manifest.json')

if __name__=='__main__':
    try:main()
    except BaseException as ex:
        if OUT.exists():write_at(OUT,'failure.json',dict(error=repr(ex),no_retry=True))
        raise
