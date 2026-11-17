"""Technical fixtures; no D2/D3 arrivals, no measured business performance."""
import pickle
from r20_6g_tsn.research import kj1_variable_event_bsr_v1 as J


def test_quantised_remainder_and_no_double_credit():
    k=J.K
    x=k.Demand(first_sr=1,confirmed=24,report_at=5,report_lo=75,report_hi=102,report_offset=24)
    x.inflight.update(('one','two','three','four'))
    assert k.why(x,'UPPER')=='needs_service' and k.why(x,'BSR')=='covered' and k.why(x,'SERIAL')=='wait'
    x.inflight.remove('one');x.confirmed+=27
    assert k.estimate(x,'BSR')==75 and k.why(x,'BSR')=='covered'
    x.report_at=-1
    assert k.why(x,'BSR')=='first_in_flight'


def test_real_wire_decode_and_reproducible_prefix():
    ms=J.R.MS
    rows=[['small',42,'E2',ms,51*ms,100],['large',44,'E2',ms,51*ms,200],
          ['periodic',0,'A0',0,ms,20]]
    ep=J.Episode(rows,0,technical_subset=True)
    ep.prepare()
    detached=pickle.loads(pickle.dumps(ep,protocol=5))
    assert detached.port._DeltaPort__runtime is detached.r and detached.r is not ep.r
    out=J.run_arm(detached,rows,'BSR')[0]
    assert out['status']=='complete' and out['classes']['E2']['timely']==2 and out['classes']['A0']['timely']==1
    for u,n in ((42,100),(44,200)):
        gs=[g for g in out['grants'] if g[6]==u and g[8]]
        assert sum(g[9] for g in gs)==n and gs[0][9]==24
        assert len(gs)==(4 if n==100 else 8) and all(g[9]==27 for g in gs[1:-1])
    assert out['costs']['DG_application_octets']==300 and out['costs']['CG_application_octets']==20
    assert ep.r.tick==0 and not ep.public.grants
