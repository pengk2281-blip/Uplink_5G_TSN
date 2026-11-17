"""Predeclared business-load grid. No radio, SLA or kernel changes."""
from hashlib import sha256
from fractions import Fraction as F
from .common import *
from ...structured_rl.contracts import make_contract

H = 1280 * 30720
PHASES = ('aligned0', 'aligned1024', 'class-separated')

def outcomes(s, replica):
    # Keyed packet/attempt tapes shared by every scheduler and intervention.
    return {p['packet_id']: tuple(int.from_bytes(sha256(
        f"4J-crn-v1|{s['id']}|{replica}|{p['packet_id']}|{a}".encode()).digest()[:8], 'big')
        >= 2**64//10 for a in range(2)) for p in s['packets']}

def scenario(na, nb, phase, activation):
    sid=f'4j-A{na}B{nb}-{phase}-{activation}'
    cc=[dict(flow_id=f'{k}{i}',contract=k) for k,n in (('A',na),('B',nb)) for i in range(n)]
    packets=[];counts={};sessions={}
    for c in cc:
        i=c['flow_id'];v=make_contract(i,c['contract'])
        offset=1024 if phase=='aligned1024' else 30720 if phase=='class-separated' and v.traffic_class=='B' else 0
        left,right=(320*30720,int(activation)*30720) if activation!='continuous' and i==f'B{nb-1}' else (0,H)
        gg=tuple(g for g in range(offset,H,v.period) if left<=g<right)
        sessions[i]=dict(start_tick=left,end_tick=right,phase_tick=offset)
        counts[i]=len(gg)
        packets.extend(dict(packet_id=f'{sid}/{i}/{j}',generation_tick=g,deadline_duration_ticks=v.deadline,
            payload_bytes=v.payload,flow_id=i,ue_id=i) for j,g in enumerate(gg))
    return dict(id=sid,NA=na,NB=nb,phase=phase,activation=activation,contracts=cc,
        packets=sorted(packets,key=lambda p:(p['generation_tick'],p['packet_id'])),
        packet_counts=counts,sessions=sessions,horizon_ticks=H,scope='4J diagnostic grid; not V3, not certification')

def build():
    rows=[scenario(a,b,p,'continuous') for a in range(3) for b in range(4) if a+b for p in PHASES]
    rows += [scenario(a,3,p,t) for a in range(3) for p in PHASES for t in ('480','640')]
    assert len(rows)==51 and len({r['id'] for r in rows})==51
    return rows

def main():
    if changes():raise ValueError('history changed')
    if (OUT/'grid.json').exists():raise FileExistsError('grid already frozen')
    rows=build();write('grid.json',rows)
    write('grid_manifest.json',dict(grid_sha=sha(OUT/'grid.json'),protocol_sha=sha(ROOT/'docs/STAGE8C4J_PROTOCOL.md'),
        points=51,diagnostic_CRN=[0,1,2],config_sha=sha(ROOT/'configs/stage8c3c.json'),
        traffic_only_changes=True,policy_updates=0,held_out_access=False))
    print('Frozen 51 business-load points',flush=True)

if __name__=='__main__':main()
