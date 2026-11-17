"""Post-freeze mathematical audit, never used to select training parameters.

For one-packet batches exact EWMA encodes a binary history injectively at
fixed length: a difference polynomial with endpoint +/-1 cannot have rational
root 3/4 (rational-root theorem). Finite actor float32 precision differs.
"""
import json
import struct
from fractions import Fraction
from pathlib import Path


def example(length=16):
    seen={}
    for code in range(1<<length):
        numerator=0;debt=0;misses=0;seq=[]
        for j in range(length):
            missed=(code>>(length-1-j))&1;seq.append(missed)
            numerator=3*numerator+missed*(4**j)
            debt=max(0,debt+10*missed-1);misses+=missed
        exact=Fraction(numerator,4**length)
        key=struct.pack('f',float(exact))
        row=dict(binary_history=seq,Z=str(Fraction(debt,10)),EWMA_exact=str(exact),
                 EWMA_actor_float32=struct.unpack('f',key)[0],N=length,M=misses,
                 cumulative=str(Fraction(misses,length)))
        if key in seen and seen[key]['Z']!=row['Z']:
            a=seen[key]
            assert a['EWMA_actor_float32']==row['EWMA_actor_float32'] and a['EWMA_exact']!=row['EWMA_exact']
            return dict(found=True,history_length=length,pair=[a,row],searched_codes=code+1,
                scope='Exhaustive binary proxy-history arithmetic, not a chosen favorable evaluation trace',
                warning='Finite-precision distinction is not independent performance or novelty evidence')
        seen[key]=row
    return dict(found=False,history_length=length,searched_codes=1<<length)


if __name__=='__main__':
    root=Path(__file__).resolve().parents[1]
    result=dict(single_packet_exact_EWMA_injective_at_fixed_length=True,
        proof='Nonzero difference polynomial with coefficients -1,0,1 and endpoint +/-1 cannot have rational root 3/4.',
        multi_packet_batch_example_scope='Earlier exact-EWMA collision uses N=2/3 batches; not realized by the final periodic per-flow stress templates.',
        actor_precision_example=example(),G8=False,
        implication='Z differs operationally as an explicit statistic; abstract informational uniqueness versus exact EWMA is not established in N=1 scope.')
    path=root/'r20_6g_tsn/artifacts/stage8_constraint_final/history_precision_audit.json'
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
