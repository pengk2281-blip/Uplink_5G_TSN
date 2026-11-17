"""Public deterministic synthetic binary64/score/mask inputs, no research reads."""
import math
import random
from fractions import Fraction as F

def cases():
    r=random.Random(913107)
    out=[]
    for i in range(240):
        n=1+i%9;mask=[bool(r.randrange(2)) for _ in range(n)];mask[i%n]=True
        old=[r.uniform(-2,2) if ok else -math.inf for ok in mask]
        new=[v+r.uniform(-.04,.04) if ok else -math.inf for v,ok in zip(old,mask)]
        scores=[str(F(r.randrange(-40,41),r.choice((20,23,127,1000)))) for _ in range(n)]
        out.append((old,new,dict(mask=mask,guidance=scores)))
    for old,new,scores,mask in [
        ([0.,0.],[0.,0.],['0','1/20'],[True,True]),
        ([0.,0.],[0.,-float.fromhex('0x0.0000000000001p-1022')],['0','1/19'],[True,True]),
        ([1.,2.],[2.,3.],['0','1'],[True,True]),
        ([0.,-1e6],[0.,-1e6+1],['1','0'],[True,True]),
        ([0.,-1e-200],[0.,-2e-200],['1','0'],[True,True]),
        ([0.,-1e-80],[0.,-2e-80],['1','0'],[True,True]),
        ([0.,-.1,-math.inf],[0.,math.nextafter(-.1,0),-math.inf],['1','0','99'],[True,True,False]),
        ([0.,1.,-math.inf],[.2,1.2,-math.inf],['1','1','999'],[True,True,False]),
    ]:out.append((old,new,dict(mask=mask,guidance=scores)))
    return out

def workload(n):
    r=random.Random(34011+n);out=[]
    for i in range(n):
        mask=[True]*9;mask[(i+2)%9]=False
        old=[(j-4)*.013+(i%13)*.003 if ok else -math.inf for j,ok in enumerate(mask)]
        new=[v+r.uniform(-.009,.009) if ok else -math.inf for v,ok in zip(old,mask)]
        m=dict(mask=mask,guidance=[str(F((i+j)%11,23)) for j in range(9)])
        out.append((old,new,m))
    return out
