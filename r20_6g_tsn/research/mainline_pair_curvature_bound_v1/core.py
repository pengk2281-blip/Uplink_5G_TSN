"""Signed outward arithmetic and a paired directional Hessian bound.

The theorem applies to the real Linear/Tanh model at fixed rounded inputs.
It does not assume an undocumented error guarantee for torch.tanh.
"""
from dataclasses import dataclass
from decimal import Decimal as D,Context,ROUND_FLOOR,ROUND_CEILING
from fractions import Fraction as F
import numpy as np


@dataclass(frozen=True)
class I:
    lo:D
    hi:D

    def __post_init__(self):
        if not self.lo.is_finite() or not self.hi.is_finite() or self.lo>self.hi:raise ValueError('invalid interval')


class Arithmetic:
    def __init__(self,precision=80):
        self.precision=precision;self.down=Context(prec=precision,rounding=ROUND_FLOOR);self.up=Context(prec=precision,rounding=ROUND_CEILING)
        self.zero=self.point(0);self.one=self.point(1);self.two=self.point(2);self.c2=self.rational(F(4,5))

    def point(self,x):
        v=D.from_float(float(x)) if isinstance(x,(float,np.floating)) else D(x)
        return I(v,v)

    def rational(self,x):
        q=F(x);return I(self.down.divide(D(q.numerator),D(q.denominator)),self.up.divide(D(q.numerator),D(q.denominator)))

    def add(self,a,b):return I(self.down.add(a.lo,b.lo),self.up.add(a.hi,b.hi))
    def neg(self,a):return I(a.hi.copy_negate(),a.lo.copy_negate())
    def sub(self,a,b):return self.add(a,self.neg(b))
    def mul(self,a,b):
        if a.lo==a.hi:
            u,v=(b.lo,b.hi) if a.lo>=0 else (b.hi,b.lo)
            return I(self.down.multiply(a.lo,u),self.up.multiply(a.hi,v))
        if b.lo==b.hi:return self.mul(b,a)
        pairs=[(a.lo,b.lo),(a.lo,b.hi),(a.hi,b.lo),(a.hi,b.hi)]
        return I(min(self.down.multiply(x,y) for x,y in pairs),max(self.up.multiply(x,y) for x,y in pairs))
    def div(self,a,b):
        if b.lo<=0:raise ValueError('positive denominator required')
        pairs=[(a.lo,b.lo),(a.lo,b.hi),(a.hi,b.lo),(a.hi,b.hi)]
        return I(min(self.down.divide(x,y) for x,y in pairs),max(self.up.divide(x,y) for x,y in pairs))
    def sq(self,a):
        lo=D(0) if a.lo<=0<=a.hi else min(self.down.multiply(a.lo,a.lo),self.down.multiply(a.hi,a.hi))
        return I(lo,max(self.up.multiply(a.lo,a.lo),self.up.multiply(a.hi,a.hi)))
    def sqrt(self,a):
        if a.lo<0:raise ValueError('negative square root')
        if a.hi==0:return self.zero
        # Decimal.sqrt, like exp, is correctly rounded to nearest even.
        lo=self.down.sqrt(a.lo);hi=self.up.sqrt(a.hi)
        return I(max(D(0),self.down.next_minus(lo)),self.up.next_plus(hi))
    def exp(self,a):return I(max(D(0),self.down.next_minus(self.down.exp(a.lo))),self.up.next_plus(self.up.exp(a.hi)))
    def tanh(self,a):
        def endpoint(x):
            e=self.exp(self.mul(self.two,I(x,x)))
            return self.div(self.sub(e,self.one),self.add(e,self.one))
        return I(endpoint(a.lo).lo,endpoint(a.hi).hi)
    def sum(self,values):
        out=self.zero
        for x in values:out=self.add(out,x)
        return out
    def dot(self,a,b):return self.sum(self.mul(x,y) for x,y in zip(a,b))
    def norm(self,a):return self.sqrt(self.sum(self.sq(x) for x in a))
    def absolute(self,a):return I(D(0) if a.lo<=0<=a.hi else min(a.lo.copy_abs(),a.hi.copy_abs()),max(a.lo.copy_abs(),a.hi.copy_abs()))
    def upper(self,a):return I(D(0),max(D(0),a.hi))
    def max_upper(self,values):return self.point(max(v.hi for v in values))
    def min_upper(self,*values):return self.point(min(v.hi for v in values))
    def difference_absolute(self,a,b):return self.absolute(self.sub(a,b))
    def prime(self,h):return self.sub(self.one,self.sq(h))
    def second(self,h):return self.mul(self.neg(self.two),self.mul(h,self.prime(h)))


def split(theta,nx=54,n1=32,n2=16):
    t=np.asarray(theta);at=nx*n1
    w1=t[:at].reshape(n1,nx);b1=t[at:at+n1];at+=n1
    w2=t[at:at+n1*n2].reshape(n2,n1);at+=n1*n2
    b2=t[at:at+n2];at+=n2;w3=t[at:at+n2];at+=n2
    assert at+1==len(t)
    return w1,b1,w2,b2,w3,t[-1]


class Model:
    def __init__(self,theta,radius,precision=80,nx=54,n1=32,n2=16):
        self.A=A=Arithmetic(precision);self.theta=np.asarray(theta);self.radius=A.rational(radius);self.nx=nx;self.n1=n1;self.n2=n2
        if self.radius.lo<0 or self.theta.ndim!=1 or not np.isfinite(self.theta).all():raise ValueError('invalid model ball')
        w1,b1,w2,b2,w3,b3=split(theta,nx,n1,n2)
        self.w1=[[A.point(v) for v in row] for row in w1];self.b1=[A.point(v) for v in b1]
        self.w2=[[A.point(v) for v in row] for row in w2];self.b2=[A.point(v) for v in b2]
        self.w3=[A.point(v) for v in w3];self.b3=A.point(b3);self.cache={}
        self.row_norms=[A.norm(row) for row in self.w2]
        # ||W2||2² <= ||W2 W2^T||infinity; every dot is outward.
        gram=[[A.dot(x,y) for y in self.w2] for x in self.w2]
        row_sums=[A.sum(A.absolute(v) for v in row) for row in gram]
        self.V=A.add(A.sqrt(A.max_upper(row_sums)),self.radius)
        self.w3abs=[A.add(A.absolute(v),self.radius) for v in self.w3]
        self.interval_action_evaluations=0

    def action(self,x):
        if np.asarray(x).shape!=(self.nx,) or not np.isfinite(x).all():raise ValueError('invalid fixed action input')
        key=np.asarray(x,dtype=np.float64).tobytes()
        if key in self.cache:return self.cache[key]
        A=self.A;xx=[A.point(v) for v in x];a=A.sqrt(A.add(A.sum(A.sq(v) for v in xx),A.one))
        z1=[A.add(A.dot(row,xx),b) for row,b in zip(self.w1,self.b1)];h1=[A.tanh(v) for v in z1]
        z2=[A.add(A.dot(row,h1),b) for row,b in zip(self.w2,self.b2)];h2=[A.tanh(v) for v in z2]
        value=A.add(A.dot(self.w3,h2),self.b3)
        d2=[A.mul(w,A.prime(h)) for w,h in zip(self.w3,h2)]
        d1=[A.mul(A.sum(A.mul(self.w2[j][i],d2[j]) for j in range(self.n2)),A.prime(h1[i])) for i in range(self.n1)]
        shift1=A.mul(self.radius,a)
        box1=[A.tanh(A.add(v,I(shift1.hi.copy_negate(),shift1.hi))) for v in z1]
        hnorm=A.min_upper(A.norm(box1),A.add(A.norm(h1),shift1))
        b=A.sqrt(A.add(A.sq(hnorm),A.one));baseb=A.sqrt(A.add(A.sum(A.sq(v) for v in h1),A.one))
        shift2=[A.add(A.mul(self.radius,A.sqrt(A.add(A.sq(baseb),A.sq(A.mul(row,a))))),
            A.div(A.mul(A.sq(self.radius),a),A.two)) for row in self.row_norms]
        box2=[A.tanh(A.add(v,I(s.hi.copy_negate(),s.hi))) for v,s in zip(z2,shift2)]
        result=dict(x=xx,a=a,h1=h1,h2=h2,z1=z1,z2=z2,d1=d1,d2=d2,value=value,box1=box1,box2=box2,hnorm=hnorm,b=b)
        self.cache[key]=result;self.interval_action_evaluations+=1;return result

    def gradient_norm(self,q,j):
        A=self.A
        def outer_square(a,b,c,d):
            ans=A.sub(A.add(A.mul(A.sum(A.sq(x) for x in a),A.sum(A.sq(x) for x in b)),
                A.mul(A.sum(A.sq(x) for x in c),A.sum(A.sq(x) for x in d))),A.mul(A.two,A.mul(A.dot(a,c),A.dot(b,d))))
            # The expression is mathematically a nonnegative squared norm.
            return I(max(D(0),ans.lo),max(D(0),ans.hi))
        g=A.add(outer_square(q['d1'],q['x'],j['d1'],j['x']),outer_square(q['d2'],q['h1'],j['d2'],j['h1']))
        for key in ['d1','d2','h2']:g=A.add(g,A.sum(A.sq(A.sub(a,b)) for a,b in zip(q[key],j[key])))
        return A.sqrt(g)

    def bound(self,xq,xj,collatz_weights=None):
        A=self.A;q=self.action(xq);j=self.action(xj);R=self.radius;V=self.V
        a=A.max_upper([q['a'],j['a']]);d=A.norm([A.sub(x,y) for x,y in zip(q['x'],j['x'])]);b=A.max_upper([q['b'],j['b']])
        dx=[A.sub(x,y) for x,y in zip(q['x'],j['x'])];p1gap=[A.add(A.absolute(A.dot(row,dx)),A.mul(R,d)) for row in self.w1]
        def slopes(box):return [A.prime(v) for v in box]
        s1q=slopes(q['box1']);s1j=slopes(j['box1']);c1q=[A.second(v) for v in q['box1']];c1j=[A.second(v) for v in j['box1']]
        sd1=[A.min_upper(A.mul(A.c2,g),A.difference_absolute(s,t)) for g,s,t in zip(p1gap,s1q,s1j)]
        sc1=[A.min_upper(A.mul(A.two,g),A.difference_absolute(s,t)) for g,s,t in zip(p1gap,c1q,c1j)]
        L1=A.max_upper([*s1q,*s1j]);SD1=A.max_upper(sd1);D1p=A.add(A.mul(L1,d),A.mul(SD1,a));Ap=A.mul(L1,a)
        initialdiff=[A.sub(x,y) for x,y in zip(q['h1'],j['h1'])]
        D1=A.min_upper(A.add(A.norm([A.dot(row,dx) for row in self.w1]),A.mul(R,d)),A.add(A.norm(initialdiff),A.mul(R,D1p)))
        p2gap=[A.min_upper(A.mul(A.add(row,R),D1),
            A.add(A.add(A.absolute(A.dot(w,initialdiff)),A.mul(row,A.mul(R,D1p))),A.mul(R,D1))) for row,w in zip(self.row_norms,self.w2)]
        s2q=slopes(q['box2']);s2j=slopes(j['box2']);c2q=[A.second(v) for v in q['box2']];c2j=[A.second(v) for v in j['box2']]
        sd2=[A.min_upper(A.mul(A.c2,g),A.difference_absolute(s,t)) for g,s,t in zip(p2gap,s2q,s2j)]
        sc2=[A.min_upper(A.mul(A.two,g),A.difference_absolute(s,t)) for g,s,t in zip(p2gap,c2q,c2j)]
        L2=A.max_upper([*s2q,*s2j]);SD2=A.max_upper(sd2)
        cq=[A.mul(w,A.max_upper([s,t])) for w,s,t in zip(self.w3abs,s2q,s2j)];dcq=[A.mul(w,s) for w,s in zip(self.w3abs,sd2)]
        CQ=A.norm(cq);DCQ=A.norm(dcq)
        WC2=A.max_upper([A.mul(w,A.min_upper(A.c2,A.max_upper([A.absolute(s),A.absolute(t)]))) for w,s,t in zip(self.w3abs,c2q,c2j)])
        DWC2=A.max_upper([A.mul(w,s) for w,s in zip(self.w3abs,sc2)])
        vab=[];vdif=[]
        for i in range(self.n1):
            vab.append(A.add(A.sum(A.mul(A.absolute(self.w2[k][i]),cq[k]) for k in range(self.n2)),A.mul(R,CQ)))
            vdif.append(A.add(A.sum(A.mul(A.absolute(self.w2[k][i]),dcq[k]) for k in range(self.n2)),A.mul(R,DCQ)))
        c1abs=[A.min_upper(A.c2,A.max_upper([A.absolute(s),A.absolute(t)])) for s,t in zip(c1q,c1j)]
        C1=A.max_upper([A.mul(v,c) for v,c in zip(vab,c1abs)])
        DC1=A.max_upper([A.add(A.mul(vd,c),A.mul(v,sc)) for vd,c,v,sc in zip(vdif,c1abs,vab,sc1)])
        B1=A.mul(V,Ap);B2=b;D1c=A.mul(V,D1p);D2c=D1
        cross=A.add(A.mul(CQ,D1p),A.mul(DCQ,Ap))
        m11=A.sum([A.mul(DWC2,A.sq(B1)),A.mul(A.two,A.mul(WC2,A.mul(B1,D1c))),A.mul(DC1,A.sq(a)),A.mul(A.two,A.mul(C1,A.mul(a,d)))])
        m22=A.add(A.mul(DWC2,A.sq(B2)),A.mul(A.two,A.mul(WC2,A.mul(B2,D2c))))
        m12=A.sum([A.mul(DWC2,A.mul(B1,B2)),A.mul(WC2,A.add(A.mul(B1,D2c),A.mul(B2,D1c))),cross])
        m13=A.mul(V,A.add(A.mul(L2,D1p),A.mul(SD2,Ap)));m23=A.add(A.mul(L2,D1),A.mul(SD2,b))
        matrix=[[m11,m12,m13],[m12,m22,m23],[m13,m23,A.zero]]
        upper=np.array([[float(v.hi) for v in row] for row in matrix]);_,ev=np.linalg.eigh(upper)
        weights=[A.point(D(v)) for v in collatz_weights] if collatz_weights is not None else [A.point(float(x)) for x in np.abs(ev[:,-1])+1e-12]
        if not all(w.lo>0 for w in weights):raise ValueError('positive Collatz witness required')
        H=A.max_upper([A.div(A.sum(A.mul(v,w) for v,w in zip(row,weights)),weights[i]) for i,row in enumerate(matrix)])
        gap=A.sub(q['value'],j['value']);gradient=self.gradient_norm(q,j)
        uppergap=A.add(gap,A.add(A.mul(R,gradient),A.div(A.mul(H,A.sq(R)),A.two)))
        names=dict(a=a,d=d,b=b,V=V,Ap=Ap,D1p=D1p,D1=D1,L2=L2,SD2=SD2,CQ=CQ,DCQ=DCQ,WC2=WC2,DWC2=DWC2,C1=C1,DC1=DC1,B1=B1,B2=B2,D1c=D1c,D2c=D2c,cross=cross)
        return dict(gap=[str(gap.lo),str(gap.hi)],gradient_norm_upper=str(gradient.hi),radius_upper=str(R.hi),
            hessian_operator_upper=str(H.hi),global_gap_upper=str(uppergap.hi),ideal_pair_blocked=uppergap.hi<0,
            matrix_upper=[[str(v.hi) for v in row] for row in matrix],positive_collatz_weights=[str(v.lo) for v in weights],
            constants_upper={k:str(v.hi) for k,v in names.items()},arithmetic_precision=A.precision)
