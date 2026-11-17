import numpy as np

def fixture(name):
    d=dict(mode=1,lpivot=2,l1=4,m=12,iue=1,ice=1,icv=17,ncv=8)
    if name=='dense5':d['ncv']=5
    if name=='dense4':d['ncv']=4
    if name=='dense3':d['ncv']=3
    if name=='zero_ncv':d['ncv']=0
    if name=='negative_ncv':d['ncv']=-1
    if name=='identity':d['l1']=13
    if name in ('mode2','nonnegative_b'):d['mode']=2
    if name=='ice2':d['ice']=2;d['icv']=29
    if name=='iue2':d['iue']=2
    if name=='overlap_stride':d['icv']=5
    if name=='gap':d['lpivot']=3;d['l1']=8
    u=np.full(d['iue']*d['m']+5,77.,dtype=np.float64)
    u[:d['iue']*d['m']:d['iue']]=(np.arange(d['m'])%7-3)/8
    u[(d['lpivot']-1)*d['iue']]=1.
    length=max(0,d['ncv']-1)*d['icv']+(d['m']-1)*d['ice']+8
    c=(np.arange(length,dtype=np.int64)%19-9).astype(np.float64)/16
    up=np.array(77.,dtype=np.float64)
    if name in ('zero_sum','signed_zero'):
        u[:d['m']]=0.;u[d['lpivot']-1]=1.
        for j in range(d['ncv']):c[d['lpivot']-1+j*d['icv']]=-0. if j%2 else 0.
        if name=='signed_zero':c[:]=-0.;c[::2]=0.
    if name=='subnormal_C':c[:]*=1e-310
    if name=='underflow_U':u[:d['m']]*=1e-300
    if name=='overflow_U':u[:d['m']]=1e308
    if name=='nan_U':u[d['lpivot']-1]=np.nan
    if name=='inf_U':u[d['lpivot']-1]=np.inf
    if name=='nan_C':c[d['lpivot']-1]=np.nan
    if name=='inf_C':c[d['lpivot']-1]=np.inf
    if name=='zero_U':u[:d['m']]=0.
    if name=='mode2':u[d['lpivot']-1]=-2.;up[...]=4.
    if name=='nonnegative_b':up[...]=1.
    if name=='cancellation':
        c[:]=0.
        u[:d['m']]=0.;u[d['lpivot']-1]=1.;u[d['l1']-1]=1.
        for j in range(d['ncv']):
            c[d['lpivot']-1+j*d['icv']]=1.
            c[d['l1']-1+j*d['icv']]=(-1. if j%2 else 1.)
    return dict(U=u,UP=up,C=c),d

def scalar_reference(data,d):
    # A separate row/vector scalar implementation; no native helper reuse.
    out={k:v.copy() for k,v in data.items()};u=out['U'];c=out['C'];up=out['UP']
    p=d['lpivot']-1;first=d['l1']-1;m=d['m'];iu=d['iue'];ice=d['ice'];icv=d['icv']
    if p<0 or p>=first or first>=m:return out
    scale=np.abs(u[p*iu])
    if d['mode']!=2:
        for i in range(first,m):scale=max(np.abs(u[i*iu]),scale)
        if scale<=0:return out
        inv=np.float64(1)/scale
        t=u[p*iu]*inv;total=t*t
        for i in range(first,m):t=u[i*iu]*inv;total=total+t*t
        scale=scale*np.sqrt(total)
        if u[p*iu]>0:scale=-scale
        up[...]=u[p*iu]-scale;u[p*iu]=scale
    elif scale<=0:return out
    if d['ncv']<=0:return out
    denominator=up[()]*u[p*iu]
    if denominator>=0:return out
    inverse=np.float64(1)/denominator
    for column in range(d['ncv']):
        offset=column*icv;value=c[offset+p*ice]*up[()]
        for i in range(first,m):value=value+c[offset+i*ice]*u[i*iu]
        if value==0:continue
        value=value*inverse
        c[offset+p*ice]=c[offset+p*ice]+value*up[()]
        for i in range(first,m):c[offset+i*ice]=c[offset+i*ice]+value*u[i*iu]
    return out
