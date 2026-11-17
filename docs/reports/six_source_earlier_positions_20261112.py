"""Offline arithmetic on archived grants and receipts. Run from the repository root as a module."""
from docs.reports.six_source_request_positions_20261112 import *
from itertools import combinations
class Archive:
 def __init__(self,s,p,name):
  folder=ARCHIVE/f'D{s}_P{p}_{name}'
  self.rows=read(folder,'endpoint');self.ev=event_map(self.rows)
  self.gs=[R.Grant(**raw) for raw in read(folder,'grants')]
  self.by=defaultdict(list);self.batch=defaultdict(list);self.rmap={}
  for g in self.gs:
   self.by[g.ue].append(g);self.batch[g.control[0]].append(g)
   self.rmap[(g.ue,g.interval[1]+R.DECODE)]=g
  self.period={(r['class_id'],r['generation_tick']//R.MS):r['radio_tick'] for r in self.rows if r['class_id']!='E2'}
  def key(r):
   if r['class_id']=='E2':return (int(r['token'].split(':')[-1]),4,0)
   u,period,_=model.C.PERIODIC[r['class_id']];return (u,3,r['generation_tick']//(period*R.MS))
  self.frames=sorted((r['radio_tick'],key(r),r['deadline_tick'],r['endpoint_tick']) for r in self.rows if r['radio_tick'] is not None)
  self.times=[r[0] for r in self.frames]
  self.ends=[]
  for rx,key,dd,actual in self.frames:
   en=finish(rx,p)
   if len(self.ends)>=3:en=max(en,self.ends[-3]+CYCLE)
   self.ends.append(en);assert en==actual
  assert max(i+1-bisect_right(self.ends,at+R.FORWARD,0,i) for i,at in enumerate(self.times))+1<=40 # less than the finite queue limit even if one frame moves earlier
  assert len(self.ev)==10000
 def serving(self,u):
  return self.rmap.get((u,self.ev[u]['radio_tick']))
def pairs(ar):
 for i,j in combinations(range(3),2):
  for u,e in ar[i].ev.items():
   b=ar[j].ev[u]
   assert e['generation_tick']==b['generation_tick'] and e['deadline_tick']==b['deadline_tick']
   if e['timely']==b['timely']:continue
   w,l=(i,j) if e['timely'] else (j,i)
   a,g=ar[w].serving(u),ar[l].serving(u)
   if a and g and a.width==g.width==12 and a.control[0]==g.control[0] and a.interval[1]<g.interval[1]:
    yield u,w,l,a,g
names=['WINDOW','new_VQ_0','new_VQ_1']
def rx(g):return g.interval[1]+R.DECODE
def tile(g):return (g.epoch,g.slot,g.symbol,g.rb)
def localized(A,p,changes,start,end):
 # Prefix up to the first altered receive time is identical. Keep scanning until
 # the last three departures match beyond the latest changed receive time.
 i=bisect_left(A.times,start); j=bisect_right(A.times,end)
 left=A.frames[i:j]; add=[(at,key,due,0) for key,(at,due) in changes.items() if at is not None]
 altered=sorted([r for r in left if r[1] not in changes]+add)
 prefix=A.ends[max(0,i-3):i]; new={};old={r[1] for r in left if r[3]<=r[2]}
 def put(r):
  at,key,dd,_=r; en=finish(at,p)
  if len(prefix)>=3:en=max(en,prefix[-3]+CYCLE)
  prefix.append(en)
  new[key]=(en,en<=dd)
 for r in altered:put(r)
 while j<len(A.frames) and prefix[-3:]!=A.ends[max(0,j-3):j]:
  r=A.frames[j];put(r)
  if r[3]<=r[2]:old.add(r[1])
  j+=1
 newset={k for k,(_,ok) in new.items() if ok}
 return newset-old,old-newset
def nb(A,t):return [g for pt in POINTS[bisect_left(POINTS,t-2*R.MS):bisect_right(POINTS,t+2*R.MS)] for g in A.batch.get(pt,())]
def forecast(A,p,t,end,grants):
 i=bisect_left(A.times,t); hist=A.ends[max(0,i-3):i]; future=[]
 for n in range(max(0,t//R.MS-1),min(1000,end//R.MS+2)):
  tm=R.span(n,1,2)[1]+R.DECODE
  if tm<t:continue
  for u,cls,_ in R.periodic_owner(n):
   known=A.period[cls,n]
   if known is None or known>=t:future.append((tm,(u,3,n)))
 seen=Counter()
 for u,at in grants:
  if at<t:continue
  key=(u,4) if seen[u]==0 else (u,4,seen[u])
  future.append((at,key));seen[u]+=1
 result={}
 for at,k in sorted(future):
  en=finish(at,p)
  if len(hist)>=3:en=max(en,hist[-3]+CYCLE)
  hist.append(en);result[k]=en
 return result
def bounds(A,u):
 e=A.ev[u];return request(u,e['generation_tick'],cells)[1:]
def risk(en,lo,hi):return int(en>lo)+int(en>hi)
def serial(g):return int(g.grant_id.split(':')[-1])
def anchor_forecast(A,p,g,sur):
 t=g.control[0];prev=[h for h in sur if serial(h)<serial(g) and h.width==12 and rx(h)>=t]
 xx=[(h.ue,rx(h)) for h in prev]+[(10001,rx(g))]
 return forecast(A,p,t,rx(g),xx)[10001,4]


if __name__=='__main__':
    cells,tiles=geometry()
    records=[]; tests=[];controls=Counter()
    for s in range(6):
     for p in EPOCHS:
      ar=[Archive(s,p,n) for n in names]
      jobs=defaultdict(list)
      for u,w,l,a,g in pairs(ar):jobs[l,u].append((w,a))
      for i,j in [(0,1),(0,2)]:
       for u in ar[i].ev:
        a,b=ar[i].serving(u),ar[j].serving(u)
        if u<4 or not a or not b or a.width!=12 or b.width!=12 or a.control[0]!=b.control[0] or a.interval[1]==b.interval[1]:continue
        l=i if rx(a)>rx(b) else j; A=ar[l];g=A.serving(u)
        if any(serial(h)<serial(g) for h in A.by[u]):continue
        lo,hi=bounds(A,u); val=anchor_forecast(A,p,g,nb(A,g.control[0]))
        controls[(risk(val,lo,hi),A.ev[u]['timely'])]+=1
      for (l,u),sources in jobs.items():
       A=ar[l];g=A.serving(u);t=g.control[0];sur=nb(A,t);lo,hi=bounds(A,u);target=A.ev[u]
       assert u>=4 and len(A.by[u])==1 and target['generation_tick']<=g.interval[0]<target['deadline_tick']
       base=dict(s=s,p=p,late=names[l],ue=u,t=t,lo=lo,hi=hi,due=target['deadline_tick'],actual_end=target['endpoint_tick'],original_tile=str(tile(g)),winners='|'.join(names[w] for w,_ in sources),earlier_observed='|'.join(str(tile(a)) for _,a in sources))
       prior=[h for h in sur if h.control[0]<t and h.width==12 and rx(h)>=t]
       old= [(h.ue,rx(h)) for h in prior]
       same=[h for h in A.batch[t] if h.width==12]
       plan=[(h.ue,rx(h)) for h in same]
       assert len(set(x for x,_ in plan))==len(plan)
       pred=forecast(A,p,t,rx(g),old+plan);nohist=forecast(A,p,t,rx(g),plan)
       base.update(pre_grant_end=anchor_forecast(A,p,g,sur),plan_end=pred[u,4],plan_no_history=nohist[u,4],pending=len(prior))
       records.append(base)
       for a in tiles[t]:
        if rx(a)>=rx(g):continue
        hits=[h for h in sur if conflict(a,h)]
        peers=[h for h in hits if h.control[0]==t and h.width==12 and tile(h)==tile(a)]
        observed='|'.join(names[w] for w,aw in sources if tile(aw)==tile(a))
        b=dict(s=s,p=p,late=names[l],ue=u,t=t,early_tile=str(tile(a)),observed=observed,peer='',status='',saved='',gains='',losses='',risk_reduced='',risk_peer_worse='',nohist_reduced='',vacant_at_pick=not any(serial(h)<serial(g) for h in hits))
        tests.append(b)
        if hits and not (len(hits)==1 and len(peers)==1):
         b['status']='prior_booking' if any(h.control[0]<t for h in hits) else ('narrow_or_mixed' if any(h.width==2 for h in hits) else 'other_booking')
         continue
        h=peers[0] if peers else None
        if h and (h.ue<4 or any(x.control[0]<t for x in A.by[h.ue])):
         b['status']='mixed_or_previously_served';continue
        if h and len(A.by[h.ue])!=1:
         b['status']='other_grants_need_followup';continue
        b.update(status='swap' if h else 'vacant',peer=h.ue if h else '')
        changed=[(m.ue,rx(a) if m==g else rx(g) if m==h else rx(m)) for m in same]
        post=forecast(A,p,t,rx(g),old+changed); post0=forecast(A,p,t,rx(g),changed)
        b['risk_reduced']=risk(post[u,4],lo,hi)<risk(pred[u,4],lo,hi)
        b['nohist_reduced']=risk(post0[u,4],lo,hi)<risk(nohist[u,4],lo,hi)
        b['risk_peer_worse']=False if h is None else risk(post[h.ue,4],*bounds(A,h.ue))>risk(pred[h.ue,4],*bounds(A,h.ue))
        def protect_all(before,after):
         for key in before:
          if key==(u,4) or after[key]<=before[key]:continue
          owner,lc=key[:2]
          if lc==4 and owner>=4:
           low,high=bounds(A,owner)
           if risk(after[key],low,high)>risk(before[key],low,high):return False
          elif lc==3 or owner<4:return False
         return True
        b['public_all_protected']=protect_all(pred,post)
        b['no_history_all_protected']=protect_all(nohist,post0)
        mod={(u,4,0):(rx(a),target['deadline_tick'])}
        if not target['generation_tick']<=a.interval[0]<target['deadline_tick']:raise ValueError('payload unavailable')
        if h:
         peer=A.ev[h.ue]
         available=lambda start:peer['generation_tick']<=start<peer['deadline_tick']
         assert (peer['radio_tick']==rx(h))==available(h.interval[0])
         mod[(h.ue,4,0)]=(rx(g) if available(g.interval[0]) else None,peer['deadline_tick'])
        gain,loss=localized(A,p,mod,rx(a),rx(g))
        b.update(saved=(u,4,0) in gain,gains=str(sorted(gain)),losses=str(sorted(loss)),loss_count=len(loss),gain_count=len(gain))
    def save(data,path):
     with path.open('w',encoding='utf-8-sig',newline='') as f:
      w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in data for k in r)));w.writeheader();w.writerows(data)
    save(records,HERE/'六份开发业务_同批发送位置与出口风险_20261112.csv')
    save(tests,HERE/'六份开发业务_同批前移逐位置核算_20261112.csv')
    print(len(records),len(tests),controls)

    allcases=[]
    for s in range(6):
     for p in EPOCHS:
      for l,n in enumerate(names):
       A=Archive(s,p,n)
       for u,e in A.ev.items():
        g=A.serving(u)
        if not g or g.width!=12 or e['timely']:continue
        t=g.control[0]; due=e['deadline_tick']
        options=[a for a in tiles[t] if rx(a)<rx(g) and finish(rx(a),p)<=due]
        obj=dict(s=s,p=p,late=n,ue=u,t=t,due=due,geometric=len(options),evaluated=0,saved_no_loss=0,saved_one_loss=0,saved_other_loss=0,nonrescuing=0,unresolved=0,min_other_losses='',best_witness='',risk_level='')
        allcases.append(obj)
        if not options:continue
        if u<4 or len(A.by[u])!=1:
         obj['unresolved']=len(options);continue
        assert request(u,e['generation_tick'],cells)[0]<t
        sur=nb(A,t);lo,hi=bounds(A,u)
        obj['risk_level']=risk(anchor_forecast(A,p,g,sur),lo,hi)
        for a in options:
         hits=[h for h in sur if conflict(a,h)]
         h=hits[0] if len(hits)==1 else None
         if hits and not(h and h.control[0]==t and h.width==12 and tile(h)==tile(a) and h.ue>=4 and len(A.by[h.ue])==1):
          obj['unresolved']+=1;continue
         if not(e['generation_tick']<=a.interval[0]<due):
          obj['unresolved']+=1;continue
         mod={(u,4,0):(rx(a),due)}
         if h:
          oe=A.ev[h.ue]; ok=lambda tm:oe['generation_tick']<=tm<oe['deadline_tick']
          assert (oe['radio_tick']==rx(h))==ok(h.interval[0])
          mod[(h.ue,4,0)]=(rx(g) if ok(g.interval[0]) else None,oe['deadline_tick'])
         gain,loss=localized(A,p,mod,rx(a),rx(g))
         obj['evaluated']+=1
         if (u,4,0) not in gain:obj['nonrescuing']+=1;continue
         obj['saved_no_loss' if not loss else 'saved_one_loss' if len(loss)==1 else 'saved_other_loss']+=1
         if obj['min_other_losses']=='' or len(loss)<obj['min_other_losses']:
          obj['min_other_losses']=len(loss);obj['best_witness']=str((tile(a),h.ue if h else None,sorted(loss)))
    def save(data,path):
     with path.open('w',encoding='utf-8-sig',newline='') as f:
      w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
    save(allcases,HERE/'六份开发业务_完整授权失期前移普查_20261112.csv')
    print(len(allcases),Counter(r['min_other_losses'] for r in allcases))
    result=[]
    for s in range(6):
     for p in EPOCHS:
      A=Archive(s,p,'WINDOW')
      for t,batch in A.batch.items():
       fresh=[g for g in batch if g.width==12 and g.ue>=4 and A.by[g.ue][0]==g]
       opts=[]
       for a,b in combinations(fresh,2):
        if rx(a)==rx(b):continue
        h,g=sorted([a,b],key=rx)
        if bounds(A,g.ue)[0]<bounds(A,h.ue)[0]:opts.append((h,g))
       if not opts:continue
       opts.sort(key=lambda pair:(bounds(A,pair[1].ue)[0],rx(pair[0]),pair[1].ue,pair[0].ue))
       prior=[(x.ue,rx(x)) for x in nb(A,t) if x.control[0]<t and x.width==12 and rx(x)>=t]
       same=[x for x in batch if x.width==12]
       for mode in ('due','plan','plan_history'):
        chosen=None
        for h,g in opts:
         old=prior if mode=='plan_history' else []
         planned=[(x.ue,rx(x)) for x in same]
         changed=[(x.ue,rx(h) if x==g else rx(g) if x==h else rx(x)) for x in same]
         horizon=max(rx(x) for x in same)
         before=forecast(A,p,t,horizon,old+planned);after=forecast(A,p,t,horizon,old+changed)
         def harm(key):
          if after[key]<=before[key]:return False
          u,cls=key[:2]
          if u<4 or cls!=4:return True
          return risk(after[key],*bounds(A,u))>risk(before[key],*bounds(A,u))
         if mode=='due' or (risk(after[g.ue,4],*bounds(A,g.ue))<risk(before[g.ue,4],*bounds(A,g.ue)) and not any(harm(key) for key in before if key!=(g.ue,4))):
          chosen=h,g;break
        row=dict(s=s,p=p,t=t,mode=mode,pairs=len(opts),advanced='',delayed='',gain='',loss='')
        result.append(row)
        if chosen:
         h,g=chosen;row.update(advanced=g.ue,delayed=h.ue)
         if len(A.by[h.ue])!=1 or len(A.by[g.ue])!=1:continue
         mod={}
         for x,y in [(h,g),(g,h)]:
          e=A.ev[x.ue]; avail=lambda z:e['generation_tick']<=z.interval[0]<e['deadline_tick']
          assert (e['radio_tick']==rx(x))==avail(x)
          mod[(x.ue,4,0)]=(rx(y) if avail(y) else None,e['deadline_tick'])
         gain,loss=localized(A,p,mod,rx(h),rx(g));row.update(gain=str(sorted(gain)),loss=str(sorted(loss)))
    with (HERE/'六份开发业务_WINDOW可见期限换位核对_20261112.csv').open('w',encoding='utf-8-sig',newline='') as f:
     w=csv.DictWriter(f,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
    for m in ('due','plan','plan_history'):
     z=[r for r in result if r['mode']==m]; import ast
     print(m,len(z),sum(r['advanced']!='' for r in z),Counter((len(ast.literal_eval(r['gain'])),len(ast.literal_eval(r['loss']))) for r in z if r['gain']!=''),sum(r['gain']=='' and r['advanced']!='' for r in z))

