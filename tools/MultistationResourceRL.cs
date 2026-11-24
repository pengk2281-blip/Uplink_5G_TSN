using System;
using System.IO;
using System.Linq;
using System.Collections.Generic;
using System.Diagnostics;

// Policy observations use only public state. Deadline labels live separately
// in the evaluator and are never passed to View or the neural network.
partial class InfeedOverlapReplay {
    const int RlR=40,RlQ=12,RlG=35,RlH=12,RlStop=34;
    string rlMode; long rlStart,rlEnd; bool rlLog,rlSample,rlExtra;
    Random rlRandom; RLNet rlNet;
    BinaryWriter rlRecords,rlRewards;
    long rlDecisions,rlMasks,rlDeadStates,rlTeacherRejected,rlMisses,rlUnsent;
    long rlLastRewardCut=-1,rlCostSince,rlLossSince,rlCalls,rlElapsed,rlMax;
    long[] rlTiming=new long[100002];
    readonly SortedDictionary<long,List<Msg>> rlDue=new SortedDictionary<long,List<Msg>>();
    readonly List<long> rlDueKeys=new List<long>();
    readonly int[] rlBest=new int[17];

    sealed class RLNeed {public int Gw,Bytes;public long Due;public bool Now;}
    sealed class RLView {
        public float[] Raw=new float[RlG*RlR],Extra=new float[RlG*RlQ];
        public int[] Low=new int[34],High=new int[34];
        public ulong Mask; public int PublicMask; public bool AlreadyImpossible;
    }
    sealed class RLNet {
        public float[] rw,rb,qw,aw,ab,ow,ob,ww,wb,vw,vb;
        public RLNet(string path) {
            using(var r=new BinaryReader(File.OpenRead(path))) {
                Require(r.ReadInt32()==6231123,"RL weights magic");
                Require(r.ReadInt32()==RlR && r.ReadInt32()==RlQ && r.ReadInt32()==RlH,"RL weights shape");
                rw=Read(r,RlH*RlR);rb=Read(r,RlH);qw=Read(r,RlH*RlQ);
                aw=Read(r,RlH*3*RlH);ab=Read(r,RlH);ow=Read(r,RlH);ob=Read(r,1);
                ww=Read(r,106*RlH);wb=Read(r,106);vw=Read(r,2*2*RlH);vb=Read(r,2);
                Require(r.BaseStream.Position==r.BaseStream.Length,"trailing RL weights");
            }
        }
        static float[] Read(BinaryReader r,int n){var x=new float[n];for(int i=0;i<n;i++)x[i]=r.ReadSingle();return x;}
        public void Forward(RLView v,bool extra,out double[] scores,out double[][] hidden,out double[] values) {
            var h=new double[RlG][];var pool=new double[2*RlH];
            for(int k=0;k<RlH;k++)pool[RlH+k]=double.NegativeInfinity;
            for(int a=0;a<RlG;a++) {
                h[a]=new double[RlH];
                for(int k=0;k<RlH;k++) {
                    double z=rb[k];for(int j=0;j<RlR;j++)z+=rw[k*RlR+j]*v.Raw[a*RlR+j];
                    if(extra)for(int j=0;j<RlQ;j++)z+=qw[k*RlQ+j]*v.Extra[a*RlQ+j];
                    h[a][k]=Math.Tanh(z);pool[k]+=h[a][k]/RlG;pool[RlH+k]=Math.Max(pool[RlH+k],h[a][k]);
                }
            }
            scores=new double[RlG];hidden=new double[RlG][];values=new double[2];
            for(int a=0;a<RlG;a++) {
                hidden[a]=new double[RlH];double score=ob[0];
                for(int k=0;k<RlH;k++) {
                    int off=k*3*RlH;double z=ab[k];
                    for(int j=0;j<RlH;j++)z+=aw[off+j]*h[a][j];
                    for(int j=0;j<2*RlH;j++)z+=aw[off+RlH+j]*pool[j];
                    hidden[a][k]=Math.Tanh(z);score+=ow[k]*hidden[a][k];
                }
                scores[a]=score;
            }
            for(int k=0;k<2;k++){values[k]=vb[k];for(int j=0;j<2*RlH;j++)values[k]+=vw[k*2*RlH+j]*pool[j];}
        }
        public double[] Width(double[] h) {
            var result=new double[106];for(int k=0;k<106;k++){double z=wb[k];for(int j=0;j<RlH;j++)z+=ww[k*RlH+j]*h[j];result[k]=z;}return result;
        }
    }
    void OpenRL(string cfg,string box) {
        var f=File.ReadAllLines(Path.Combine(cfg,"rl.cfg"));rlMode=f[0];
        Require(rlMode=="off" || rlMode=="teacher" || rlMode=="policy","RL mode");
        rlStart=long.Parse(f[1]);rlEnd=long.Parse(f[2]);rlLog=f[3]=="1";rlSample=f[4]=="1";rlExtra=f[5]=="1";
        rlRandom=new Random(int.Parse(f[6]));if(f[7].Length>0)rlNet=new RLNet(f[7]);
        rlRecords=new BinaryWriter(new BufferedStream(File.Create(Path.Combine(box,"rl_decisions.bin")),1<<20));
        rlRewards=new BinaryWriter(new BufferedStream(File.Create(Path.Combine(box,"rl_rewards.bin")),1<<20));
        for(int gw=0;gw<17;gw++)for(int m=0;m<29;m++)rlBest[gw]=Math.Max(rlBest[gw],(gw<2?instrumentedCaps:capacities)[m][106]);
    }
    bool RlActive(long cut){return rlMode!="off" && cut>=rlStart;}
    void RLRegister(Msg m) {
        if(rlMode=="off" || m.Born<Math.Max(500000000L,rlStart))return;
        long d=m.Born+m.F.Ttl;List<Msg> row;
        if(!rlDue.TryGetValue(d,out row)){row=new List<Msg>();rlDue.Add(d,row);}row.Add(m);
    }
    void RLTick(long cut) {
        if(!RlActive(cut))return;
        // Flushing elapsed egress service does not expose that outcome to the
        // policy. It makes the training-only deadline label timely.
        gatedPort.FlushBefore(cut);openPort.FlushBefore(cut);
        rlDueKeys.Clear();foreach(var row in rlDue) {
            if(row.Key>=cut)break;
            foreach(var m in row.Value)if(m.End<0 || m.End>row.Key){++rlLossSince;++rlMisses;}
            rlDueKeys.Add(row.Key);
        }
        foreach(long key in rlDueKeys)rlDue.Remove(key);
        if(rlLastRewardCut>=0 && (rlCostSince!=0 || rlLossSince!=0)) {
            rlRewards.Write(cut);rlRewards.Write(rlCostSince);rlRewards.Write(rlLossSince);
        }
        rlCostSince=rlLossSince=0;rlLastRewardCut=cut;
    }
    static float Clip(double x,double max){return (float)Math.Max(-max,Math.Min(max,x));}
    static float Age(long cut,long t,double scale){return t<0?-1:Clip((cut-t)/scale,10);}
    List<RLNeed> RLNeeds(long cut) {
        var n=new List<RLNeed>();
        for(int gw=0;gw<14;gw++) {
            long release=CurrentRelease(gw,cut),due=release+ContractTtl(gw);
            int pending=0;foreach(var tx in waiting)if(tx.Gw==gw && tx.Start>=release)pending+=tx.Cap;
            int wave=0;
            if(gw<2 && cut<WaveRelease(cut)+MonitorDeadline)wave=(int)Math.Min(WaveIp,Math.Max(0,OfferedWave(cut)-confirmedWaveIp[gw]));
            int wc=Math.Min(wave,pending);pending-=wc;wave-=wc;
            if(wave>0)n.Add(new RLNeed{Gw=gw,Bytes=wave,Due=WaveRelease(cut)+MonitorDeadline-1,Now=true});
            if(release>=0 && cut<due) {
                var c=credit[gw];long decoded=gw<9?(decodedPeriod==release?decodedNonWave[gw]:0):(c.Release==release?c.Decoded:0);
                int upper=c.Release==release?c.Upper:ContractSize(gw);
                int bytes=(int)Math.Min(upper,Math.Max(0,ContractSize(gw)-decoded));
                if(states[gw].LastEmpty>=release)bytes=0;
                bytes=Math.Max(0,bytes-pending);
                if(bytes>0)n.Add(new RLNeed{Gw=gw,Bytes=bytes,Due=due,Now=true});
            }
        }
        n.Sort((a,b)=>a.Due.CompareTo(b.Due));return n;
    }
    int RLFuture(long cut,long due) {
        long last=(due-Early-2*Slot-1)/Period;
        long first=cut/Period+1;if(last<first)return 0;
        int result=checked((int)(2*(last-first+1)));
        // The inherited calendar is empty in this source, but the accounting
        // also handles registered occupied grants without future radio access.
        if(calendar.Count>0)for(long b=first;b<=last;b++){int[] bg;if(calendar.TryGetValue(b,out bg))result-=(bg[0]>0?1:0)+(bg[1]>0?1:0);}
        return result;
    }
    static int RLRequired(List<RLNeed> n,long due,int chosen,int capacity,int[] peaks) {
        int[] sum=new int[17];int residual=capacity;
        foreach(var a in n) {
            if(a.Due>due)break;int bytes=a.Bytes;
            if(a.Gw==chosen && a.Now){int use=Math.Min(residual,bytes);bytes-=use;residual-=use;}
            sum[a.Gw]+=bytes;
        }
        int result=0;for(int gw=0;gw<17;gw++)result+=CeilDiv(sum[gw],peaks[gw]);return result;
    }
    bool RLFeasible(List<RLNeed> n,long cut,int chosen,int capacity,int remaining) {
        foreach(var a in n) {
            // Known future periodic releases consume future opportunities;
            // they cannot be prepaid with the current candidate grant.
            int future=0;
            for(int gw=0;gw<14;gw++) {
                long first=CurrentRelease(gw,cut)+ContractPeriod(gw),latest=Math.Min(sourceEnd-1,a.Due-ContractTtl(gw));
                if(first<=latest)future+=checked((int)((latest-first)/ContractPeriod(gw)+1))*CeilDiv(ContractSize(gw),rlBest[gw]);
            }
            int served=cut+Early+2*Slot<a.Due?capacity:0;
            if(RLRequired(n,a.Due,chosen,served,rlBest)+future>RLFuture(cut,a.Due)+remaining)return false;
        }
        return true;
    }
    RLView RLObserve(long cut,int[] bg) {
        var v=new RLView();int used0=bg[0],used1=bg[1],taken=(used0>0?1:0)+(used1>0?1:0),lastPos=0;
        foreach(var g in grants){if(g.Pos==0)used0+=g.Width;else used1+=g.Width;++taken;lastPos=g.Pos;}
        int remaining=2-taken;var needs=RLNeeds(cut);
        bool safe=RLFeasible(needs,cut,-1,0,remaining);v.AlreadyImpossible=!safe;
        if(!safe)++rlDeadStates;
        int count=0;double totalUpper=0,totalPending=0;
        for(int gw=0;gw<17;gw++){if(states[gw].Estimate()!=0){++count;v.PublicMask|=1<<gw;}totalUpper+=states[gw].Upper;}
        foreach(var tx in waiting)totalPending+=tx.Cap;
        for(int gw=0;gw<17;gw++) {
            var s=states[gw];int estimate=s.Estimate();int[] link=RadioCaps(gw);
            int pc=0,pn=0;long nextFeedback=-1;
            foreach(var tx in waiting)if(tx.Gw==gw){pc+=tx.Cap;++pn;nextFeedback=nextFeedback<0?tx.Public:Math.Min(nextFeedback,tx.Public);}
            long release=gw<14?CurrentRelease(gw,cut):-1,due=release+(gw<14?ContractTtl(gw):50000000L);
            double decoded=gw<14 && credit[gw].Release==release?credit[gw].Decoded:0;
            double wave=gw<2?Math.Max(0,OfferedWave(cut)-confirmedWaveIp[gw]):0;
            double nonwave=gw<9 && decodedPeriod==release?decodedNonWave[gw]:0;
            double lower=0;long firstDue=long.MaxValue;
            foreach(var n in needs)if(n.Gw==gw){lower+=n.Bytes;firstDue=Math.Min(firstDue,n.Due);}
            for(int pos=0;pos<2;pos++) {
                int a=2*gw+pos,o=a*RlR,q=a*RlQ;
                v.Raw[o+1]=gw/16f;v.Raw[o+2]=gw<9?1:0;v.Raw[o+3]=gw>=9&&gw<14?1:0;v.Raw[o+4]=gw>=14?1:0;v.Raw[o+5]=gw<2?1:0;
                v.Raw[o+6]=pos;v.Raw[o+7]=estimate<0?1:0;v.Raw[o+8]=Clip(s.Upper/120000.0,10);
                v.Raw[o+9]=Clip((s.Cum-s.BSRCum)/120000.0,10);v.Raw[o+10]=Age(cut,s.BSRPublished,500000000.0);
                v.Raw[o+11]=Age(cut,s.SRPublished,50000000.0);v.Raw[o+12]=Age(cut,s.Since,50000000.0);v.Raw[o+13]=Age(cut,s.LastIssue,50000000.0);
                v.Raw[o+14]=Age(cut,s.LastEmpty,500000000.0);v.Raw[o+15]=link[106]/20000f;
                v.Raw[o+16]=(106-used0)/106f;v.Raw[o+17]=(106-used1)/106f;v.Raw[o+18]=remaining/2f;
                v.Raw[o+19]=(cut%100000000L)/100000000f;v.Raw[o+20]=(cut%60000000000L)/60000000000f;v.Raw[o+21]=(cut%WaveInterval)/(float)WaveInterval;
                v.Raw[o+22]=Clip(decoded/120000,10);v.Raw[o+23]=gw<14?ContractSize(gw)/120000f:0;v.Raw[o+24]=release<0?-1:Clip((due-cut)/500000000.0,10);
                v.Raw[o+25]=s.SRSample>s.BSRSample?1:0;v.Raw[o+26]=pc/120000f;v.Raw[o+27]=pn/2f;v.Raw[o+28]=nextFeedback<0?-1:Clip((nextFeedback-cut)/10000000.0,10);
                v.Raw[o+29]=Clip(wave/WaveIp,10);v.Raw[o+30]=Clip(nonwave/120000,10);v.Raw[o+31]=count/17f;v.Raw[o+32]=waiting.Count/4f;
                v.Raw[o+33]=Clip(totalPending/120000,10);v.Raw[o+34]=Clip(totalUpper/500000,10);v.Raw[o+35]=rlBest[gw]/20000f;
                v.Raw[o+36]=gw<14?Clip((credit[gw].Release==release?credit[gw].Upper:ContractSize(gw))/120000.0,10):0;v.Raw[o+37]=gw<14&&release>=0?Clip((cut-release)/(double)ContractTtl(gw),10):0;
                v.Raw[o+38]=Age(cut,s.BSRSample,500000000.0);v.Raw[o+39]=Age(cut,s.SRSample,50000000.0);
                v.Extra[q]=Clip(lower/Math.Max(1,link[106]),20);v.Extra[q+1]=Clip(Math.Max(0,s.Upper-(s.Cum-s.BSRCum))/Math.Max(1.0,link[106]),20);
                v.Extra[q+2]=Clip(Math.Max(0,wave-pc)/Math.Max(1,link[106]),20);v.Extra[q+3]=pc/(float)Math.Max(1,link[106]);
                v.Extra[q+4]=gw<14?Clip(Math.Max(0,ContractSize(gw)-decoded-pc)/Math.Max(1.0,rlBest[gw]),20):0;
                v.Extra[q+5]=firstDue==long.MaxValue?1:Clip(RLFuture(cut,firstDue)/20.0,10);
                double margin=20;foreach(var n in needs)margin=Math.Min(margin,RLFuture(cut,n.Due)+remaining-RLRequired(needs,n.Due,-1,0,rlBest));
                v.Extra[q+6]=Clip(margin/20,10);v.Extra[q+7]=firstDue==long.MaxValue?1:Clip((firstDue-cut)/50000000.0,10);
                v.Extra[q+8]=Clip(Math.Max(0,lower-link[106])/Math.Max(1.0,link[106]),20);v.Extra[q+9]=Clip((decoded+nonwave)/120000,10);
                v.Extra[q+10]=s.Since<0?1:Clip((s.Since+50000000L-cut-Early-pos*Slot-2*Slot)/50000000.0,10);
                v.Extra[q+11]=firstDue!=long.MaxValue&&RLFuture(cut,firstDue)==0?1:0;
                int free=106-(pos==0?used0:used1);bool same=false;foreach(var g in grants)if(g.Gw==gw&&g.Pos==pos)same=true;
                if(remaining<=0 || estimate==0 || free<=0 || same || pos<lastPos)continue;
                long pub=estimate<0?s.SRPublished:s.BSRPublished;Require(pub>=0&&pub<cut,"RL nonpublic request");
                int lo=1;while(lo<=free&&link[lo]<=0)lo++;if(lo>free)continue;
                if(safe&&!RLFeasible(needs,cut,gw,link[free],remaining-1)){++rlMasks;continue;}
                if(safe){int hi=free;while(lo<hi){int mid=(lo+hi)/2;if(RLFeasible(needs,cut,gw,link[mid],remaining-1))hi=mid;else lo=mid+1;}}
                v.Low[a]=lo;v.High[a]=free;v.Mask|=1UL<<a;
            }
        }
        int so=RlStop*RlR;v.Raw[so]=1;v.Raw[so+16]=(106-used0)/106f;v.Raw[so+17]=(106-used1)/106f;v.Raw[so+18]=remaining/2f;v.Raw[so+31]=count/17f;v.Raw[so+32]=waiting.Count/4f;
        if(!safe||RLFeasible(needs,cut,-1,0,0))v.Mask|=1UL<<RlStop;
        // No known request can repair an already constrained view; never use a
        // hidden-state/teacher action as a fallback.
        if(v.Mask==0){v.Mask=1UL<<RlStop;v.AlreadyImpossible=true;++rlDeadStates;}
        return v;
    }
    int RLChoose(double[] scores,Func<int,bool> allowed,out double lp) {
        double max=double.NegativeInfinity;int best=-1;for(int i=0;i<scores.Length;i++)if(allowed(i)&&scores[i]>max){max=scores[i];best=i;}
        Require(best>=0,"empty categorical support");double sum=0;for(int i=0;i<scores.Length;i++)if(allowed(i))sum+=Math.Exp(scores[i]-max);
        int chosen=best;if(rlSample){double r=rlRandom.NextDouble()*sum;for(int i=0;i<scores.Length;i++)if(allowed(i)){r-=Math.Exp(scores[i]-max);if(r<=0){chosen=i;break;}}}
        lp=scores[chosen]-max-Math.Log(sum);return chosen;
    }
    void RLStore(long cut,RLView v,int a,int width,double lp,double[] values) {
        ++rlDecisions;if(!rlLog)return;
        rlRecords.Write(cut);rlRecords.Write(a);rlRecords.Write(width);rlRecords.Write((float)lp);
        rlRecords.Write((float)(values==null?0:values[0]));rlRecords.Write((float)(values==null?0:values[1]));
        rlRecords.Write(v.Mask);rlRecords.Write(a==RlStop?0:v.Low[a]);rlRecords.Write(a==RlStop?0:v.High[a]);
        foreach(float x in v.Raw)rlRecords.Write(x);foreach(float x in v.Extra)rlRecords.Write(x);
    }
    void RLTeacher(long cut,Grant g) {
        if(rlMode!="teacher" || !RlActive(cut))return;
        int[] bg; if(!calendar.TryGetValue(cut/Period,out bg))bg=noBackground;
        var v=RLObserve(cut,bg);int a=2*g.Gw+g.Pos;
        if((v.Mask&(1UL<<a))==0 || g.Width<v.Low[a] || g.Width>v.High[a])++rlTeacherRejected;
        RLStore(cut,v,a,g.Width,0,null);
    }
    void RLBook(long cut,Grant g){if(RlActive(cut))rlCostSince+=12L*g.Width;}
    void PlanRL(long b,long cut,int[] bg) {
        grants.Clear();deferredMask=0;
        int booked=(bg[0]>0?1:0)+(bg[1]>0?1:0),used0=bg[0],used1=bg[1];
        for(int order=booked;order<2;order++) {
            var v=RLObserve(cut,bg);
            if(v.PublicMask==0)break;
            double[] scores,values;double[][] hidden;rlNet.Forward(v,rlExtra,out scores,out hidden,out values);
            double lp;int a=RLChoose(scores,i=>(v.Mask&(1UL<<i))!=0,out lp),width=0;
            if(a!=RlStop){double wp;var ws=rlNet.Width(hidden[a]);width=1+RLChoose(ws,i=>i+1>=v.Low[a]&&i+1<=v.High[a],out wp);lp+=wp;}
            RLStore(cut,v,a,width,lp,values);if(a==RlStop)break;
            int gw=a/2,pos=a%2;var s=states[gw];int est=s.Estimate(),floor=EstimateFloor(gw,cut);int[] link=RadioCaps(gw);
            var g=new Grant{Order=order,Pos=pos,Gw=gw,Width=width,First=pos==0?used0:used1,CandidateMask=v.PublicMask,SrMask=est<0?1<<gw:0,
                Published=est<0?s.SRPublished:s.BSRPublished,Sample=est<0?s.SRSample:s.BSRSample,Floor=floor,
                Target=Math.Max(floor,est<0?(gw<9?1028:gw<14?278:136):est),WidthFacts=PublicWidthFacts(gw,est,floor,cut)};
            g.VehicleProbe=gw>=9&&gw<14&&est<0&&g.Target==278;
            Require(g.Published>=0&&g.Published<cut&&g.First+width<=106,"RL illegal grant");
            if(pos==0)used0+=width;else used1+=width;
            long start=cut+Early+pos*Slot;s.Issue(start,link[width],gw<14);OnIssued(g,start,link[width]);g.Serial=s.Issued;g.Cum=s.Cum;
            grants.Add(g);AccountBooking(g,cut);RLBook(cut,g);
        }
        EndContinuationBatch(cut);FinishWaitBatch(cut);
    }
    void Plan(long b,long cut,int[] bg) {
        long t=Stopwatch.GetTimestamp();
        if(rlMode=="policy" && RlActive(cut))PlanRL(b,cut,bg);
        else {
            PlanReference(b,cut,bg);
            if(rlMode=="teacher"&&RlActive(cut)&&grants.Count+(bg[0]>0?1:0)+(bg[1]>0?1:0)<2) {
                var v=RLObserve(cut,bg);if(v.PublicMask!=0){if((v.Mask&(1UL<<RlStop))==0)++rlTeacherRejected;RLStore(cut,v,RlStop,0,0,null);}
            }
        }
        if(RlActive(cut)) {long elapsed=Stopwatch.GetTimestamp()-t;++rlCalls;rlElapsed+=elapsed;rlMax=Math.Max(rlMax,elapsed);++rlTiming[(int)Math.Min(100001,elapsed*1000000L/Stopwatch.Frequency)];}
    }
    void RLSettleUnsent() {
        if(rlMode=="off")return;
        for(int gw=0;gw<17;gw++)for(int c=0;c<3;c++)while(queues[gw,c].Count>0){var m=queues[gw,c].Dequeue();m.End=m.OpenEnd=-1;++rlUnsent;Finish(m);}
    }
    void CloseRL(string box) {
        RLTick(horizon+1);rlRecords.Dispose();rlRewards.Dispose();
        File.WriteAllText(Path.Combine(box,"rl_counts.csv"),"decisions,masked,already_impossible,teacher_rejected,deadline_misses,unsent,calls,ticks,max_ticks,frequency\n"+
            String.Join(",",new long[]{rlDecisions,rlMasks,rlDeadStates,rlTeacherRejected,rlMisses,rlUnsent,rlCalls,rlElapsed,rlMax,Stopwatch.Frequency})+"\n");
        using(var w=new StreamWriter(Path.Combine(box,"rl_timing.csv"))){w.WriteLine("microseconds,count");for(int i=0;i<rlTiming.Length;i++)if(rlTiming[i]>0)w.WriteLine(i+","+rlTiming[i]);}
    }
    static void RLSelfTest() {
        var x=new InfeedOverlapReplay();x.sourceEnd=100000000000L;for(int i=0;i<17;i++)x.rlBest[i]=20000;
        var n=new List<RLNeed>();for(int i=9;i<14;i++)n.Add(new RLNeed{Gw=i,Bytes=278,Due=60300000000L,Now=true});
        Require(x.RLFuture(60280000000L,60300000000L)==4,"shared future calendar");
        Require(x.RLFeasible(n,60280000000L,3,20000,1),"first press still permits one car");
        Require(!x.RLFeasible(n,60280000000L,3,20000,0),"five cars cannot share four grants");
        Require(x.RLFeasible(n,60280000000L,9,278,0),"serve one car makes count feasible");
        Console.WriteLine("RL shared-capacity necessary-condition selftest passed");
    }
}
