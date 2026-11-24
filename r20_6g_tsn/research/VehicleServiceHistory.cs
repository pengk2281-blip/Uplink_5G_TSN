using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;

// Extension of the unchanged streaming bearer, local-packing and TSN executor.
partial class InfeedOverlapReplay {
    sealed class Credit {
        public long Release=-1, LastPublic=-1, Decoded;
        public int Upper;
    }
    sealed class Transmission {
        public int Gw, Cap, Used, PeriodicUseful, Bin=-1;
        public long Start, Public;
    }
    struct Bound {
        public int Lower, Upper, Pending, Nominal;
        public long Release, Due, LastPublic;
    }
    readonly Credit[] credit=Enumerable.Range(0,14).Select(i=>new Credit()).ToArray();
    readonly List<Transmission> waiting=new List<Transmission>(4);
    readonly int[][] capacities=new int[29][];
    int[] burstCaps; byte[] mcsTrace;
    int traceStride, rowOffset;
    long traceBatches;
    bool useHistory;
    StreamWriter choices, contested;
    long contestedCut=-1;
    int[] stableRank=new int[17];
    long grantsInHistory, grantTargets, chargedSrs, upperLowerAmbiguity, boundsChecked;
    static int CeilDiv(int a,int b) {return a<=0?0:1+(a-1)/b;}
    static int ContractSize(int gw){return gw<9?101904:278;}
    static long ContractPeriod(int gw){return gw<9?60000000000L:100000000L;}
    static long ContractTtl(int gw){return gw<9?500000000L:100000000L;}
    long CurrentRelease(int gw,long t) {
        long last=Math.Min(t,sourceEnd-1), first=gw<9?pressPhase:vehiclePhase;
        return last<first?-1:Aligned(last,first,ContractPeriod(gw));
    }
    void ResetCredit(int gw,long release) {
        Credit c=credit[gw]; if(c.Release==release)return;
        Require(release>c.Release,"nonmonotone contract history");
        c.Release=release;c.Upper=ContractSize(gw);c.Decoded=0;c.LastPublic=-1;
    }
    void ObserveDelivered(long cut) {
        // The two positions have ordered publication times. An empty grant has no BSR.
        // Publication of no usable payload retires only the in-flight commitment.
        int i=0;
        while(i<waiting.Count) {
            Transmission x=waiting[i];
            if(x.Public>=cut){++i;continue;}
            if(x.Gw<14) {
                long release=CurrentRelease(x.Gw,cut);
                if(release>=0 && x.Start>=release && x.Start<release+ContractTtl(x.Gw)) {
                    ResetCredit(x.Gw,release);
                    Credit c=credit[x.Gw]; c.Decoded+=x.Used;c.LastPublic=x.Public;
                    if(x.Bin>=0) {
                        int upper=x.Bin>=limits.Length?int.MaxValue:limits[x.Bin];
                        c.Upper=Math.Min(c.Upper,upper);
                    }
                }
            }
            waiting.RemoveAt(i);
        }
    }
    void OpenRadio(string cfg,string output,string policy) {
        string[] lines=File.ReadAllLines(Path.Combine(cfg,"radio"));
        foreach(string line in File.ReadLines(Path.Combine(cfg,"tbs"))) {
            var v=Ints(line); capacities[v[0]]=v.Skip(1).ToArray();
            Require(capacities[v[0]].Length==107,"wrong width table");
        }
        traceStride=int.Parse(lines[1]); Require(traceStride==17,"wrong radio gateway count");
        mcsTrace=File.ReadAllBytes(lines[0]); traceBatches=mcsTrace.LongLength/traceStride;
        Require(traceBatches>0 && mcsTrace.LongLength%traceStride==0,"radio rows");
        burstCaps=new int[17];useHistory=policy=="history";
        choices=new StreamWriter(Path.Combine(output,"choices.csv"));
        contested=new StreamWriter(Path.Combine(output,"contested_batches.csv"));
        contested.WriteLine("cut_ns,first_gateway,second_gateway,first_position,second_position,first_width,second_width");
        choices.WriteLine("cut_ns,order,event_class,event_gateway,press_gateway,wait_batches,event_public_ns,press_last_feedback_ns,event_mcs,press_mcs,baseline_gateway,history_gateway,chosen_before_force,booked_shadow_gateway,press_lower_IP_B,press_upper_IP_B,press_pending_IP_B,press_nominal_IP_B,lower_grants,upper_grants,nominal_grants,available_after_event,ambiguous,due_ns,decoded_IP_B,mask,payload_wait_origin_ns,audit_press_as_of_feedback_IP_B");
    }
    void RadioAt(long batch) {
        long row=Math.Min(batch,traceBatches-1);
        Require(batch<traceBatches || batch*Period>=sourceEnd,"radio ended before business");
        rowOffset=checked((int)(row*traceStride));
        for(int gw=0;gw<17;gw++) {
            int mcs=mcsTrace[rowOffset+gw];Require(mcs<=28 && capacities[mcs]!=null,"invalid MCS");
            burstCaps[gw]=capacities[mcs][106];
        }
    }
    int[] RadioCaps(int gw){return capacities[mcsTrace[rowOffset+gw]];}
    void OnIssued(Grant g,long start,int capacity) {
        g.ServiceCapacity=capacity;
        g.PublicRecord=new Transmission{Gw=g.Gw,Start=start,Cap=capacity,Public=start+2*Slot};
        waiting.Add(g.PublicRecord);
    }
    Bound Remaining(int gw,long cut) {
        Bound result=new Bound(); long release=CurrentRelease(gw,cut);
        result.Release=release; result.Due=release+ContractTtl(gw);result.LastPublic=-1;
        if(release<0 || cut>=result.Due)return result;
        ResetCredit(gw,release); Credit c=credit[gw]; result.LastPublic=c.LastPublic;
        result.Upper=c.Upper;
        result.Lower=Math.Min(result.Upper,(int)Math.Max(0,ContractSize(gw)-c.Decoded));
        result.Nominal=EstimateFloor(gw,cut);
        foreach(var x in waiting) if(x.Gw==gw && x.Start>=release)result.Pending+=x.Cap;
        return result;
    }
    int Oldest(int mask) {
        int best=-1;long min=long.MaxValue;
        for(int i=0;i<17;i++) {
            int gw=stableRank[i];
            if((mask&(1<<gw))==0)continue;
            long t=Math.Max(states[gw].Since,states[gw].LastIssue);
            if(t<min) {min=t;best=gw;}
        }
        return best;
    }
    static int RoleChoice(int needLower,int needUpper,int available,int eventGw,int pressGw,int baseline) {
        if(needLower>available)return pressGw;
        if(needUpper<=available)return eventGw;
        return baseline;
    }
    int CheckPressAfterChoice(int gw,Bound bound,long cut) {
        int owed=0;
        foreach(var m in queues[gw,1]) if(m.Born==bound.Release)owed+=m.F.Ip-m.Sent;
        foreach(var x in waiting)
            if(x.Gw==gw && x.Start>=bound.Release && x.Start<cut)owed+=x.PeriodicUseful;
        Require(owed>=bound.Lower && owed<=bound.Upper,"periodic feedback bound");
        ++boundsChecked;return owed;
    }
    void CompareService(int menu,int anchor,long cut,int order,ref int best) {
        // The inherited continuation priority applies throughout both trajectories.
        long release=CurrentRelease(0,cut), due=release+ContractTtl(0);
        if(release<0 || cut>=due || (menu&511)==0 || (menu&~511)==0)return;
        foreach(var g in grants)menu &= ~(1<<g.Gw);
        int cars=0,stations=0,feeds=menu&(7<<14);
        for(int gw=9;gw<14;gw++)
            if((menu&(1<<gw))!=0 && states[gw].LastBsrFromVehicleProbe && states[gw].Estimate()>0)cars|=1<<gw;
        if((cars|feeds)==0)return;
        for(int i=0;i<17;i++)stableRank[i]=Ring[(anchor+i)%17];
        int oldPress=0;
        for(int gw=0;gw<9;gw++) {
            if((menu&(1<<gw))==0)continue;
            Bound v=Remaining(gw,cut);
            if(v.Nominal>0)oldPress|=1<<gw;
            if(v.Upper>v.Pending)stations|=1<<gw;
        }
        if(cars!=0 && oldPress!=0 && ((cars|oldPress)&(1<<best))!=0)best=Oldest(cars);
        int baseline=best;
        if(cut+Early+2*Slot>=due || stations==0 || ((cars|feeds|stations)&(1<<best))==0)return;
        int eventGw=(cars|feeds)!=0 && ((cars|feeds)&(1<<best))!=0 ? best:Oldest(cars|feeds);
        int pressGw=-1,maxNeed=-1;
        if((stations&(1<<baseline))!=0)pressGw=baseline;
        else for(int k=0;k<17;k++) {
            int gw=stableRank[k];if((stations&(1<<gw))==0)continue;
            Bound v=Remaining(gw,cut);
            int n=CeilDiv(v.Upper-v.Pending,burstCaps[gw]);
            if(n>maxNeed) {maxNeed=n;pressGw=gw;}
        }
        if(eventGw<0 || pressGw<0)return;
        int lo=0,hi=0,nominal=0;
        for(int gw=0;gw<14;gw++) {
            Bound v=Remaining(gw,cut);
            if(v.Release>=0 && v.Due<=due) {
                lo+=CeilDiv(v.Lower-v.Pending,burstCaps[gw]);
                hi+=CeilDiv(v.Upper-v.Pending,burstCaps[gw]);
                nominal+=CeilDiv(v.Nominal,burstCaps[gw]);
            }
            long period=ContractPeriod(gw), ttl=ContractTtl(gw);
            long first=v.Release<0?(gw<9?pressPhase:vehiclePhase):v.Release+period;
            long latest=Math.Min(sourceEnd-1,due-ttl);
            if(first<=latest) {
                int nr=(int)(1+(latest-first)/period)*CeilDiv(ContractSize(gw),burstCaps[gw]);
                lo+=nr;hi+=nr;nominal+=nr;
            }
        }
        // Positions later than this batch need one slot for radio, one for forwarding
        // and a positive egress serialization interval. Use the published calendar, not future MCS.
        int nextBatches=(int)Math.Max(0,(due-cut-Early-2*Slot-1)/Period);
        int available=1-order+2*nextBatches;
        int answer=RoleChoice(lo,hi,available,eventGw,pressGw,baseline);
        int shadow=RoleChoice(nominal,nominal,available,eventGw,pressGw,baseline);
        if(useHistory)best=answer;
        Bound p=Remaining(pressGw,cut);
        var e=states[eventGw];long pub=e.Estimate()>0?e.BSRPublished:e.SRPublished;
        long waitOrigin=e.Since;
        Require(pub<cut && pub>=0 && waitOrigin>=0 && waitOrigin<cut && p.LastPublic<cut,"public causal cutoff");
        long ambiguous=lo<=available && available<hi?1:0;
        ++grantTargets;if(answer!=baseline)++grantsInHistory;upperLowerAmbiguity+=ambiguous;
        contestedCut=cut;
        choices.WriteLine(String.Join(",",new long[]{cut,order,eventGw>=14?1:0,eventGw,pressGw,
            (cut-waitOrigin)/Period,pub,p.LastPublic,mcsTrace[rowOffset+eventGw],mcsTrace[rowOffset+pressGw],
            baseline,answer,best,shadow,p.Lower,p.Upper,p.Pending,p.Nominal,lo,hi,nominal,available,
            ambiguous,due,credit[pressGw].Decoded,menu,waitOrigin,CheckPressAfterChoice(pressGw,p,cut)}));
    }
    partial void EndContinuationBatch(long cut) {
        if(cut!=contestedCut)return;
        var a=grants[0];var b=grants.Count>1?grants[1]:null;
        contested.WriteLine(String.Join(",",new long[]{cut,a.Gw,b==null?-1:b.Gw,a.Pos,b==null?-1:b.Pos,
            a.Width,b==null?0:b.Width}));
    }
    void CloseRadio(string outdir) {
        choices.Dispose();contested.Dispose();long ticks=(horizon+Period-1)/Period;chargedSrs=ticks*36;
        using(var w=new StreamWriter(Path.Combine(outdir,"radio_costs.csv"))) {
            w.WriteLine("srs_PRB_symbols,probes,per_UE_probes,public_contests,recommended_changes,ambiguous,radio_trace_rows,checked_press_bounds");
            w.WriteLine(String.Join(",",new long[]{chargedSrs,ticks*9,ticks,grantTargets,grantsInHistory,upperLowerAmbiguity,traceBatches,boundsChecked}));
        }
    }
}
