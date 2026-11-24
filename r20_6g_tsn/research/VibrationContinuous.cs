using System;
using System.IO;

partial class InfeedOverlapReplay {
    // All marks are attached at grant construction time, before local packet packing.
    sealed class PressProbe {
        public long Cut, Start, Serial, LastEmpty, LargeRelease;
    }
    sealed class ShortBalance {
        public long Cut, Publication;
        public PressProbe Probe;
    }
    readonly ShortBalance[] shortBalances = new ShortBalance[9];
    string continuousMode;
    StreamWriter actions, admissions;
    long decidedWave = -1, counterCut = -1;
    int counterOrder, counterAlternative, overrideCount;
    bool dualAdmitted, decisionWindow, decisionForced;
    int decisionReference, alternative, shortGateway, shortMask, shortBytes;
    long alternativePublic, alternativeDue, shortPublic, shortSample;
    int alternativeLower, alternativeUpper, alternativePending;
    PressProbe currentProbe;

    void OpenContinuous(string config, string output) {
        string[] lines = File.ReadAllLines(Path.Combine(config,"continuous.cfg"));
        continuousMode=lines[0];
        Require(continuousMode=="reference" || continuousMode=="wave" || continuousMode=="combined","continuous arm");
        if(lines.Length>1 && lines[1].Trim().Length>0) {
            long[] f=Array.ConvertAll(lines[1].Split(','),long.Parse);
            Require(f.Length==3 && continuousMode=="combined","counterfactual configuration");
            counterCut=f[0]; counterOrder=(int)f[1]; counterAlternative=(int)f[2];
        }
        actions=new StreamWriter(Path.Combine(output,"continuous_actions.csv"));
        actions.WriteLine("cut_ns,order,chosen,alternative,reference,short_gateway,short_mask,mask,pos,width,first_prb,capacity_ip,chosen_public_ns,alternative_public_ns,short_sample_ns,short_public_ns,short_estimate,alternative_stat_lower,alternative_stat_upper,alternative_stat_pending,alternative_stat_due_ns,wave_window,dual_admitted,forced,short_last_empty_ns,short_large_release_ns,short_serial,short_first_cut_ns,probe_bare,probe_identified,probe_last_empty_ns,probe_large_release_ns");
        admissions=new StreamWriter(Path.Combine(output,"wave_admission.csv"));
        admissions.WriteLine("release_ns,cut_ns,order,mask,slots,car_reserve,need0,need1,capacity0,capacity1,mcs0,mcs1,admitted");
    }
    void CloseContinuous() {
        actions.Dispose(); admissions.Dispose();
        Require(counterCut<0 || overrideCount==1,"counterfactual was not used once");
    }
    long LastLargeRelease(int gw,long t) {
        long press=CurrentRelease(gw,t);
        if(gw>=2)return press;
        long wave=Aligned(Math.Min(t,sourceEnd-1),0,WaveInterval);
        return Math.Max(press,wave);
    }
    void ObserveShort(Notice n,long cut) {
        if(!n.BSR || n.ShortProbe==null || n.Bin==0) return;
        var p=n.ShortProbe;
        Require(n.Serial==p.Serial && n.Sample==p.Start && p.LastEmpty>=p.LargeRelease &&
                p.LastEmpty<p.Cut && p.Cut<p.Start && n.Public<cut,"invalid observed short balance");
        var s=states[n.Gw];
        if(s.BSRSample!=n.Sample || s.Estimate()<=0 || LastLargeRelease(n.Gw,cut)!=p.LargeRelease) return;
        shortBalances[n.Gw]=new ShortBalance{Cut=cut,Publication=n.Public,Probe=p};
    }
    int GrantsAtCurrentRate(int gw, GlobalWork w) {
        long remaining=w.WaveLeft;
        if(w.WaveLeft==WaveIp)
            remaining=Math.Max(remaining,ContractSize(gw)+WaveIp-w.Decoded);
        return CeilDiv((int)Math.Max(0,remaining-w.Pending),RadioCaps(gw)[106]);
    }
    void ApplyContinuousWave(int mask,int anchor,long cut,int order,long release,int slots,
                              GlobalWork w0,GlobalWork w1,int inherited,ref int best) {
        if(decidedWave!=release && (mask&3)==3 && w0.WaveLeft>0 && w1.WaveLeft>0) {
            int need0=GrantsAtCurrentRate(0,w0), need1=GrantsAtCurrentRate(1,w1);
            int cars=0;
            for(int gw=9;gw<14;gw++) {
                // Account for the vehicle update due with this waveform, including
                // publicly calendared vehicles that have not yet raised a request.
                if(states[gw].LastIssue<release && CurrentRelease(gw,cut)+ContractTtl(gw)<=release+MonitorDeadline)
                    ++cars;
            }
            decidedWave=release;
            dualAdmitted=need0+need1+cars<=slots;
            admissions.WriteLine(String.Join(",",new long[]{release,cut,order,mask,slots,cars,need0,need1,
                RadioCaps(0)[106],RadioCaps(1)[106],mcsTrace[rowOffset],mcsTrace[rowOffset+1],dualAdmitted?1:0}));
        }
        if(continuousMode=="reference" || decidedWave!=release || !dualAdmitted)return;
        int priority=mask&(~511);
        if(priority!=0) {best=FirstInRing(priority,anchor);return;}
        bool can0=(mask&1)!=0 && w0.FeedbackNeed>0;
        bool can1=(mask&2)!=0 && w1.FeedbackNeed>0;
        if(!can0 && !can1){best=inherited;return;}
        if(!can0){best=1;return;}
        if(!can1){best=0;return;}
        if(monitorBookings[0]!=monitorBookings[1])best=monitorBookings[0]<monitorBookings[1]?0:1;
        else best=(int)((release/ContractPeriod(0))%2);
    }
    void RecordAlternativeDebt(int gw,long cut) {
        alternativeLower=alternativeUpper=alternativePending=-1;
        alternativeDue=-1;
        if(gw>=9)return;
        long release=CurrentRelease(gw,cut);
        alternativeDue=release+ContractTtl(gw);
        if(release<0 || alternativeDue<=cut)return;
        var c=credit[gw];
        alternativeUpper=c.Release==release?c.Upper:ContractSize(gw);
        long decoded=c.Release==release?c.Decoded:0;
        alternativeLower=(int)Math.Min(alternativeUpper,Math.Max(0,ContractSize(gw)-decoded));
        alternativePending=0;
        foreach(var tx in waiting)
            if(tx.Gw==gw && tx.Start>=release)alternativePending+=tx.Cap;
    }
    void ApplyShort(int mask,int anchor,long cut,int order,ref int best) {
        alternative=best; shortGateway=-1; shortMask=0; shortPublic=shortSample=-1; shortBytes=-1;
        currentProbe=null; decisionForced=false;
        var alt=states[alternative];
        alternativePublic=alt.Estimate()<0?alt.SRPublished:alt.BSRPublished;
        Require(alternativePublic>=0 && alternativePublic<cut,"alternative without public demand");
        RecordAlternativeDebt(alternative,cut);
        for(int k=0;k<Ring.Length;k++) {
            int gw=Ring[(anchor+k)%Ring.Length];
            if(gw>=9 || (mask&(1<<gw))==0)continue;
            var balance=shortBalances[gw];
            var s=states[gw];
            if(balance==null || balance.Cut!=cut || balance.Publication!=s.BSRPublished ||
                balance.Probe.Start!=s.BSRSample || s.Estimate()<=0)continue;
            shortMask|=1<<gw;
            if(shortGateway>=0 && balance.Publication>=shortPublic)continue;
            shortGateway=gw; shortPublic=balance.Publication; currentProbe=balance.Probe;
            shortSample=currentProbe.Start; shortBytes=s.Estimate();
        }
        if(continuousMode=="combined" && shortGateway>=0 && !(decisionWindow && (mask & (~511))!=0))
            best=shortGateway;
        if(cut==counterCut && order==counterOrder) {
            Require(best==shortGateway && best!=alternative && alternative==counterAlternative &&
                    (mask&(1<<alternative))!=0,"counterfactual differs from registered alternative");
            best=alternative; decisionForced=true; ++overrideCount;
        }
    }
    void RecordContinuousGrant(Grant g,long cut,long start) {
        bool bare=g.Gw<9 && (g.SrMask&(1<<g.Gw))!=0 && g.Target==1028;
        long empty=-1,release=-1;
        if(bare) {
            empty=states[g.Gw].LastEmpty; release=LastLargeRelease(g.Gw,start);
            if(empty>=release && empty>=0 && empty<cut)
                g.ShortProbe=new PressProbe{Cut=cut,Start=start,Serial=g.Serial,LastEmpty=empty,LargeRelease=release};
        }
        if(g.Gw<9)shortBalances[g.Gw]=null;
        actions.WriteLine(String.Join(",",new long[]{cut,g.Order,g.Gw,alternative,decisionReference,
            shortGateway,shortMask,g.CandidateMask,g.Pos,g.Width,g.First,g.ServiceCapacity,g.Published,alternativePublic,
            shortSample,shortPublic,shortBytes,alternativeLower,alternativeUpper,alternativePending,alternativeDue,
            decisionWindow?1:0,decisionWindow && dualAdmitted && decidedWave==plannedRelease?1:0,decisionForced?1:0,
            currentProbe==null?-1:currentProbe.LastEmpty,currentProbe==null?-1:currentProbe.LargeRelease,
            currentProbe==null?-1:currentProbe.Serial,currentProbe==null?-1:currentProbe.Cut,
            bare?1:0,g.ShortProbe==null?0:1,empty,release}));
    }
}
