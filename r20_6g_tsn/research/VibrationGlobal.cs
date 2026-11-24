using System;
using System.IO;

partial class InfeedOverlapReplay {
    const int NominalMonitorCapacity = 9716;
    const long MonitorDeadline = 100000000;
    const long ShortStateDeadline = 50000000;
    string globalPolicy;
    StreamWriter globalChoices;
    long plannedRelease = -1;
    int shortServedMask;
    readonly int[] monitorBookings = new int[2];

    void SetGlobalPolicy(string arm, string outdir) {
        Require(arm=="wave_link" || arm=="global_calendar" || arm=="global_feedback","unknown global arm");
        globalPolicy=arm;
        globalChoices=new StreamWriter(Path.Combine(outdir,"global_choices.csv"));
        globalChoices.WriteLine("cut_ns,release_ns,order,mask,inherited,calendar,feedback,chosen,priority_group,slots_left,"+
            "booked_0,booked_1,calendar_need_0,calendar_need_1,feedback_need_0,feedback_need_1,"+
            "decoded_0,decoded_1,wave_left_0,wave_left_1,pending_0,pending_1,last_public_0,last_public_1");
    }

    struct GlobalWork {
        public long Decoded, LastPublic;
        public int WaveLeft, Pending, CalendarNeed, FeedbackNeed;
    }

    GlobalWork EstimateGlobalWork(int gw,long release,long cut) {
        var w=new GlobalWork {LastPublic=-1};
        var c=credit[gw];
        if(c.Release==release) {
            w.Decoded=c.Decoded;
            w.LastPublic=c.LastPublic;
            Require(w.LastPublic<cut,"lookahead in service feedback");
        }
        long scheduledWaveEnd=(1+release/WaveInterval)*WaveIp;
        long unconfirmedWaves=scheduledWaveEnd-confirmedWaveIp[gw];
        Require(unconfirmedWaves>=0,"confirmed future wave bytes");
        // This gateway's waveform stream is FIFO; current-wave progress begins
        // only after all earlier waveform bytes have been confirmed.
        w.WaveLeft=(int)Math.Min(WaveIp,unconfirmedWaves);
        foreach(var tx in waiting) {
            if(tx.Gw==gw && tx.Start>=release) {
                Require(tx.Public>=cut,"stale in-flight booking");
                w.Pending+=tx.Cap;
            }
        }
        int nominalTotal=ContractSize(gw)+WaveIp;
        w.CalendarNeed=Math.Max(0,CeilDiv(nominalTotal,NominalMonitorCapacity)-monitorBookings[gw]);
        long unserved=w.WaveLeft;
        if(w.WaveLeft==WaveIp)
            unserved=Math.Max(unserved,nominalTotal-w.Decoded);
        w.FeedbackNeed=CeilDiv((int)Math.Max(0,unserved-w.Pending),NominalMonitorCapacity);
        return w;
    }

    static int FirstInRing(int mask,int anchor) {
        for(int i=0;i<Ring.Length;i++) {
            int gw=Ring[(anchor+i)%Ring.Length];
            if((mask&(1<<gw))!=0) return gw;
        }
        return -1;
    }

    static int MonitorPick(int mask,int need0,int need1,int slots,int preferred,int inherited) {
        bool can0=(mask&1)!=0 && need0>0;
        bool can1=(mask&2)!=0 && need1>0;
        if(!can0 && !can1) return inherited;
        if(!can0) return 1;
        if(!can1) return 0;
        if(need0+need1>slots && need0!=need1) return need0<need1?0:1;
        return preferred;
    }

    void ChooseGlobal(int mask,int anchor,long cut,int order,ref int best) {
        if(globalPolicy=="wave_link") {
            ChooseWave(mask,cut,ref best);
            return;
        }
        if(cut>=sourceEnd) return;
        long cycle=ContractPeriod(0);
        long release=CurrentRelease(0,cut);
        if(release<0) return;
        long due=release+MonitorDeadline;
        // At source-aligned millisecond deadlines both grant positions share
        // the same last usable batch. Count potential starts, before unrelated demand.
        long lastCut=((due-Early-2*Slot-1)/Period)*Period;
        if(cut>lastCut) return;
        if(plannedRelease!=release) {
            plannedRelease=release;
            shortServedMask=0;
            Array.Clear(monitorBookings,0,monitorBookings.Length);
        }
        int slots=checked((int)((lastCut-cut)/Period)*2+2-order);
        var w0=EstimateGlobalWork(0,release,cut);
        var w1=EstimateGlobalWork(1,release,cut);
        int inherited=best, priorityGroup=0;
        int priorityMask=mask&(~511);
        if(priorityMask!=0) priorityGroup=1; // Five vehicles and three infeed gateways
        else if(cut<release+ShortStateDeadline) {
            priorityMask=mask&508&(~shortServedMask); // Other press gateways, IDs 2..8
            if(priorityMask!=0) priorityGroup=2;
        }
        int calendar,feedback;
        if(priorityMask!=0) {
            calendar=feedback=FirstInRing(priorityMask,anchor);
        } else {
            int preferred=(int)((release/cycle)%2);
            calendar=MonitorPick(mask,w0.CalendarNeed,w1.CalendarNeed,slots,preferred,inherited);
            feedback=MonitorPick(mask,w0.FeedbackNeed,w1.FeedbackNeed,slots,preferred,inherited);
        }
        best=globalPolicy=="global_calendar"?calendar:feedback;
        Require(best>=0 && (mask&(1<<best))!=0,"global grant without public request");
        globalChoices.WriteLine(String.Join(",",new long[]{cut,release,order,mask,inherited,calendar,feedback,
            best,priorityGroup,slots,monitorBookings[0],monitorBookings[1],w0.CalendarNeed,w1.CalendarNeed,
            w0.FeedbackNeed,w1.FeedbackNeed,w0.Decoded,w1.Decoded,w0.WaveLeft,w1.WaveLeft,
            w0.Pending,w1.Pending,w0.LastPublic,w1.LastPublic}));
        if(best<2) monitorBookings[best]++;
        if(best>=2 && best<9) shortServedMask|=1<<best;
    }

    void CloseGlobal() {
        globalChoices.Dispose();
    }
}
