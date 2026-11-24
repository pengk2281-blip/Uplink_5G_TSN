using System;
using System.IO;

partial class InfeedOverlapReplay {
    sealed class DeferRecord {
        public long Cut, ReportStart, OldBsr;
        public int Target;
        public bool Scored;
    }
    readonly DeferRecord[] deferred = new DeferRecord[9];
    int deferredMask;
    StreamWriter waitChoices, nextBalances;
    string intervention;
    long interventionCut;
    int interventionOrder, interventionGw, interventionCount;

    void OpenPendingFeedback(string config,string box) {
        string[] f=File.ReadAllText(Path.Combine(config,"pending.cfg")).Trim().Split(',');
        intervention=f[0];
        Require(intervention=="continuous" || intervention=="send" || intervention=="wait" ||
                intervention=="old_narrow" || intervention=="old_wide","unknown feedback intervention");
        if(intervention!="continuous") {
            interventionCut=long.Parse(f[1]); interventionOrder=int.Parse(f[2]); interventionGw=int.Parse(f[3]);
        }
        waitChoices=new StreamWriter(Path.Combine(box,"wait_choices.csv"));
        waitChoices.WriteLine("cut,order,gw,mask,lower_B,target_B,lower_width,target_width,prior_start,prior_public,bsr_public,since,last_empty,short,reason,waited");
        nextBalances=new StreamWriter(Path.Combine(box,"next_balances.csv"));
        nextBalances.WriteLine("origin,cut,order,gw,prior_start,old_bsr,new_bsr,outcome,old_target,new_target,old_width,new_width,issued_width");
    }

    static int BytesWidth(int[] link,int bytes) {
        int lo=1, hi=link.Length-1;
        while(lo<hi) {
            int mid=(lo+hi)/2;
            if(link[mid]>=bytes)hi=mid;else lo=mid+1;
        }
        return lo;
    }
    bool Intervene(string name,long cut,int order,int gw) {
        if(intervention!=name || interventionCut!=cut || interventionOrder!=order || interventionGw!=gw)return false;
        Require(++interventionCount==1,"duplicate same-prefix intervention");
        return true;
    }
    int WaitingTarget(int gw,long cut,int estimate) {
        int original=Math.Max(estimate,EstimateFloor(gw,cut));
        WaveFit fit;
        return PublicWaveFit(gw,cut,estimate,out fit) && fit.Requested>0 ?
            Math.Min(original,fit.Requested) : original;
    }
    long StatUpper(int gw,long release) {
        if(states[gw].LastEmpty>=release)return 0;
        var c=credit[gw];
        return c.Release==release ? c.Upper : ContractSize(gw);
    }
    // Room after skipping the current batch. No delivery credit for a pending grant.
    bool RoomAfterWaiting(int chosen,long cut,long due,bool strict) {
        long slots=Math.Max(0,(due-cut-Early-4*Slot-(strict?1:0))/Period);
        long waveDue=WaveRelease(cut)+MonitorDeadline;
        long statRelease=CurrentRelease(chosen,cut), statDue=statRelease+ContractTtl(chosen);
        int needAll=VehicleReserve(cut,due);
        for(int gw=0;gw<9;gw++) {
            long bytes=gw<2 && waveDue<=due ? OfferedWave(cut)-confirmedWaveIp[gw] : 0;
            if(statRelease>=0 && cut<statDue && statDue<=due)bytes+=StatUpper(gw,statRelease);
            int need=CeilDiv(checked((int)bytes),RadioCaps(gw)[106]);
            if(gw==chosen && need>slots)return false;
            needAll+=need;
        }
        return needAll<=2*slots;
    }
    string WaitReason(int gw,long cut,bool shortKnown) {
        var s=states[gw];
        long nextEnd=cut+Period+Early+4*Slot;
        if((s.Since>=0 && nextEnd>s.Since+50000000L) ||
           (shortKnown && (s.LastEmpty<0 || nextEnd>s.LastEmpty+50000000L)))return "short_deadline";
        if(gw<2 && OfferedWave(cut)>confirmedWaveIp[gw] &&
           !RoomAfterWaiting(gw,cut,WaveRelease(cut)+MonitorDeadline,true))return "wave_deadline";
        long release=CurrentRelease(gw,cut);
        if(release>=0 && cut<release+ContractTtl(gw) && StatUpper(gw,release)>0 &&
           !RoomAfterWaiting(gw,cut,release+ContractTtl(gw),false))return "stat_deadline";
        return "room";
    }
    bool ConsiderPending(int gw,long cut,int order,int mask) {
        if(gw>=9 || (grants.Count!=0 && grants[0].Gw==gw))return false;
        var s=states[gw];
        int estimate=s.Estimate();
        if(estimate<=0)return false;
        Transmission prior=null;
        foreach(var tx in waiting)if(tx.Gw==gw && tx.Start<cut && tx.Public>=cut &&
                tx.Public<cut+Period && (prior==null || tx.Start>prior.Start))prior=tx;
        if(prior==null)return false;
        Require(s.BSRPublished>=0 && s.BSRPublished<cut,"non-public balance");
        int lower=PositiveBsrFloor(s);
        if(lower<=0)return false;
        int target=WaitingTarget(gw,cut,estimate);
        int[] link=RadioCaps(gw);
        int lowerWidth=BytesWidth(link,lower), width=BytesWidth(link,target);
        Require(lowerWidth<=width,"inverted public width interval");
        bool shortKnown=(choiceShortMask&(1<<gw))!=0;
        string reason=lowerWidth==width ? "same_width" : WaitReason(gw,cut,shortKnown);
        bool wait=reason=="room";
        if(Intervene("send",cut,order,gw)){Require(wait,"send fork has no wait");wait=false;}
        if(Intervene("wait",cut,order,gw)){Require(!wait && reason!="same_width","wait fork lacks a deadline");wait=true;}
        waitChoices.WriteLine(String.Join(",",new object[]{cut,order,gw,mask,lower,target,lowerWidth,width,prior.Start,
            prior.Public,s.BSRPublished,s.Since,s.LastEmpty,shortKnown?1:0,reason,wait?1:0}));
        if(!wait)return false;
        Require(deferred[gw]==null,"outstanding hold was overwritten");
        deferred[gw]=new DeferRecord{Cut=cut,Target=target,OldBsr=s.BSRPublished,ReportStart=prior.Start};
        deferredMask |= 1<<gw;
        return true;
    }
    bool SameContracts(int gw,long earlier,long now) {
        long release=CurrentRelease(gw,earlier);
        if(release!=CurrentRelease(gw,now) ||
           (earlier<release+ContractTtl(gw))!=(now<release+ContractTtl(gw)))return false;
        if(gw>=2)return true;
        long wave=WaveRelease(earlier);
        return wave==WaveRelease(now) && (earlier<wave+MonitorDeadline)==(now<wave+MonitorDeadline);
    }
    void ScoreBalance(int gw,long cut,int order,int[] link,ref int target,ref int width) {
        if(gw>=9)return;
        var d=deferred[gw];
        if(d==null || d.Cut==cut || d.Scored)return;
        Require(d.Cut+Period==cut,"feedback shadow crossed more than one batch");
        var s=states[gw];
        bool fresh=s.BSRPublished>d.OldBsr && s.BSRSample>=d.ReportStart;
        string outcome=!fresh ? "no_new_balance" : !SameContracts(gw,d.Cut,cut) ? "calendar_boundary" : "matched";
        int oldWidth=BytesWidth(link,d.Target), newWidth=width, newTarget=target;
        if(outcome=="matched" && oldWidth!=width &&
                Intervene(width<oldWidth?"old_narrow":"old_wide",cut,order,gw)) {
            target=d.Target;width=oldWidth;
        }
        nextBalances.WriteLine(String.Join(",",new object[]{d.Cut,cut,order,gw,d.ReportStart,d.OldBsr,s.BSRPublished,
            outcome,d.Target,newTarget,oldWidth,newWidth,width}));
        d.Scored=true;
    }
    void FinishWaitBatch(long cut) {
        for(int gw=0;gw<9;gw++) {
            var d=deferred[gw];
            if(d==null || d.Cut==cut)continue;
            Require(d.Cut+Period==cut,"unsettled deferral");
            if(!d.Scored) {
                var s=states[gw];
                string reason=s.Estimate()==0?"no_public_demand":"not_selected";
                nextBalances.WriteLine(String.Join(",",new object[]{d.Cut,cut,-1,gw,d.ReportStart,d.OldBsr,
                    s.BSRPublished,reason,d.Target,-1,-1,-1,-1}));
            }
            deferred[gw]=null;
        }
    }
    void ClosePendingFeedback() {
        waitChoices.Dispose();nextBalances.Dispose();
        Require(intervention=="continuous" || interventionCount==1,"same-prefix intervention not reached");
        foreach(var d in deferred)Require(d==null,"last wait not settled");
    }
}
