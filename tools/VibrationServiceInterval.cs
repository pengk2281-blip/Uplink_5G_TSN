using System;
using System.IO;

partial class InfeedOverlapReplay {
    const long IntervalNormalStart = 500000000L, IntervalValidationStart = 44341000000000L;
    sealed class IntervalPhase {
        public long Calls, Comparable, Nontrivial, Proposed, Applied, Grants, Empty, Symbols, Bytes, Feedback5B, Requests;
        public bool RecordedWitness;
    }
    readonly IntervalPhase[] intervalPhase = {
        new IntervalPhase(), new IntervalPhase(), new IntervalPhase(), new IntervalPhase()
    };
    readonly string[] intervalPhaseName = {"startup","discovery","validation","drain"};
    bool applyInterval;
    BinaryWriter intervalMenus;
    StreamWriter intervalWitness;

    void OpenInterval(string config,string box) {
        string arm = File.ReadAllText(Path.Combine(config,"interval.cfg")).Trim();
        Require(arm=="oldest" || arm=="calendar","unknown interval arm");
        Require(packingArm=="new_calendar","service interval requires the original calendar");
        applyInterval = arm=="oldest";
        intervalMenus = new BinaryWriter(new BufferedStream(File.Create(Path.Combine(box,"interval_menus.bin"))));
        intervalWitness = new StreamWriter(Path.Combine(box,"first_interval_choice.csv"));
        intervalWitness.WriteLine("phase,cut_ns,first_gateway,original,proposal,applied,candidate,recognized_short,pending,last_issue_start_ns");
    }

    int IntervalPeriod(long cut) {
        if(cut<IntervalNormalStart)return 0;
        if(cut<IntervalValidationStart)return 1;
        return cut<sourceEnd ? 2 : 3;
    }

    void IntervalChoice(int mask,long cut,int order,ref int best) {
        if(order!=1 || best>=9)return;
        int stage=IntervalPeriod(cut);
        var stats=intervalPhase[stage];
        ++stats.Calls;
        Require(grants.Count==1 && grants[0].Order==0,"inherited two-grant calendar changed");
        int incumbent=best, first=grants[0].Gw;
        int pool=(mask & 511) & ~(1<<first);
        if(pool==0)return;
        ++stats.Comparable;
        // The reference PackingChoice populated choiceShortMask for this decision.
        int shorts=pool & choiceShortMask, pending=0;
        foreach(var tx in waiting) {
            Require(tx.Public>=cut,"retired grant in interval view");
            pending |= 1<<tx.Gw;
        }
        pending &= pool;
        int candidates=shorts!=0 ? shorts : pool;
        int unbooked=candidates & ~pending;
        if(unbooked!=0)candidates=unbooked;
        long oldest=long.MaxValue;
        int ties=0, proposed=-1;
        for(int gw=0;gw<9;gw++) {
            if((candidates & (1<<gw))==0)continue;
            var state=states[gw];
            long signal=state.Estimate()<0 ? state.SRPublished : state.BSRPublished;
            Require(signal>=0 && signal<cut && state.Estimate()!=0,"nonpublic candidate in interval view");
            long last=state.LastIssue;
            if(last<oldest){oldest=last;ties=0;proposed=gw;}
            if(last==oldest)ties |= 1<<gw;
        }
        if((ties & (1<<incumbent))!=0)proposed=incumbent;
        Require(proposed>=0 && proposed!=first && (pool & (1<<proposed))!=0,"illegal interval choice");
        if(pool!=(1<<incumbent)) {
            ++stats.Nontrivial;
            // Log all nontrivial public menus, even when the winner equals the calendar.
            intervalMenus.Write(cut);
            intervalMenus.Write((short)first);
            intervalMenus.Write((short)incumbent);
            intervalMenus.Write((short)pool);
            intervalMenus.Write((short)shorts);
            intervalMenus.Write((short)pending);
            intervalMenus.Write((short)ties);
            intervalMenus.Write((short)proposed);
        }
        if(proposed==incumbent)return;
        ++stats.Proposed;
        if(!stats.RecordedWitness) {
            for(int gw=0;gw<9;gw++) if((pool & (1<<gw))!=0) {
                intervalWitness.WriteLine(String.Join(",",new object[]{intervalPhaseName[stage],cut,first,
                    incumbent,proposed,applyInterval?1:0,gw,(shorts>>gw)&1,(pending>>gw)&1,states[gw].LastIssue}));
            }
            stats.RecordedWitness=true;
        }
        if(applyInterval){best=proposed;++stats.Applied;}
    }

    void RecordIntervalGrant(long cut,Grant g) {
        var p=intervalPhase[IntervalPeriod(cut)];
        ++p.Grants;
        if(g.Used==0)++p.Empty;
        if(g.Gw<2 && g.Used>0)p.Feedback5B+=5;
        p.Symbols+=12L*g.Width;
        p.Bytes+=g.Used;
    }

    void CloseInterval(string box) {
        intervalMenus.Dispose();intervalWitness.Dispose();
        long[] boundaries={0,IntervalNormalStart,IntervalValidationStart,sourceEnd,horizon};
        long ng=0,em=0,sym=0,bytes=0,extra=0,sr=0;
        using(var w=new StreamWriter(Path.Combine(box,"interval_phases.csv"))) {
            w.WriteLine("phase,second_calendar_press,eligible_pools,choice_positions,proposals,applied,grants,empty_grants,positive_SR,PUSCH_PRB_symbols_granted,used_IP_B,CCE_charged,BSR_B_in_TB,extra_feedback_bytes,srs_PRB_symbols,PUCCH_SR_PRB_symbols_reserved,PUSCH_PRB_symbols_available,CCE_available");
            for(int i=0;i<4;i++) {
                var p=intervalPhase[i];
                long ticks=(boundaries[i+1]+Period-1)/Period-(boundaries[i]+Period-1)/Period;
                w.WriteLine(String.Join(",",new object[]{intervalPhaseName[i],p.Calls,p.Comparable,p.Nontrivial,
                    p.Proposed,p.Applied,p.Grants,p.Empty,p.Requests,p.Symbols,p.Bytes,p.Grants*4,
                    2*(p.Grants-p.Empty),p.Feedback5B,ticks*36,ticks*34,ticks*2*106*12,ticks*8}));
                ng+=p.Grants;em+=p.Empty;sym+=p.Symbols;bytes+=p.Bytes;extra+=p.Feedback5B;sr+=p.Requests;
            }
        }
        Require(ng==nGrants && em==empty && sym==symbols && bytes==usedBytes &&
                extra==5*reportCount && sr==positives,"interval ledgers do not equal full-run counters");
    }
}
