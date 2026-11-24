using System;
using System.IO;

partial class InfeedOverlapReplay {
    string packingArm;
    bool packWaveFirst, packingNewPolicy, overrideHere;
    long packForkCut=-1;
    int packForkOrder, packForkGw, packOverrides;
    StreamWriter packingDecisions, packingGrants;
    readonly long[] bookedWave = new long[2];
    readonly long[] bookedStat = new long[9], decodedNonWave = new long[9];
    long bookingPeriod=-1, decodedPeriod=-1;

    void OpenPacking(string config,string output) {
        var lines=File.ReadAllLines(Path.Combine(config,"packing.cfg"));
        packingArm=lines[0].Trim();
        packWaveFirst=packingArm!="old_calendar";
        packingNewPolicy=packingArm=="new_calendar" || packingArm=="new_history";
        Require(packingNewPolicy || packingArm=="old_calendar" || packingArm=="newpack_oldcalendar","packing arm");
        if(lines.Length>1 && lines[1].Trim().Length!=0) {
            var f=Array.ConvertAll(lines[1].Split(','),long.Parse);
            Require(f.Length==3 && packingArm=="new_history","invalid decision fork");
            packForkCut=f[0]; packForkOrder=(int)f[1]; packForkGw=(int)f[2];
        }
        packingDecisions=new StreamWriter(Path.Combine(output,"packing_choices.csv"));
        packingDecisions.WriteLine("cut_ns,order,mask,calendar,history,chosen,forced,short_gateway,short_public_ns,short_origin_ns,calendar_stat,history_stat,calendar_stat_need,history_stat_need,calendar_stat_mask,history_stat_mask,slots,car_reserve,calendar_total,history_total,calendar_press_first,history_press_first,history_lower,history_upper,history_pending,stat_last_public_ns,short_sample_ns,short_mask");
        packingGrants=new StreamWriter(Path.Combine(output,"packing_grants.csv"));
        packingGrants.WriteLine("cut_ns,order,chosen,pos,first_prb,width,capacity_ip,used_ip,mask,public_ns,forced,short_ip,wave_ip,stat_ip");
    }
    void ClosePacking() {
        packingGrants.Dispose(); packingDecisions.Dispose();
        Require(packForkCut<0 || packOverrides==1,"packing fork not reached once");
    }
    long WaveRelease(long cut) {return Math.Min(cut,sourceEnd-1)/WaveInterval*WaveInterval;}
    long OfferedWave(long cut) {return (WaveRelease(cut)/WaveInterval+1)*WaveIp;}

    void AccountDecodedNonWave(Transmission tx,long cut) {
        if(tx.Gw>=9)return;
        long release=CurrentRelease(0,cut);
        if(tx.Start<release || tx.Start>=release+ContractTtl(0))return;
        Require(tx.Public<cut && tx.Used>=tx.WaveIp,"invalid public non-wave service");
        if(decodedPeriod!=release) {Array.Clear(decodedNonWave,0,9);decodedPeriod=release;}
        // The paid wave counter can be removed from total decoded bytes. All other
        // bytes include short reports, and can only bound the statistical service.
        decodedNonWave[tx.Gw]+=tx.Used-tx.WaveIp;
    }
    void AccountBooking(Grant g,long cut) {
        g.PackingForced=overrideHere;
        if(!packingNewPolicy || g.Gw>=9)return;
        long release=CurrentRelease(0,cut);
        if(bookingPeriod!=release) {Array.Clear(bookedStat,0,9);bookingPeriod=release;}
        int gw=g.Gw;long capacity=g.ServiceCapacity;
        if((choiceShortMask&(1<<gw))!=0)return;
        if(gw<2) {
            long toWave=Math.Min(capacity,Math.Max(0,OfferedWave(cut)-bookedWave[gw]));
            bookedWave[gw]+=toWave; capacity-=toWave;
        }
        if(cut<release+ContractTtl(gw))
            bookedStat[gw]=Math.Min(ContractSize(gw),bookedStat[gw]+capacity);
    }
    void WritePackedGrant(Grant g,long cut) {
        Require(g.ShortIp+g.MiddleIp+g.PublicRecord.WaveIp==g.Used,"class-byte ledger");
        packingGrants.WriteLine(String.Join(",",new long[]{cut,g.Order,g.Gw,g.Pos,g.First,g.Width,
            g.ServiceCapacity,g.Used,g.CandidateMask,g.Published,g.PackingForced?1:0,g.ShortIp,g.PublicRecord.WaveIp,g.MiddleIp}));
    }
    struct PlanView {
        public int Chosen,Stat,Wave,StatNeed,WaveNeed,StatMask,Total,Lower,Upper,Pending;
        public bool StatFirst;
        public long LastPublic;
    }
    int choiceShortMask;
    int PublicShort(int mask,int anchor,long cut,out long pub,out long origin,out long sample) {
        int chosen=-1; choiceShortMask=0;pub=origin=sample=-1;
        for(int k=0;k<Ring.Length;k++) {
            int gw=Ring[(anchor+k)%Ring.Length];
            if(gw>=9 || (mask&(1<<gw))==0)continue;
            var s=states[gw]; bool bare=s.Estimate()<0;
            long signal=bare?s.SRPublished:s.BSRPublished;
            long when=bare?s.SRSample:s.BSRSample;
            long lastLarge=CurrentRelease(gw,cut);
            if(gw<2)lastLarge=Math.Max(lastLarge,WaveRelease(cut));
            if(s.LastEmpty<0 || s.LastEmpty<lastLarge || when<=s.LastEmpty)continue;
            Require(signal>=0 && signal<cut,"unpublished short signal");
            choiceShortMask|=1<<gw;
            if(chosen>=0 && origin<=s.Since)continue;
            chosen=gw;pub=signal;origin=s.Since;sample=when;
        }
        return chosen;
    }
    int VehicleReserve(long cut,long due) {
        int count=0;
        for(int gw=9;gw<14;gw++) {
            long release=CurrentRelease(gw,cut);
            long ttl=ContractTtl(gw), period=ContractPeriod(gw);
            if(release>=0 && release+ttl<=due && states[gw].LastIssue<release)count++;
            long first=release<0?vehiclePhase:release+period;
            long latest=Math.Min(sourceEnd-1,due-ttl);
            if(first<=latest)count+=(int)((latest-first)/period+1);
        }
        return count;
    }
    PlanView RankPacking(bool history,int mask,int anchor,int inherited,int shortGw,long cut,
                         long release,int slots,int carReserve,bool waveTimely) {
        var p=new PlanView{Stat=-1,Wave=-1,LastPublic=-1,Lower=-1,Upper=-1,Pending=-1};
        bool activeStat=slots>0;
        for(int k=0;k<Ring.Length;k++) {
            int gw=Ring[(anchor+k)%Ring.Length];
            if(gw>=9 || (choiceShortMask&(1<<gw))!=0)continue;
            long wave=gw<2?OfferedWave(cut)-(history?confirmedWaveIp[gw]:bookedWave[gw]):0;
            long lower=0,upper=0,lastPublic=-1;
            int pending=0,wavePending=0;
            if(activeStat) {
                long size=ContractSize(gw);
                if(history) {
                    var c=credit[gw];
                    upper=c.Release==release?c.Upper:size;
                    long nonWave=decodedPeriod==release?decodedNonWave[gw]:0;
                    lower=Math.Min(upper,Math.Max(0,size-nonWave));
                    lastPublic=c.Release==release?c.LastPublic:-1;
                    Require(lastPublic<cut,"unpublished press feedback");
                } else lower=upper=Math.Max(0,size-(bookingPeriod==release?bookedStat[gw]:0));
            }
            if(history)foreach(var tx in waiting)if(tx.Gw==gw) {
                Require(tx.Public>=cut,"stale in-flight grant");
                if(tx.Start>=release)pending+=tx.Cap;
                if(gw<2 && tx.Start>=WaveRelease(cut))wavePending+=tx.Cap;
            }
            long waveReserved=Math.Min(wave,wavePending);
            long waveLeft=wave-waveReserved;
            // During the stat window its release coincides with the current wave.
            long statPending=Math.Max(0,pending-waveReserved);
            long statLeft=Math.Max(0,lower-statPending);
            int rate=RadioCaps(gw)[106];
            int statNeed=CeilDiv((int)statLeft,rate), waveNeed=CeilDiv((int)waveLeft,rate);
            if(activeStat)p.Total+=CeilDiv((int)(waveLeft+statLeft),rate);
            if((mask&(1<<gw))==0)continue;
            if(waveTimely && waveNeed>p.WaveNeed) {p.Wave=gw;p.WaveNeed=waveNeed;}
            if(activeStat && waveLeft==0 && statNeed>0) {
                p.StatMask|=1<<gw;
                if(statNeed>p.StatNeed) {
                    p.Stat=gw;p.StatNeed=statNeed;p.Lower=(int)lower;p.Upper=(int)upper;
                    p.Pending=pending;p.LastPublic=lastPublic;
                }
            }
        }
        int urgent=mask&~511;
        if(urgent!=0)p.Chosen=FirstInRing(urgent,anchor);
        else if(shortGw>=0) {
            p.StatFirst=p.Stat>=0 && p.Total+carReserve>slots-1;
            p.Chosen=p.StatFirst?p.Stat:shortGw;
        } else if(p.Wave>=0)p.Chosen=p.Wave;
        else if(p.Stat>=0)p.Chosen=p.Stat;
        else p.Chosen=inherited;
        return p;
    }
    void PackingChoice(int mask,int anchor,long cut,int order,ref int best) {
        overrideHere=false;
        if(!packingNewPolicy){ChooseGlobal(mask,anchor,cut,order,ref best);return;}
        long pub,origin,sample;
        int shortGw=PublicShort(mask,anchor,cut,out pub,out origin,out sample);
        long release=CurrentRelease(0,cut),due=release+ContractTtl(0);
        long lastCut=(due-Early-2*Slot-1)/Period*Period;
        int slots=cut<=lastCut?(int)((lastCut-cut)/Period)*2+2-order:0;
        long waveDue=WaveRelease(cut)+MonitorDeadline;
        bool waveTimely=cut+Early+2*Slot<waveDue;
        if(slots==0 && !waveTimely && shortGw<0)return;
        int carReserve=slots>0?VehicleReserve(cut,due):0;
        var calendarPlan=RankPacking(false,mask,anchor,best,shortGw,cut,release,slots,carReserve,waveTimely);
        var historyPlan=RankPacking(true,mask,anchor,best,shortGw,cut,release,slots,carReserve,waveTimely);
        best=packingArm=="new_history"?historyPlan.Chosen:calendarPlan.Chosen;
        if(packForkCut==cut && packForkOrder==order) {
            Require(packForkGw!=best && (mask&(1<<packForkGw))!=0,"unavailable or identical fork");
            best=packForkGw;overrideHere=true;++packOverrides;
        }
        if((shortGw>=0 && (historyPlan.Stat>=0 || calendarPlan.Stat>=0)) ||
            historyPlan.Chosen!=calendarPlan.Chosen || overrideHere) {
            packingDecisions.WriteLine(String.Join(",",new long[]{cut,order,mask,calendarPlan.Chosen,
                historyPlan.Chosen,best,overrideHere?1:0,shortGw,pub,origin,calendarPlan.Stat,historyPlan.Stat,
                calendarPlan.StatNeed,historyPlan.StatNeed,calendarPlan.StatMask,historyPlan.StatMask,
                slots,carReserve,calendarPlan.Total,historyPlan.Total,calendarPlan.StatFirst?1:0,
                historyPlan.StatFirst?1:0,historyPlan.Lower,historyPlan.Upper,historyPlan.Pending,historyPlan.LastPublic,
                sample,choiceShortMask}));
        }
    }
}
