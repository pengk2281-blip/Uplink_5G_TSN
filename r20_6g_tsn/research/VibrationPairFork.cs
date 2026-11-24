using System;
using System.IO;
using System.Collections.Generic;
using System.Security.Cryptography;

partial class InfeedOverlapReplay {
    string pairMode;
    long pairTarget, pairCurrentWave=-1, pairFirstChoice=-1;
    int pairProtect, pairBaseline;
    bool pairConcentrate;
    readonly Dictionary<long,int> pairScript = new Dictionary<long,int>();
    int pairScriptUsed;
    StreamWriter pairGrants, pairPublic, pairPrefixes;
    MemoryStream pairStream;
    BinaryWriter pairWriter;

    void OpenPair(string cfg,string output) {
        string[] settings=File.ReadAllLines(Path.Combine(cfg,"pair.cfg"));
        pairMode=settings[0]; pairTarget=long.Parse(settings[1]);
        pairProtect=int.Parse(settings[2]); pairConcentrate=settings[3]=="1";
        for(int i=4;i<settings.Length;i++) {
            long[] r=Array.ConvertAll(settings[i].Split(','),long.Parse);
            pairScript.Add(r[0]*2+r[1],(int)r[2]);
        }
        pairGrants=new StreamWriter(Path.Combine(output,"pair_grants.csv"));
        pairPublic=new StreamWriter(Path.Combine(output,"pair_public.csv"));
        pairPrefixes=new StreamWriter(Path.Combine(output,"pair_prefix.csv"));
        pairGrants.WriteLine("release_ns,cut_ns,order,pos,gateway,original_choice,width,target_ip,capacity_ip,mask,published_ns,scripted");
        pairPublic.WriteLine("release_ns,cut_ns,order,gateway,mask,estimate,sr_public_ns,bsr_public_ns,bsr_upper_ip,last_empty_sample_ns,last_issue_ns,last_service_public_ns,service_since_release_ip,inflight_from_release_ip,confirmed_wave_ip,full_capacity_ip,public_mcs,baseline_choice,chosen");
        pairPrefixes.WriteLine("release_ns,prefix_sha256");
        pairStream=new MemoryStream();
        pairWriter=new BinaryWriter(pairStream);
    }

    bool InPairLog(long cut) {
        return pairCurrentWave>0 && cut>=pairCurrentWave && cut<pairCurrentWave+MonitorDeadline
            && (pairMode=="reference" || pairCurrentWave==pairTarget);
    }

    void BeforePairPlan(long cut) {
        if(cut>=sourceEnd) return;
        long release=(cut/ContractPeriod(0))*ContractPeriod(0);
        if(release==pairCurrentWave) {
            if(InPairLog(cut) && cut==release+2*Period) LogPublic(cut,-1,PublicMask(),-1,-1);
            return;
        }
        pairCurrentWave=release;
        if(release==0) return;
        Require(cut==release,"collision release skipped by source clock");
        // A collision checkpoint chains the previous digest and the binary records
        // for every physical grant since that checkpoint, before planning this batch.
        pairWriter.Flush();
        byte[] digest;
        pairStream.Position=0;
        using(var sha=SHA256.Create()) digest=sha.ComputeHash(pairStream);
        if(InPairLog(cut)) {
            pairPrefixes.WriteLine(release+","+BitConverter.ToString(digest).Replace("-","").ToLowerInvariant());
            LogPublic(cut,-1,PublicMask(),-1,-1);
        }
        pairStream.SetLength(0);pairStream.Position=0;
        pairWriter.Write(digest);
    }

    int PublicMask() {
        int mask=0;
        for(int gw=0;gw<17;gw++) if(states[gw].Estimate()!=0) mask|=1<<gw;
        return mask;
    }

    void LogPublic(long cut,int order,int mask,int baseline,int chosen) {
        for(int gw=0;gw<17;gw++) {
            var s=states[gw];
            Require(s.SRPublished<cut && s.BSRPublished<cut,"non-causal request snapshot");
            long last=-1,decoded=0,pending=0;
            if(gw<14 && credit[gw].Release==pairCurrentWave) {
                last=credit[gw].LastPublic;decoded=credit[gw].Decoded;
                Require(last<cut,"non-causal decoded service snapshot");
            }
            foreach(var tx in waiting)
                if(tx.Gw==gw && tx.Start>=pairCurrentWave) pending+=tx.Cap;
            pairPublic.WriteLine(String.Join(",",new long[]{pairCurrentWave,cut,order,gw,mask,s.Estimate(),
                s.SRPublished,s.BSRPublished,s.Upper,s.LastEmpty,s.LastIssue,last,decoded,pending,
                gw<2?confirmedWaveIp[gw]:0,RadioCaps(gw)[106],mcsTrace[rowOffset+gw],baseline,chosen}));
        }
    }

    int PairWaveChoice(int mask,int inherited,int preferred,GlobalWork a,GlobalWork b) {
        bool can0=(mask&1)!=0 && a.FeedbackNeed>0, can1=(mask&2)!=0 && b.FeedbackNeed>0;
        if(!can0 && !can1) return inherited;
        if(!can0) return 1;
        if(!can1) return 0;
        if(pairConcentrate) return preferred;
        // With same-frame delayed BSR, share starts between both gateways.
        if(monitorBookings[0]!=monitorBookings[1]) return monitorBookings[0]<monitorBookings[1]?0:1;
        return preferred;
    }

    void ApplyPairChoice(int mask,int anchor,long cut,int order,GlobalWork a,GlobalWork b,ref int best) {
        if(!InPairLog(cut)) return;
        pairBaseline=best;
        if(pairMode!="reference") {
            int wave=PairWaveChoice(mask,best,(int)((pairCurrentWave/ContractPeriod(0))%2),a,b);
            int priority=0;
            if(pairMode=="protected" || pairMode=="offline") {
                priority=mask & (~511);
                if(priority==0 && cut<pairCurrentWave+ShortStateDeadline)
                    priority=mask & pairProtect & (~shortServedMask);
            }
            best=priority!=0?FirstInRing(priority,anchor):wave;
            int scripted;
            if(pairScript.TryGetValue((cut-pairCurrentWave)/1000000*2+order,out scripted)) {
                Require((mask&(1<<scripted))!=0,"offline action requested an ineligible gateway");
                best=scripted;pairScriptUsed++;
            }
        }
        if(pairFirstChoice!=pairCurrentWave) {
            pairFirstChoice=pairCurrentWave;
            LogPublic(cut,order,mask,pairBaseline,best);
        }
    }

    void PairIssued(Grant g,long cut) {
        pairWriter.Write(cut);pairWriter.Write(g.Order);pairWriter.Write(g.Pos);
        pairWriter.Write(g.Gw);pairWriter.Write(g.First);pairWriter.Write(g.Width);
        pairWriter.Write(g.PublicRecord.Cap);
        if(!InPairLog(cut)) return;
        long lastCut=((pairCurrentWave+MonitorDeadline-Early-2*Slot-1)/Period)*Period;
        int old=cut<=lastCut?pairBaseline:g.Gw;
        int scripted=pairScript.ContainsKey((cut-pairCurrentWave)/1000000*2+g.Order)?1:0;
        pairGrants.WriteLine(String.Join(",",new long[]{pairCurrentWave,cut,g.Order,g.Pos,g.Gw,old,
            g.Width,g.Target,g.PublicRecord.Cap,g.CandidateMask,g.Published,scripted}));
    }

    void ClosePair() {
        Require(pairScriptUsed==pairScript.Count,"a prescribed offline authorization did not occur");
        pairWriter.Dispose();pairStream.Dispose();
        pairGrants.Dispose();pairPublic.Dispose();pairPrefixes.Dispose();
    }
}
