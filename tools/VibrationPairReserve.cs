using System;
using System.IO;

partial class InfeedOverlapReplay {
    StreamWriter reserveGrants, reserveParts;
    long reserveCount, reserveShortTotal;

    void OpenPairReserve(string box) {
        reserveGrants=new StreamWriter(Path.Combine(box,"reserve_grants.csv"));
        reserveGrants.WriteLine("cut_ns,order,gw,pos,first_prb,mask,short_mask,mcs,sr_sample,sr_public,sr_serial,bsr_sample,bsr_public,bsr_upper,bsr_lower,booked_since_bsr,issued,last_empty,last_issue,since,wave,pending,pending_count,bsr_floor,fresh_sr,original_target,target2056,width2056,cap2056,width1028,cap1028,width0,cap0,used,short,wave_sent,stat");
        reserveParts=new StreamWriter(Path.Combine(box,"reserve_short_parts.csv"));
        reserveParts.WriteLine("cut_ns,order,gw,id,flow,born_ns,due_ns,sent_before,offset,bytes");
    }

    // Zero means omit this site from the current menu. A fresh unserved SR
    // still obtains its inherited original target when the fit returns zero.
    int ShadowReserveWidth(WaveFit f,int originalTarget,int[] link,int margin) {
        int fit=Math.Max(f.BsrFloor,f.Wave+margin-f.Pending);
        if(fit==0 && !f.FreshRequest)return 0;
        int target=fit==0 ? originalTarget : Math.Min(fit,originalTarget);
        int width=1;
        while(width<link.Length-1 && link[width]<target)++width;
        return width;
    }

    void ObservePairReserve(long cut,Grant g,int estimate,int[] link) {
        WaveFit f;
        if(!PublicWaveFit(g.Gw,cut,estimate,out f))return;
        var state=states[g.Gw];
        int original=Math.Max(estimate,g.Floor);
        int half=ShadowReserveWidth(f,original,link,1028);
        int zero=ShadowReserveWidth(f,original,link,0);
        int actual=ShadowReserveWidth(f,original,link,TwinStatusBytes);
        Require(actual==g.Width,"published sizing does not match the frozen grant");
        long rel=WaveRelease(cut);
        int pendingCount=0;
        foreach(var tx in waiting)if(tx.Gw==g.Gw && tx.Start>=rel)++pendingCount;
        int i=Array.BinarySearch(limits,state.Upper);
        int lower=i<0 ? limits[limits.Length-1]+1 : limits[i-1]+1;
        g.ReserveRow=new long[]{cut,g.Order,g.Gw,g.Pos,g.First,g.CandidateMask,choiceShortMask,
            mcsTrace[rowOffset+g.Gw],state.SRSample,state.SRPublished,state.SRSerial,state.BSRSample,
            state.BSRPublished,state.Upper,lower,state.Cum-state.BSRCum,state.Issued,state.LastEmpty,
            state.LastIssue,state.Since,f.Wave,f.Pending,pendingCount,f.BsrFloor,f.FreshRequest?1:0,
            original,g.Target,g.Width,link[g.Width],half,half==0?0:link[half],zero,zero==0?0:link[zero],
            0,0,0,0};
        ++reserveCount;
    }

    void RecordReservePart(long cut,Grant g,Msg m,int offset,int bytes) {
        if(g.ReserveRow==null)return;
        reserveParts.WriteLine(String.Join(",",new long[]{cut,g.Order,g.Gw,m.Id,m.Code,m.Born,
            m.Born+m.F.Ttl,m.Sent,offset,bytes}));
        reserveShortTotal+=bytes;
    }

    long sumReserveShort;
    void FinishReserveGrant(Grant g) {
        if(g.ReserveRow==null)return;
        var row=g.ReserveRow;
        row[33]=g.Used;row[34]=g.ShortIp;row[35]=g.PublicRecord.WaveIp;row[36]=g.MiddleIp;
        Require(row[34]+row[35]+row[36]==row[33],"reserve payload partition");
        reserveGrants.WriteLine(String.Join(",",row));
        sumReserveShort+=g.ShortIp;
    }

    void ClosePairReserve() {
        reserveParts.Dispose();reserveGrants.Dispose();
        long logged=0;
        foreach(var p in grantPolicyPhases)logged+=p.FitApplicable;
        Require(logged==reserveCount && sumReserveShort==reserveShortTotal,"reserve audit coverage");
    }
}
