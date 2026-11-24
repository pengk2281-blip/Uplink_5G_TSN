using System;
using System.IO;

partial class InfeedOverlapReplay {
    // Bytes on the IP side of the existing segmented bearer. The short reserve
    // budgets one usual two-destination report, not a bound on future arrivals.
    const int TwinStatusBytes = 2 * 1028;
    sealed class GrantPolicyPhase {
        public long ProtectedBareOrOther, FitApplicable, Scored, Shrunk, SavedArea;
        public long Filtered, NoReplacement, FreshRequestKept;
        public bool[] Witnessed=new bool[3];
    }
    readonly GrantPolicyPhase[] grantPolicyPhases={
        new GrantPolicyPhase(),new GrantPolicyPhase(),new GrantPolicyPhase(),new GrantPolicyPhase()
    };
    bool publicWaveFit;
    StreamWriter grantPolicyWitness;
    struct WaveFit {
        public int Wave, Pending, BsrFloor, Requested;
        public bool FreshRequest;
    }

    void OpenGrantCostPolicy(string config,string box) {
        string arm=File.ReadAllText(Path.Combine(config,"cost.cfg")).Trim();
        Require(arm=="public_fit" || arm=="observe","unknown public-fit policy");
        publicWaveFit=arm=="public_fit";
        grantPolicyWitness=new StreamWriter(Path.Combine(box,"grant_policy_witness.csv"));
        grantPolicyWitness.WriteLine("phase,action,cut_ns,order,gateway,estimate_B,confirmed_residual_wave_B,pending_B,bsr_after_bookings_lower_B,pair_reserve_B,fit_B,last_empty_sample_ns,bsr_public_ns,sr_public_ns,latest_sr_unserved,old_target_B,new_target_B,old_width_PRB,new_width_PRB");
    }

    // A positive BSR is a size interval at its sample time. Subtract the
    // capacities booked since that sample once; booked bytes are not delivery.
    int PositiveBsrFloor(PublicUE state) {
        int index=Array.BinarySearch(limits,state.Upper);
        if(index<0) {
            Require(state.Upper==limits[limits.Length-1]+1,"unknown overflow BSR");
            index=limits.Length;
        }
        Require(index>0 && state.Cum>=state.BSRCum,"invalid public positive BSR");
        long lower=(long)limits[index-1]+1-(state.Cum-state.BSRCum);
        return (int)Math.Max(0,lower);
    }

    bool PublicWaveFit(int gw,long cut,int estimate,out WaveFit f) {
        f=new WaveFit();
        if(!publicWaveFit || gw>=2 || estimate<=0)return false;
        var s=states[gw];
        long statistic=CurrentRelease(gw,cut), waveRelease=WaveRelease(cut);
        if(statistic<0 || s.LastEmpty<statistic)return false;
        long left=OfferedWave(cut)-confirmedWaveIp[gw];
        if(left<=0 || left>=WaveIp)return false;
        Require(s.BSRPublished>=0 && s.BSRPublished<cut && s.LastEmpty<cut,
                "sizing used an unpublished buffer report");
        f.Wave=(int)left;
        foreach(var tx in waiting)if(tx.Gw==gw && tx.Start>=waveRelease) {
            Require(tx.Public>=cut,"retired commitment in sizing state");
            f.Pending+=tx.Cap;
        }
        f.BsrFloor=PositiveBsrFloor(s);
        f.Requested=Math.Max(f.BsrFloor,Math.Max(0,f.Wave+TwinStatusBytes-f.Pending));
        f.FreshRequest=s.SRSample>s.BSRSample && s.SRSerial==s.Issued;
        Require(!f.FreshRequest || (s.SRPublished>=0 && s.SRPublished<cut),
                "sizing used an unpublished positive request");
        return true;
    }

    void WitnessSizing(string action,int slot,long cut,int order,int gw,int estimate,WaveFit f,
                       int oldTarget,int newTarget,int oldWidth,int newWidth) {
        int phase=IntervalPeriod(cut);
        var p=grantPolicyPhases[phase];
        if(p.Witnessed[slot])return;
        p.Witnessed[slot]=true;
        var s=states[gw];
        grantPolicyWitness.WriteLine(String.Join(",",new object[]{intervalPhaseName[phase],action,cut,order,
            gw,estimate,f.Wave,f.Pending,f.BsrFloor,TwinStatusBytes,f.Requested,s.LastEmpty,
            s.BSRPublished,s.SRPublished,f.FreshRequest?1:0,oldTarget,newTarget,oldWidth,newWidth}));
    }

    bool WaitForCoveredWave(int gw,long cut,int order,int estimate) {
        WaveFit f;
        if(!PublicWaveFit(gw,cut,estimate,out f) || f.Requested>0)return false;
        Require(f.Pending>0,"cannot wait without an outstanding grant");
        var p=grantPolicyPhases[IntervalPeriod(cut)];
        if(f.FreshRequest) {
            ++p.FreshRequestKept;
            WitnessSizing("fresh_sr_kept",2,cut,order,gw,estimate,f,-1,-1,-1,-1);
            return false;
        }
        ++p.Filtered;
        WitnessSizing("wait",0,cut,order,gw,estimate,f,-1,0,-1,0);
        return true;
    }

    void FitPublicWave(int gw,long cut,int order,int estimate,int[] link,ref int target,ref int width) {
        if(!publicWaveFit)return;
        var p=grantPolicyPhases[IntervalPeriod(cut)];
        WaveFit f;
        if(!PublicWaveFit(gw,cut,estimate,out f)) {++p.ProtectedBareOrOther;return;}
        ++p.FitApplicable;
        if(f.Requested==0) {
            Require(f.FreshRequest,"unprotected zero-size demand escaped candidate filter");
            return;
        }
        ++p.Scored;
        int oldTarget=target, oldWidth=width;
        target=Math.Min(oldTarget,f.Requested);
        while(width>1 && link[width-1]>=target)--width;
        Require(width<=oldWidth && (width==1 || link[width-1]<target),
                "sizing failed to select minimum legal grant width");
        if(width==oldWidth)return;
        ++p.Shrunk; p.SavedArea+=12L*(oldWidth-width);
        WitnessSizing("narrow",1,cut,order,gw,estimate,f,oldTarget,target,oldWidth,width);
    }

    void CloseGrantCostPolicy(string box) {
        grantPolicyWitness.Dispose();
        using(var w=new StreamWriter(Path.Combine(box,"grant_policy_phases.csv"))) {
            w.WriteLine("phase,selected_other_or_bare,selected_fit_applicable,selected_positive_target,shrunk_grants,local_area_removed_PRB_symbols,filtered_gateway_menu_entries,empty_menus_after_filtering,fresh_sr_zero_target_entries_kept");
            for(int i=0;i<grantPolicyPhases.Length;i++) {
                var p=grantPolicyPhases[i];
                w.WriteLine(String.Join(",",new object[]{intervalPhaseName[i],p.ProtectedBareOrOther,
                    p.FitApplicable,p.Scored,p.Shrunk,p.SavedArea,p.Filtered,p.NoReplacement,p.FreshRequestKept}));
            }
        }
    }
}
