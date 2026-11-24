using System;
using System.IO;

partial class InfeedOverlapReplay {
    const long WaveInterval = 1000000000L;
    const int WaveIp = 25000 + 17 * 28;
    int firstWaveFlow;
    bool debtArm, addWaves;
    long[] confirmedWaveIp = new long[2];
    int[][] instrumentedCaps = new int[29][];
    long comparisons, differentRanks, chosenAgainstLink, reportCount;

    void OpenWaves(string config, string arm) {
        firstWaveFlow = int.Parse(File.ReadAllText(Path.Combine(config,"first_wave_flow")));
        addWaves = arm != "vehicle_first";
        debtArm = arm == "wave_debt";
        for(int mcs=0;mcs<29;mcs++) {
            instrumentedCaps[mcs] = Array.ConvertAll(capacities[mcs], n=>Math.Max(0,n-5));
        }
    }
    int OutstandingWave(int gw,long cut) {
        long lastRelease = Math.Min(cut,sourceEnd-1)/WaveInterval;
        long outstanding = (lastRelease+1)*WaveIp-confirmedWaveIp[gw];
        // No new feedback within a batch. Never credit an unconfirmed booking as delivery.
        foreach(var tx in waiting) if(tx.Gw==gw) outstanding-=tx.Cap;
        return (int)Math.Max(0,outstanding);
    }
    void ChooseWave(int mask,long cut,ref int best) {
        if(!addWaves || best>1 || (mask&3)!=3) return;
        int a=OutstandingWave(0,cut), b=OutstandingWave(1,cut);
        if(a<=0 || b<=0) return;
        int link=best;
        int rate0=RadioCaps(0)[106], rate1=RadioCaps(1)[106];
        if(rate0!=rate1) link=rate0>rate1?0:1;
        int history=a==b ? link : (a>b?0:1);
        comparisons++;
        if(link!=history) differentRanks++;
        best=debtArm?history:link;
        if(best!=link) chosenAgainstLink++;
    }
    void WriteWaveStats(string outdir) {
        File.WriteAllText(Path.Combine(outdir,"wave_stats.csv"),
            "comparisons,different_ranks,chosen_against_link,positive_extra_reports,reported_wave_IP_0,reported_wave_IP_1\n"+
            String.Join(",",new long[]{comparisons,differentRanks,chosenAgainstLink,reportCount,
                                      confirmedWaveIp[0],confirmedWaveIp[1]})+"\n");
    }
}
