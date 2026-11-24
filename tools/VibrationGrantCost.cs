using System;
using System.IO;

partial class InfeedOverlapReplay {
    sealed class Area {
        public long Grants, Empty, Gross, EmptyArea, Excess, Minimum, Payload;
    }
    // Evidence available at issue: bare SR vs BSR, prior grant awaiting its result,
    // recognized short request, periodic width floor, gateway role (press/car/feeder).
    const int EvidenceGroups = 64 * 17;
    readonly Area[,] areas = new Area[4,EvidenceGroups];
    BinaryWriter widthLedger;

    void OpenArea(string box) {
        for(int p=0;p<4;p++) for(int i=0;i<EvidenceGroups;i++)areas[p,i]=new Area();
        widthLedger = new BinaryWriter(new BufferedStream(
            File.Create(Path.Combine(box,"widths.bin")),1<<20));
    }

    int PublicWidthFacts(int gw,int estimate,int floor,long cut) {
        int flags=estimate<0?1:0;
        foreach(var tx in waiting) {
            Require(tx.Public>=cut,"published transmission still in pending view");
            if(tx.Gw==gw)flags|=2;
        }
        if((choiceShortMask&(1<<gw))!=0)flags|=4;
        if(floor>0)flags|=8;
        if(grants.Count>0 && grants[0].Gw==gw)flags|=16;
        var state=states[gw];
        if(state.BSRSample>=0 && state.Upper>0) {
            int i=Array.BinarySearch(limits,state.Upper);
            int lower=i<0 ? limits[limits.Length-1]+1 : (i>0 ? limits[i-1]+1 : 0);
            if((long)lower>state.Cum-state.BSRCum)flags|=32;
        }
        return flags;
    }

    int NeededWidth(int gw,int used,int width) {
        if(used==0)return 0;
        var table=RadioCaps(gw);
        int lo=1, hi=width;
        while(lo<hi) {
            int m=(lo+hi)/2;
            if(table[m]>=used)hi=m;else lo=m+1;
        }
        Require(table[lo]>=used && (lo==1 || table[lo-1]<used),
                "minimum width incompatible with slot capacity");
        return lo;
    }

    void RecordArea(long cut,Grant g) {
        Require(g.ServiceCapacity==RadioCaps(g.Gw)[g.Width] &&
                g.Used>=0 && g.Used<=g.ServiceCapacity,"radio at issue and service differs");
        int need=NeededWidth(g.Gw,g.Used,g.Width);
        var a=areas[IntervalPeriod(cut),g.WidthFacts+g.Gw*64];
        a.Grants++; a.Gross+=12L*g.Width; a.Payload+=g.Used;
        if(g.Used==0){a.Empty++;a.EmptyArea+=12L*g.Width;}
        else {a.Excess+=12L*(g.Width-need);a.Minimum+=12L*need;}
        widthLedger.Write((int)(cut/Period));widthLedger.Write((byte)g.Order);
        widthLedger.Write((byte)g.Gw);widthLedger.Write((byte)g.Pos);
        widthLedger.Write((byte)g.WidthFacts);widthLedger.Write(mcsTrace[rowOffset+g.Gw]);
        widthLedger.Write((byte)g.Width);widthLedger.Write((byte)need);
        widthLedger.Write(checked((ushort)g.Used));widthLedger.Write(checked((ushort)g.ServiceCapacity));
    }

    void CloseArea(string box) {
        widthLedger.Dispose();
        using(var w=new StreamWriter(Path.Combine(box,"grant_area.csv"))) {
            w.WriteLine("phase,gateway,role,bare_SR,pending_prior_grant,recognized_short,positive_periodic_floor,same_batch_prior_grant,positive_bsr_lower_after_bookings,grants,empty_grants,PUSCH_PRB_symbols_granted,empty_area,nonempty_excess_area,nonempty_minimum_area,used_IP_B");
            string[] roles={"press","vehicle","feeder"};
            for(int p=0;p<4;p++){
                long sum=0,ng=0,emptyCount=0,bytes=0;
                for(int i=0;i<EvidenceGroups;i++){
                    var a=areas[p,i];int flags=i%64, gw=i/64;
                    if(a.Grants==0)continue;
                    Require(a.EmptyArea+a.Excess+a.Minimum==a.Gross,"area decomposition");
                    sum+=a.Gross;ng+=a.Grants;emptyCount+=a.Empty;bytes+=a.Payload;
                    w.WriteLine(String.Join(",",new object[]{intervalPhaseName[p],gw,roles[gw<9?0:(gw<14?1:2)],flags&1,
                        (flags>>1)&1,(flags>>2)&1,(flags>>3)&1,(flags>>4)&1,(flags>>5)&1,a.Grants,a.Empty,a.Gross,
                        a.EmptyArea,a.Excess,a.Minimum,a.Payload}));
                }
                var v=intervalPhase[p];
                Require(sum==v.Symbols && ng==v.Grants && emptyCount==v.Empty && bytes==v.Bytes,"phase area ledger mismatch");
            }
        }
    }
}
