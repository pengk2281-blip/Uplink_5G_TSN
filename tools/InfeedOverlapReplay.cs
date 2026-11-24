// Streaming counterpart of the archived 17-UE wide/fit execution. Time is integer ns.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;

partial class InfeedOverlapReplay {
    partial void OpenContinuationAudit(string policy, string output);
    partial void CloseContinuationAudit();
    partial void CompareContinuation(int menu, int anchor, long cut, int order, ref int best);
    partial void EndContinuationBatch(long cut);
    const long Period = 5000000, Slot = 500000, Early = 4000000;
    static readonly int[] Ring = { 0,14,1,2,3,15,4,5,6,16,7,8,9,10,11,12,13 };
    class Flow {
        public int Gw, Size, Ip;
        public long Ttl, Count, Timely, OpenTimely, Carry, CarryTimely, LateStreak, MaxStreak, MaxDelay, MinSlack=long.MaxValue;
        public bool Periodic;
    }
    class Msg {
        public long Id, Born, FirstCut=-1, FinalCut, LastStart, SRSample=-1, End=-1, OpenEnd=-1;
        public int Code, Index, SentInPacket, Sent;
        public Flow F;
    }
    class Packet {
        public Msg M; public int Index, Wire; public long Ready; public bool Last;
    }
    class Grant {
        public bool VehicleProbe;
        public int Order, Pos, Gw, Width, First, Used, CandidateMask, SrMask, Target, Floor;
        public long Serial, Cum, Published, Sample;
    }
    class Notice {
        public bool FromVehicleProbe;
        public int Gw, Bin; public long Public, Sample, Serial, Cum; public bool BSR;
        public static int Order(Notice a, Notice b) {
            int c=a.Public.CompareTo(b.Public); if(c!=0) return c;
            c=a.Sample.CompareTo(b.Sample); if(c!=0) return c;
            c=a.Gw.CompareTo(b.Gw); return c!=0 ? c : b.BSR.CompareTo(a.BSR);
        }
    }
    class Booking { public long Start; public int Cap; }
    class PublicUE {
        public bool LastBsrFromVehicleProbe;
        public long Issued, Cum, BSRCum, SRSample=-1, BSRSample=-1, SRPublished=-1, BSRPublished=-1, SRSerial, LastIssue=-1, Since=-1, LastEmpty=-1;
        public int Upper;
        public Queue<Booking> History=new Queue<Booking>(); public long HistoryCap;
        public int Estimate() {
            long rest=Upper-(Cum-BSRCum);
            if(rest>0) return (int)rest;
            return SRSample>BSRSample && SRSerial==Issued ? -1 : 0; // -1 = bare positive SR
        }
        void Update(long now) { if(Estimate()==0) Since=-1; else if(Since<0) Since=now; }
        public void Observe(Notice n, int[] limits) {
            if(n.BSR && n.Sample>BSRSample) {
                LastBsrFromVehicleProbe=n.FromVehicleProbe;
                BSRCum=n.Cum; BSRSample=n.Sample; BSRPublished=n.Public;
                Upper=n.Bin==limits.Length ? limits[limits.Length-1]+1 : limits[n.Bin];
            } else if(!n.BSR && n.Sample>SRSample) {
                SRSample=n.Sample; SRPublished=n.Public; SRSerial=n.Serial;
            }
            Update(n.Public);
            if(n.BSR && n.Bin==0)LastEmpty=Math.Max(LastEmpty,n.Sample);
        }
        public void Issue(long start, int cap, bool track) {
            ++Issued; Cum+=cap; LastIssue=start;
            if(track) {History.Enqueue(new Booking{Start=start,Cap=cap}); HistoryCap+=cap;}
            Update(start);
        }
        public int Floor(long cut, long release, long ttl, int size) {
            while(History.Count!=0 && History.Peek().Start<release) HistoryCap-=History.Dequeue().Cap;
            return cut<release+ttl ? (int)Math.Max(0,size-HistoryCap) : 0;
        }
    }
    class Port {
        readonly bool open; readonly Queue<Packet>[] fifo={new Queue<Packet>(),new Queue<Packet>()};
        readonly Action<Msg> finish; long free;
        public Port(bool isOpen, Action<Msg> callback) {open=isOpen;finish=callback;}
        public void Add(Packet p){fifo[p.M.F.Periodic?1:0].Enqueue(p);}
        long Start(int cls,Packet p) {
            long t=Math.Max(free,p.Ready);
            if(open || cls==0) return t;
            // Periodic is open for 4.99ms, starting at phase + exclusive ten-microsecond interval.
            long phase=(t-510000)%Period; if(phase<0) phase+=Period;
            return phase+(long)p.Wire*8<=Period-10000 ? t : t+Period-phase;
        }
        public void FlushBefore(long time) {
            while(fifo[0].Count!=0 || fifo[1].Count!=0) {
                long a=fifo[0].Count==0 ? long.MaxValue : Start(0,fifo[0].Peek());
                long b=fifo[1].Count==0 ? long.MaxValue : Start(1,fifo[1].Peek());
                long t=Math.Min(a,b); if(t>=time) return;
                var p=fifo[a<=b ? 0 : 1].Dequeue(); free=t+p.Wire*8L;
                if(p.Last) {
                    if(open) p.M.OpenEnd=free-96; else p.M.End=free-96;
                    if(p.M.End>=0 && p.M.OpenEnd>=0) finish(p.M);
                }
            }
        }
    }
    int[] cap,limits;
    long sourceEnd,horizon,vehiclePhase,pressPhase;
    bool allReceipts,allGrants,progress;
    long forcedCut=-1,forcedOrder=-1,forcedGateway=-1,forcedCount;
    Flow[] flows;
    PublicUE[] states = Enumerable.Range(0,17).Select(i=>new PublicUE()).ToArray();
    Queue<Msg>[,] queues=new Queue<Msg>[17,2]; long[] queued=new long[17]; long totalQueued;
    long inputCount, inputBytes, finishCount, finishedBytes, nGrants, usedBytes, symbols, empty, positives, actualBatch;
    BinaryReader input; Msg next; long lastBorn=long.MinValue,lastId;
    Dictionary<long,int[]> calendar=new Dictionary<long,int[]>(); readonly int[] noBackground={0,0};
    HashSet<long> targets=new HashSet<long>();
    List<long[]> windows=new List<long[]>(); int currentWindow;
    List<Notice> feedback=new List<Notice>(); List<Grant> grants=new List<Grant>(2);
    List<Packet> released=new List<Packet>(); Port gatedPort,openPort;
    StreamWriter receipts,journal;
    static int[] Ints(string s){return Array.ConvertAll(s.Split(','),int.Parse);}
    static void Require(bool ok,string reason){if(!ok) throw new InvalidDataException(reason);}
    static long Aligned(long t,long first,long period){return first+((t-first)/period)*period;}
    void ReadNext() {
        if(input.BaseStream.Position==input.BaseStream.Length){next=null;return;}
        long id=input.ReadInt64(), born=input.ReadInt64(); int flow=input.ReadInt32();
        Require(born>=lastBorn && (born!=lastBorn || id>lastId),"input order");
        lastBorn=born; lastId=id;
        if(born>=sourceEnd){next=null;return;}
        next=new Msg{Id=id,Born=born,Code=flow,F=flows[flow]}; ++inputCount; inputBytes+=next.F.Ip;
    }
    void Release(long time) {
        while(next!=null && next.Born<=time) {
            var m=next; queues[m.F.Gw,m.F.Periodic?1:0].Enqueue(m); queued[m.F.Gw]+=m.F.Ip; totalQueued+=m.F.Ip;
            ReadNext();
        }
    }
    void Finish(Msg m) {
        ++finishCount; finishedBytes+=m.F.Ip;
        Flow f=m.F; long due=m.Born+f.Ttl; bool timely=m.End<=due;
        if(m.Born<0){++f.Carry;if(timely)++f.CarryTimely;}
        else {
            ++f.Count;if(timely) ++f.Timely;if(m.OpenEnd<=due) ++f.OpenTimely;
            f.LateStreak=timely?0:f.LateStreak+1;f.MaxStreak=Math.Max(f.MaxStreak,f.LateStreak);
            f.MaxDelay=Math.Max(f.MaxDelay,m.End-m.Born);f.MinSlack=Math.Min(f.MinSlack,due-m.End);
        }
        if(allReceipts || !timely || targets.Contains(m.Id)) {
            long sample=m.SRSample, pub=sample<0?-1:sample+Slot;
            receipts.WriteLine(String.Join(",",new long[]{m.Id,m.Code,f.Gw,m.Born,due,m.FirstCut,m.FinalCut,
                m.LastStart,m.LastStart+Slot,m.LastStart+2*Slot,m.End,m.OpenEnd,sample,pub,pub<0?-1:pub+Period}));
        }
    }
    int EstimateFloor(int gw,long cut) {
        if(gw>=14)return 0;
        bool press=gw<9; long phase=press?pressPhase:vehiclePhase;
        long last=Math.Min(cut,sourceEnd-1); if(last<phase)return 0;
        long release=Aligned(last,phase,press?60000000000L:100000000L);
        return states[gw].Floor(cut,release,press?500000000L:100000000L,press?101904:278);
    }
    struct Contract {
        public long Release, Due, Future, Period, Ttl;
        public int Size, Outstanding;
    }
    readonly Contract[] contracts=new Contract[14];
    readonly int[] rankBuffer=new int[17];
    readonly long[] rankTimes=new long[17];
    readonly int[] remainingByDeadline=new int[14];
    int ProgressChoice(int eligibleMask,int anchor,long cut,long batch,int order) {
        int count=0,old=0,fresh=-1;
        // Preserve the baseline's circular tie order when several waits coincide.
        for(int i=0;i<Ring.Length;i++) {
            int gw=Ring[(anchor+i)%Ring.Length]; if((eligibleMask&(1<<gw))==0)continue;
            var s=states[gw];long t=Math.Max(s.Since,s.LastIssue);
            int j=count;while(j>0 && rankTimes[j-1]>t){rankTimes[j]=rankTimes[j-1];rankBuffer[j]=rankBuffer[j-1];--j;}
            rankTimes[j]=t;rankBuffer[j]=gw;++count;
        }
        Require(count>0,"empty progress menu");
        for(int gw=0;gw<14;gw++) {
            bool press=gw<9;long first=press?pressPhase:vehiclePhase;
            Contract c=new Contract{Release=-1, Due=-1, Period=press?60000000000L:100000000L,
                Ttl=press?500000000L:100000000L, Size=press?101904:278, Future=first};
            long last=Math.Min(sourceEnd-1,cut);
            if(last>=first) {
                c.Release=Aligned(last,first,c.Period);c.Due=c.Release+c.Ttl;c.Future=c.Release+c.Period;
                if(c.Due>cut)c.Outstanding=states[gw].Floor(cut,c.Release,c.Ttl,c.Size);
            }
            contracts[gw]=c;
        }
        for(int i=0;i<count;i++){
            int gw=rankBuffer[i];
            if(gw>=14){if(fresh<0)fresh=gw;continue;}
            Contract c=contracts[gw];var s=states[gw];
            if(c.Outstanding>0)remainingByDeadline[old++]=gw;
            bool newRequest=s.Estimate()<0 && (c.Due<0 || (s.LastEmpty>=0 && c.Release<=s.LastEmpty && s.LastEmpty<s.SRSample));
            Require(!(newRequest && c.Outstanding>0),"ambiguous progress labels");
            if(fresh<0 && newRequest)fresh=gw;
        }
        if(old==0)return rankBuffer[0];
        long recent=Math.Min(batch,20), available=2*(recent==0?1:recent);
        if(calendar.Count>0)for(long b=batch-recent;b<batch;b++) {
            int[] ext;if(calendar.TryGetValue(b,out ext))available-=(ext[0]>0?1:0)+(ext[1]>0?1:0);
        }
        // At most two distinct deadlines (synchronous press reports and vehicle statuses).
        long previous=long.MinValue;
        while(true){
            long due=long.MaxValue; int earliest=-1;
            for(int i=0;i<old;i++){
                int gw=remainingByDeadline[i];long d=contracts[gw].Due;
                if(d>previous && d<due)due=d;
                if(earliest<0 || d<contracts[earliest].Due)earliest=gw;
            }
            if(due==long.MaxValue)break;
            int peak=cap[cap.Length-1];long required=0;
            foreach(var c in contracts){
                if(c.Due>=0 && c.Due<=due)required+=(c.Outstanding+peak-1)/peak;
                long latest=Math.Min(due-c.Ttl,sourceEnd-1);
                if(c.Future<=latest)required+=(1+(latest-c.Future)/c.Period)*((c.Size+peak-1)/peak);
            }
            long future=Math.Max(0,(due-cut-Early-2*Slot-1)/Period);
            if(required>1-order+future*available/Math.Max(1,recent))return earliest;
            previous=due;
        }
        return fresh>=0?fresh:rankBuffer[0];
    }
    void Plan(long b,long cut,int[] bg) {
        int used0=bg[0], used1=bg[1]; grants.Clear();
        for(int order=(used0>0?1:0)+(used1>0?1:0);order<2;order++) {
            int anchor=Array.IndexOf(Ring,(int)((2*b+order)%14)), best=-1,mask=0,srm=0;
            long wait=long.MaxValue;
            for(int i=0;i<Ring.Length;i++){
                int gw=Ring[(anchor+i)%Ring.Length]; var s=states[gw]; int estimate=s.Estimate();
                if(estimate==0)continue;
                mask|=1<<gw;if(estimate<0)srm|=1<<gw;
                long p=Math.Max(s.Since,s.LastIssue); if(p<wait){best=gw;wait=p;}
            }
            if(best<0)break;
            if(progress)best=ProgressChoice(mask,anchor,cut,b,order);
            CompareContinuation(mask,anchor,cut,order,ref best);
            if(cut==forcedCut && order==forcedOrder){
                Require((mask&(1<<(int)forcedGateway))!=0,"forced gateway not publicly eligible");
                best=(int)forcedGateway;++forcedCount;
            }
            var state=states[best];int est=state.Estimate(), floor=EstimateFloor(best,cut);
            int target=Math.Max(floor,est<0 ? (best<9?1028:best<14?278:136) : est);
            int n=1;while(n<cap.Length-1 && cap[n]<target)++n;
            bool canEarly=used0+n<=106 && (grants.Count==0 || grants[0].Pos!=0 || grants[0].Gw!=best);
            int pos=canEarly?0:1, first=canEarly?used0:used1;
            Require(first+n<=106 && (grants.Count==0 || grants[0].Pos!=pos || grants[0].Gw!=best),"shared frequency/DCI invalid");
            if(canEarly)used0+=n;else used1+=n;
            long start=cut+Early+pos*Slot;
            var g=new Grant{Order=order,Pos=pos,Gw=best,Width=n,First=first,CandidateMask=mask,SrMask=srm,
                Published=est<0?state.SRPublished:state.BSRPublished,Sample=est<0?state.SRSample:state.BSRSample,
                Target=target,Floor=floor,VehicleProbe=best>=9 && best<14 && est<0 && target==278};
            Require(g.Published<cut && g.Published>=0,"grant has non-public demand");
            state.Issue(start,cap[n],best<14);g.Serial=state.Issued;g.Cum=state.Cum;grants.Add(g);
        }
        EndContinuationBatch(cut);
    }
    void Serve(Grant g,long start,long cut) {
        int budget=cap[g.Width], remaining=budget;
        for(int cls=0;cls<2;cls++) {
            var queue=queues[g.Gw,cls];
            while(queue.Count>0 && remaining>0) {
                var m=queue.Peek();
                int payload=Math.Min(1472,m.F.Size-m.Index*1472);
                int segment=payload+28, n=Math.Min(segment-m.SentInPacket,remaining);
                m.SentInPacket+=n;m.Sent+=n; remaining-=n;
                if(m.FirstCut<0)m.FirstCut=cut;
                if(m.SentInPacket==segment) {
                    bool last=m.Sent==m.F.Ip;
                    released.Add(new Packet{M=m,Index=m.Index,Wire=Math.Max(84,payload+70),Ready=start+2*Slot,Last=last});
                    ++m.Index;m.SentInPacket=0;
                    if(last){queue.Dequeue();m.LastStart=start;m.FinalCut=cut;}
                }
            }
        }
        int used=budget-remaining;g.Used=used;
        ++nGrants;symbols+=12L*g.Width;usedBytes+=used;queued[g.Gw]-=used;totalQueued-=used;
        if(used==0){++empty;return;}
        int bin=0;while(bin<limits.Length && queued[g.Gw]>limits[bin])++bin;
        feedback.Add(new Notice{Gw=g.Gw,Bin=bin,Public=start+2*Slot,Sample=start,BSR=true,Serial=g.Serial,Cum=g.Cum,
                                FromVehicleProbe=g.VehicleProbe});
    }
    void Run(string config,string box) {
        string[] lines=File.ReadAllLines(Path.Combine(config,"settings")); string path=lines[0];
        long[] timing=Array.ConvertAll(lines[1].Split(','),long.Parse);
        sourceEnd=timing[0];horizon=timing[1];vehiclePhase=timing[2];pressPhase=timing[3];
        allReceipts=lines[2]=="1";allGrants=lines[3]=="1";cap=Ints(lines[4]);limits=Ints(lines[5]);
        progress=lines[6]=="progress";
        OpenContinuationAudit(lines[6],box);
        if(lines[7].Length>0){long[] forced=Array.ConvertAll(lines[7].Split(','),long.Parse);
            forcedCut=forced[0];forcedOrder=forced[1];forcedGateway=forced[2];}
        flows=File.ReadAllLines(Path.Combine(config,"flows")).Select(line=>{
            long[] c=Array.ConvertAll(line.Split(','),long.Parse);
            return new Flow{Gw=(int)c[0],Size=(int)c[1],Ip=(int)c[2],Ttl=c[3],Periodic=c[4]!=0};}).ToArray();
        foreach(string line in File.ReadLines(Path.Combine(config,"calendar"))){
            int[] f=Ints(line);calendar.Add(f[0],new int[]{f[1],f[2]});}
        foreach(string line in File.ReadLines(Path.Combine(config,"targets"))) targets.Add(long.Parse(line));
        foreach(string line in File.ReadLines(Path.Combine(config,"windows"))) windows.Add(Array.ConvertAll(line.Split(','),long.Parse));
        for(int gw=0;gw<17;gw++)for(int c=0;c<2;c++)queues[gw,c]=new Queue<Msg>();
        gatedPort=new Port(false,Finish);openPort=new Port(true,Finish);
        using(input=new BinaryReader(new BufferedStream(File.OpenRead(path),1<<20)))
        using(receipts=new StreamWriter(Path.Combine(box,"receipts.csv")))
        using(journal=new StreamWriter(Path.Combine(box,"grants.csv"))) {
            receipts.WriteLine("id,flow,gateway,born_ns,deadline_ns,first_cut_ns,final_cut_ns,radio_start_ns,radio_end_ns,port_ready_ns,end_ns,open_end_ns,first_sr_sample_ns,first_sr_public_ns,first_sr_usable_cut_ns");
            journal.WriteLine("batch,cut_ns,order,pos,gateway,width,first_prb,used_IP_B,candidates_mask,sr_mask,report_public_ns,report_sample_ns,target_IP_B,periodic_floor_IP_B,external_0,external_1");
            ReadNext();
            for(long b=0;b*Period<horizon;) {
                ++actualBatch;long cut=b*Period;
                if(feedback.Count>0) {
                    feedback.Sort(Notice.Order);int i=0;
                    while(i<feedback.Count && feedback[i].Public<cut){var n=feedback[i++];states[n.Gw].Observe(n,limits);}
                    if(i>0)feedback.RemoveRange(0,i);
                }
                Release(cut);
                int[] bg;if(!calendar.TryGetValue(b,out bg))bg=noBackground;
                Plan(b,cut,bg);
                if(grants.Count==0 && feedback.Count==0 && totalQueued==0) {
                    long stop=Math.Min(horizon,next==null ? horizon : next.Born)/Period;
                    if(stop>b){b=stop;continue;}
                }
                while(currentWindow<windows.Count && cut>=windows[currentWindow][1])++currentWindow;
                bool detail=allGrants || (currentWindow<windows.Count && windows[currentWindow][0]<=cut);
                for(int pos=0;pos<2;pos++){
                    long start=cut+Early+pos*Slot;Release(start);released.Clear();
                    foreach(var g in grants)if(g.Pos==pos){
                        Serve(g,start,cut);
                        if(detail)journal.WriteLine(String.Join(",",new long[]{b,cut,g.Order,pos,g.Gw,g.Width,g.First,g.Used,
                            g.CandidateMask,g.SrMask,g.Published,g.Sample,g.Target,g.Floor,bg[0],bg[1]}));}
                    if(released.Count!=0){
                        long ready=start+2*Slot;gatedPort.FlushBefore(ready);openPort.FlushBefore(ready);
                        released.Sort((a,z)=>a.M.Id==z.M.Id?a.Index.CompareTo(z.Index):a.M.Id.CompareTo(z.M.Id));
                        foreach(var p in released){gatedPort.Add(p);openPort.Add(p);}
                    }
                }
                for(int gw=0;gw<17;gw++)if(queued[gw]>0) {
                    long sample=cut+Early+Slot;
                    if(gw>=14) foreach(var msg in queues[gw,0]) if(msg.SRSample<0)msg.SRSample=sample;
                    feedback.Add(new Notice{Gw=gw,Sample=sample,Public=cut+Period,Serial=states[gw].Issued});++positives;
                }
                ++b;
            }
            gatedPort.FlushBefore(long.MaxValue);openPort.FlushBefore(long.MaxValue);
            Require(next==null && totalQueued==0 && inputCount==finishCount && inputBytes==finishedBytes && usedBytes==inputBytes,"incomplete accounting");
            Require(forcedCut<0 || forcedCount==1,"requested forced grant missing");
        }
        CloseContinuationAudit();
        using(var f=new StreamWriter(Path.Combine(box,"flows.csv"))){
            f.WriteLine("flow,gateway,generated,timely,open_timely,carry,carry_timely,max_consecutive_misses,max_delay_ns,min_slack_ns");
            for(int c=0;c<flows.Length;c++){var v=flows[c];f.WriteLine(String.Join(",",new long[]{c,v.Gw,v.Count,v.Timely,
                v.OpenTimely,v.Carry,v.CarryTimely,v.MaxStreak,v.MaxDelay,v.Count>0?v.MinSlack:-1}));}}
        using(var f=new StreamWriter(Path.Combine(box,"costs.csv"))){
            f.WriteLine("grants,empty_grants,positive_SR,PUSCH_PRB_symbols_granted,used_IP_B,CCE_charged,BSR_B_in_TB,PUCCH_SR_PRB_symbols_reserved,PUSCH_PRB_symbols_available,CCE_available,nonempty_grants,batches_evaluated");
            long ticks=(horizon+Period-1)/Period;
            f.WriteLine(String.Join(",",new long[]{nGrants,empty,positives,symbols,usedBytes,4*nGrants,2*(nGrants-empty),
                ticks*17*2,ticks*2*106*12,ticks*8,nGrants-empty,actualBatch}));}
    }
    static void Main(string[] args){new InfeedOverlapReplay().Run(args[0],args[1]);}
}
