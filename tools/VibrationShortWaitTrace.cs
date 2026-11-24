using System;
using System.IO;
using System.Linq;
using System.Collections.Generic;

partial class InfeedOverlapReplay {
    // The observer writes out-of-band. No private payload or future arrival enters the selector.
    sealed class Watch {
        public long Release, Born, First, Last;
        public int Gateway;
    }
    Dictionary<long,Watch> shortWindows = new Dictionary<long,Watch>();
    Dictionary<long,Watch> shortIds = new Dictionary<long,Watch>();
    StreamWriter shortLog;
    int oldestUnderClock, afterProgress, afterService;

    void OpenShortTrace() {
        string directory=AppDomain.CurrentDomain.BaseDirectory;
        foreach(string line in File.ReadAllLines(Path.Combine(directory,"watches.csv"))) {
            long[] v=Array.ConvertAll(line.Split(','),long.Parse);
            var w=new Watch{Release=v[0],Born=v[1],Gateway=(int)v[2],First=v[3],Last=v[4]};
            shortWindows.Add(w.Release,w); shortIds.Add(w.First,w); shortIds.Add(w.Last,w);
        }
        shortLog=new StreamWriter(Path.Combine(directory,"wait_trace.csv"));
    }

    Watch WatchAt(long time) {
        Watch w; long release=(time/60000000000L)*60000000000L;
        return shortWindows.TryGetValue(release,out w) && time<=w.Born+85000000 ? w : null;
    }
    void ShortRow(Watch w,string kind,params long[] cells) {
        shortLog.WriteLine(w.Release+","+kind+","+String.Join(",",cells));
    }
    void ShortPublic(Notice n,long cut) {
        Watch w=WatchAt(cut);
        if(w!=null && n.Gw==w.Gateway && cut>=w.Born-40000000)
            ShortRow(w,"feedback",cut,n.BSR?1:0,n.Sample,n.Public,n.Bin,n.Serial,
                     states[n.Gw].Estimate(),states[n.Gw].LastEmpty);
    }
    void ShortBatch(long cut) {
        Watch w=WatchAt(cut);
        if(w==null || cut<w.Born-40000000)return;
        var s=states[w.Gateway];
        ShortRow(w,"batch",cut,s.Estimate(),s.Since,s.LastIssue,s.LastEmpty,s.SRSample,s.SRPublished,
                 s.BSRSample,s.BSRPublished,s.Upper,waiting.Where(x=>x.Gw==w.Gateway).Sum(x=>x.Cap));
    }
    void ShortGrant(Grant g,int anchor,long cut,long start,int capacity) {
        Watch w=WatchAt(cut);
        if(w==null || (cut<w.Born-40000000 && g.Gw!=w.Gateway))return;
        var focus=states[w.Gateway];
        var selection=states[g.Gw];
        int[] ordered=Enumerable.Range(0,Ring.Length).Select(i=>Ring[(anchor+i)%Ring.Length])
            .Where(gw=>(g.CandidateMask&(1<<gw))!=0)
            .OrderBy(gw=>Math.Max(states[gw].Since,states[gw].LastIssue)).ToArray();
        ShortRow(w,"grant",cut,g.Order,g.Pos,g.Gw,start,g.Width,g.Target,capacity,g.CandidateMask,g.Published,
                 focus.Estimate(),Array.IndexOf(ordered,w.Gateway)+1,oldestUnderClock,afterProgress,afterService,
                 Math.Max(selection.Since,selection.LastIssue),Math.Max(focus.Since,focus.LastIssue),selection.Estimate());
    }
    void ShortFragment(Grant g,Msg m,int cls,int size,long cut,long start) {
        Watch w=WatchAt(cut);
        if(w!=null && cut>=w.Born-40000000)
            ShortRow(w,"service",cut,g.Order,start,g.Gw,m.Id,m.Code,cls,size);
    }
    void ShortReceipt(Msg m) {
        Watch w;
        if(shortIds.TryGetValue(m.Id,out w))
            ShortRow(w,"receipt",m.Id,m.Code,m.F.Gw,m.Born,m.Born+m.F.Ttl,m.FirstCut,m.FinalCut,
                     m.LastStart,m.LastStart+Slot,m.LastStart+2*Slot,m.End,m.OpenEnd);
    }
}
