using System;
using System.IO;
using System.Collections.Generic;
using System.Diagnostics;

partial class InfeedOverlapReplay {
    const int JointBeamWidth=8;
    bool jointEnabled;
    BinaryWriter jointPlans,jointViews;
    long jointCalls,jointSearches,jointExpanded,jointTicks,jointMaxTicks;
    readonly long[] jointMicros=new long[100002];
    sealed class JointDemand {
        public int Gw,Estimate,Floor,Need,Wave,Short,FirstBatch,MaskBit;
        public int[] Link;
        public bool Bare;
        public long Public,Sample,WaveDue,OtherDue,LastIssue;
    }
    struct JointAction { public int Gw,Pos,Width; }
    sealed class JointNode {
        public int[] Left,PublicLeft;
        public JointAction[] Actions;
        public int Used0,Used1,Mask0,Mask1,Area,Count;
        public double Late,Risk,Remaining,Early;
        public long Serial;
        public JointNode Copy() {
            return new JointNode{Left=(int[])Left.Clone(),PublicLeft=(int[])PublicLeft.Clone(),Actions=(JointAction[])Actions.Clone(),
                Used0=Used0,Used1=Used1,Mask0=Mask0,Mask1=Mask1,Area=Area,Count=Count,Late=Late,Early=Early};
        }
    }
    void OpenJoint(string config,string box) {
        string flag=File.ReadAllText(Path.Combine(config,"joint.cfg")).Trim();
        Require(flag=="off" || flag=="on","unknown joint mode");jointEnabled=flag=="on";
        jointPlans=new BinaryWriter(new BufferedStream(File.Create(Path.Combine(box,"joint_plans.bin")),1<<20));
        jointViews=new BinaryWriter(new BufferedStream(File.Create(Path.Combine(box,"joint_views.bin")),1<<20));
    }
    void CloseJoint(string box) {
        jointPlans.Dispose();jointViews.Dispose();
        File.WriteAllText(Path.Combine(box,"joint_counts.csv"),"calls,searches,expanded,elapsed_ticks,max_ticks,frequency\n"+
            String.Join(",",new long[]{jointCalls,jointSearches,jointExpanded,jointTicks,jointMaxTicks,Stopwatch.Frequency})+"\n");
        using(var w=new StreamWriter(Path.Combine(box,"joint_timing.csv"))) {
            w.WriteLine("microseconds,count");for(int i=0;i<jointMicros.Length;i++)if(jointMicros[i]>0)w.WriteLine(i+","+jointMicros[i]);
        }
    }
    // Only published fields, current link reports, and timestamps/capacities of
    // our own bookings enter this view. No queued messages or pending outcomes.
    List<JointDemand> JointSnapshot(long cut,int anchor,out int mask,out int holds) {
        mask=holds=0;
        for(int gw=0;gw<17;gw++)if(states[gw].Estimate()!=0)mask|=1<<gw;
        long pub,origin,sample;PublicShort(mask,anchor,cut,out pub,out origin,out sample);
        var result=new List<JointDemand>();
        for(int k=0;k<17;k++) {
            int gw=Ring[(anchor+k)%17]; if((mask&(1<<gw))==0)continue;
            var s=states[gw];int est=s.Estimate(),floor=EstimateFloor(gw,cut);
            long observed=est<0?s.SRPublished:s.BSRPublished;
            Require(observed>=0 && observed<cut,"planner used unpublished request");
            WaveFit fit;
            bool hasFit=PublicWaveFit(gw,cut,est,out fit);
            if(hasFit && fit.Requested==0 && !fit.FreshRequest)continue;
            int need=Math.Max(floor,est<0?(gw<9?1028:gw<14?278:136):est);
            if(hasFit && fit.Requested>0)need=Math.Min(need,fit.Requested);
            int[] link=RadioCaps(gw);int earliest=0;
            if(gw<9 && est>0 && PositiveBsrFloor(s)>0) {
                bool arriving=false;
                foreach(var tx in waiting)if(tx.Gw==gw && tx.Start<cut && tx.Public>=cut && tx.Public<cut+Period)arriving=true;
                if(arriving && BytesWidth(link,PositiveBsrFloor(s))<BytesWidth(link,need) &&
                    WaitReason(gw,cut,(choiceShortMask&(1<<gw))!=0)=="room") {earliest=1;holds|=1<<gw;}
            }
            long release=gw<14?CurrentRelease(gw,cut):-1;
            long due=Math.Max(0,s.Since)+ShortStateDeadline;
            // A public periodic obligation is not an anonymous 50 ms event.
            // Use its known release and contract, including before the first BSR.
            if(gw>=9 && gw<14 && floor>0 && release>=0)due=release+ContractTtl(gw);
            int wave=0,shortBytes=0;
            bool knownShort=gw>=14 || gw>=9 || (choiceShortMask&(1<<gw))!=0;
            if(knownShort)shortBytes=need;
            else {
                if(gw<2) {
                    long left=OfferedWave(cut)-confirmedWaveIp[gw];
                    foreach(var tx in waiting)if(tx.Gw==gw && tx.Start>=WaveRelease(cut))left-=tx.Cap;
                    wave=(int)Math.Min(need,Math.Max(0,left));
                }
                if(release>=0 && cut<release+ContractTtl(gw))due=release+ContractTtl(gw);
            }
            result.Add(new JointDemand{Gw=gw,MaskBit=1<<gw,Estimate=est,Floor=floor,Need=need,Wave=wave,
                Short=shortBytes,FirstBatch=earliest,Link=link,Bare=est<0,Public=observed,
                Sample=est<0?s.SRSample:s.BSRSample,WaveDue=WaveRelease(cut)+MonitorDeadline,
                OtherDue=due,LastIssue=s.LastIssue});
        }
        return result;
    }
    // Bound the future service still needed after the two-batch horizon. The
    // current MCS is held constant; this is a planning approximation, not CSI.
    static double JointMiss(int bytes,long due,long horizonEnd,int full) {
        if(bytes<=0)return 0;
        long batches=Math.Max(0,(due-horizonEnd)/Period);
        return Math.Max(0,(double)bytes/full-batches);
    }
    void JointScore(JointNode n,List<JointDemand> d,long cut) {
        double risk=n.Late,remain=0;
        long end=cut+Period+Early+4*Slot;
        for(int i=0;i<d.Count;i++) {
            var a=d[i];int served=a.Need-n.Left[i],waveLeft=Math.Max(0,a.Wave-served);
            int other=n.Left[i]-waveLeft,full=a.Link[106];
            risk+=JointMiss(waveLeft,a.WaveDue-1,end,full)+JointMiss(other,a.OtherDue,end,full);
            remain+=(double)n.Left[i]/full;
        }
        n.Risk=risk;n.Remaining=remain;
    }
    static int JointCompare(JointNode a,JointNode b) {
        double e=1e-10;
        if(Math.Abs(a.Risk-b.Risk)>e)return a.Risk.CompareTo(b.Risk);
        if(Math.Abs(a.Remaining-b.Remaining)>e)return a.Remaining.CompareTo(b.Remaining);
        int c=a.Area.CompareTo(b.Area);if(c!=0)return c;
        c=a.Count.CompareTo(b.Count);if(c!=0)return c;
        c=b.Early.CompareTo(a.Early);return c!=0?c:a.Serial.CompareTo(b.Serial);
    }
    JointNode JointSearch(List<JointDemand> d,long cut,int[] bg,int[] nextBg,out int expanded) {
        var root=new JointNode{Left=new int[d.Count],PublicLeft=new int[d.Count],Actions=new JointAction[4]};
        for(int j=0;j<4;j++)root.Actions[j].Gw=-1;
        for(int i=0;i<d.Count;i++){root.Left[i]=d[i].Need;root.PublicLeft[i]=d[i].Bare?1:d[i].Estimate;}
        var beam=new List<JointNode>{root};long serial=0;expanded=0;
        for(int step=0;step<4;step++) {
            int batch=step/2,order=step%2;var background=batch==0?bg:nextBg;
            int booked=(background[0]>0?1:0)+(background[1]>0?1:0);
            var pool=new List<JointNode>();
            foreach(var node in beam) {
                if(order==0){node.Used0=background[0];node.Used1=background[1];node.Mask0=node.Mask1=0;}
                var idle=node.Copy();idle.Serial=++serial;JointScore(idle,d,cut);pool.Add(idle);
                if(order<booked)continue;
                for(int i=0;i<d.Count;i++) {
                    var a=d[i];int left=node.Left[i];
                    if(left<=0 || node.PublicLeft[i]<=0 || a.FirstBatch>batch || (a.Bare && left!=a.Need))continue;
                    for(int pos=0;pos<2;pos++) {
                        if(order==1 && node.Actions[step-1].Gw>=0 && node.Actions[step-1].Pos>pos)continue;
                        int used=pos==0?node.Used0:node.Used1,m=pos==0?node.Mask0:node.Mask1;
                        int free=106-used;if(free<=0 || (m&a.MaskBit)!=0)continue;
                        int full=BytesWidth(a.Link,left),half=BytesWidth(a.Link,(left+1)/2);
                        int[] options=a.Bare?new int[]{Math.Min(free,full)}:
                            new int[]{Math.Min(free,full),Math.Min(free,half),free};
                        for(int z=0;z<options.Length;z++) {
                            int width=options[z];bool duplicate=false;
                            for(int t=0;t<z;t++)if(options[t]==width)duplicate=true;
                            if(duplicate || width<=0 || (width>full && width==free))continue;
                            var child=node.Copy();int got=Math.Min(left,a.Link[width]);
                            child.Left[i]-=got;child.PublicLeft[i]=a.Bare?0:Math.Max(0,child.PublicLeft[i]-a.Link[width]);
                            child.Area+=12*width;++child.Count;
                            child.Actions[step]=new JointAction{Gw=a.Gw,Width=width,Pos=pos};
                            if(pos==0){child.Used0+=width;child.Mask0|=a.MaskBit;}else{child.Used1+=width;child.Mask1|=a.MaskBit;}
                            long finish=cut+batch*Period+Early+pos*Slot+3*Slot;
                            int waveBefore=Math.Max(0,a.Wave-(a.Need-left));
                            int servedWave=Math.Min(waveBefore,got),servedOther=got-servedWave;
                            if(finish>=a.WaveDue)child.Late+=(double)servedWave/a.Link[106];
                            if(finish>a.OtherDue)child.Late+=(double)servedOther/a.Link[106];
                            child.Early+=(4-step)*(1.0+Math.Min(1000000000L,Math.Max(0,cut-a.LastIssue))/1000000.0)*got/a.Link[106];
                            child.Serial=++serial;JointScore(child,d,cut);pool.Add(child);++expanded;
                        }
                    }
                }
            }
            pool.Sort(JointCompare);if(pool.Count>JointBeamWidth)pool.RemoveRange(JointBeamWidth,pool.Count-JointBeamWidth);
            beam=pool;
        }
        beam.Sort(JointCompare);return beam[0];
    }
    void PlanJoint(long b,long cut,int[] bg) {
        long begun=Stopwatch.GetTimestamp();++jointCalls;
        grants.Clear();deferredMask=0;
        int anchor=Array.IndexOf(Ring,(int)((2*b)%14)),mask,holds;
        var demands=JointSnapshot(cut,anchor,out mask,out holds);
        foreach(var d in demands) {
            jointViews.Write(cut);jointViews.Write(d.Gw);jointViews.Write(d.Estimate);jointViews.Write(d.Floor);
            jointViews.Write(d.Need);jointViews.Write(d.Wave);jointViews.Write(d.Short);jointViews.Write(d.FirstBatch);
            jointViews.Write(d.Public);jointViews.Write(d.Sample);jointViews.Write(d.WaveDue);jointViews.Write(d.OtherDue);
            jointViews.Write(d.LastIssue);jointViews.Write(d.Link[106]);
        }
        int[] nextBg;if(!calendar.TryGetValue(b+1,out nextBg))nextBg=noBackground;
        JointNode plan=null;int expanded=0;
        if(demands.Count>0) {
            // Single small request fast path. This keeps the reference's
            // minimum-width one-grant service; it makes no global-optimum claim.
            var only=demands[0];
            if(demands.Count==1 && only.FirstBatch==0 && only.Need<=only.Link[106] && bg[0]==0 && bg[1]==0) {
                plan=new JointNode{Left=new int[]{0},Actions=new JointAction[4]};
                for(int i=0;i<4;i++)plan.Actions[i].Gw=-1;
                int width=BytesWidth(only.Link,only.Need);
                plan.Actions[0]=new JointAction{Gw=only.Gw,Pos=0,Width=width};plan.Area=12*width;plan.Count=1;
            } else {++jointSearches;plan=JointSearch(demands,cut,bg,nextBg,out expanded);jointExpanded+=expanded;}
            int used0=bg[0],used1=bg[1],firstOrder=(used0>0?1:0)+(used1>0?1:0);
            for(int i=0;i<2;i++) {
                var a=plan.Actions[i];if(a.Gw<0)continue;
                int gw=a.Gw;var s=states[gw];int est=s.Estimate();
                Require(est!=0,"joint plan tried to issue without public demand");
                var link=RadioCaps(gw);int floor=EstimateFloor(gw,cut);
                int target=Math.Max(floor,est<0?(gw<9?1028:gw<14?278:136):est);
                int order=firstOrder+grants.Count;
                int first=a.Pos==0?used0:used1;
                Require(order<2 && a.Width>0 && first+a.Width<=106,"joint resources exceeded");
                foreach(var prior in grants)Require(prior.Gw!=gw || prior.Pos!=a.Pos,"same UE twice in a slot");
                var g=new Grant{WidthFacts=PublicWidthFacts(gw,est,floor,cut),Order=order,Pos=a.Pos,Gw=gw,
                    Width=a.Width,First=first,CandidateMask=mask,SrMask=est<0?1<<gw:0,
                    Published=est<0?s.SRPublished:s.BSRPublished,Sample=est<0?s.SRSample:s.BSRSample,
                    Target=target,Floor=floor,VehicleProbe=gw>=9 && gw<14 && est<0 && target==278};
                Require(g.Published>=0 && g.Published<cut,"noncausal joint grant");
                if(a.Pos==0)used0+=a.Width;else used1+=a.Width;
                long start=cut+Early+a.Pos*Slot;s.Issue(start,link[a.Width],gw<14);OnIssued(g,start,link[a.Width]);
                g.Serial=s.Issued;g.Cum=s.Cum;grants.Add(g);AccountBooking(g,cut);
            }
            jointPlans.Write(cut);jointPlans.Write(mask);jointPlans.Write(holds);jointPlans.Write(expanded);
            jointPlans.Write(plan.Risk);jointPlans.Write(plan.Remaining);jointPlans.Write(plan.Area);jointPlans.Write(plan.Count);
            for(int i=0;i<4;i++){jointPlans.Write(plan.Actions[i].Gw);jointPlans.Write(plan.Actions[i].Pos);jointPlans.Write(plan.Actions[i].Width);}
        }
        EndContinuationBatch(cut);FinishWaitBatch(cut);
        long elapsed=Stopwatch.GetTimestamp()-begun;jointTicks+=elapsed;jointMaxTicks=Math.Max(jointMaxTicks,elapsed);
        int micros=(int)Math.Min(100001,elapsed*1000000L/Stopwatch.Frequency);++jointMicros[micros];
    }
    void Plan(long b,long cut,int[] bg) {
        if(jointEnabled)PlanJoint(b,cut,bg);else PlanReference(b,cut,bg);
    }
    static void JointSelfTest() {
        var owner=new InfeedOverlapReplay();var link=new int[107];for(int i=1;i<=106;i++)link[i]=10*i;
        for(int test=0;test<4;test++) {
            var demands=new List<JointDemand>();
            int count=test==0?3:1;
            for(int i=0;i<count;i++)demands.Add(new JointDemand{Gw=i,MaskBit=1<<i,Estimate=1060,Need=1060,
                Short=1060,Link=link,OtherDue=50000000L,WaveDue=100000000L,LastIssue=-1});
            if(test==1){demands[0].Estimate=demands[0].Need=1500;}
            if(test==2)demands[0].FirstBatch=1;
            if(test==3){demands[0].Estimate=200;demands[0].Need=2000;}
            int expanded;var result=owner.JointSearch(demands,0,new int[2],new int[2],out expanded);
            Require(expanded>0,"selftest did not search");
            if(test<3)foreach(int left in result.Left)Require(left==0,"selftest failed feasible known service");
            int countActions=0;
            for(int b=0;b<2;b++) {
                var use=new int[2];var masks=new int[2];int last=-1;
                for(int j=0;j<2;j++) {
                    var a=result.Actions[2*b+j];if(a.Gw<0)continue;++countActions;
                    Require(a.Pos>=last && (masks[a.Pos]&(1<<a.Gw))==0,"selftest ordering");
                    masks[a.Pos]|=1<<a.Gw;use[a.Pos]+=a.Width;last=a.Pos;
                    Require(use[a.Pos]<=106,"selftest frequency");
                    if(test==2)Require(b==1,"selftest anticipated feedback");
                }
            }
            if(test==3)Require(countActions==1,"selftest invented a new public request");
        }
        Console.WriteLine("joint selftests: legal shared widths, horizon deferral, public-demand exhaustion passed");
    }
}
