using System;
using System.IO;

// Successor-only service-target encoding. No queue access or rule fallback.
partial class InfeedOverlapReplay {
    const int ServiceFeatures=11;
    void RLServiceObservation(RLView v,long cut,int gw,int action) {
        var s=states[gw];int est=s.Estimate(),floor=EstimateFloor(gw,cut),o=action*RlR;
        int goal=Math.Max(floor,est<0?(gw<9?1028:gw<14?278:136):est);
        v.Raw[o+40]=floor/120000f;
        v.Raw[o+41]=est>0?PositiveBsrFloor(s)/120000f:0;
        v.Raw[o+42]=mcsTrace[rowOffset+gw]/28f;
        v.Raw[o+43]=goal/120000f;
        WaveFit fit;
        v.Raw[o+44]=PublicWaveFit(gw,cut,est,out fit)&&fit.Requested>0?
            Math.Min(goal,fit.Requested)/120000f:-1;
    }
    static int ServiceBytes(float x) {return Math.Max(0,(int)Math.Round(120000.0*x));}
    static bool ServiceCanonical(int[] cap,int width,int low) {
        return width==low || cap[width]>cap[width-1];
    }
    static int ServiceDecode(int[] cap,int bytes,int low,int high) {
        bytes=Math.Min(bytes,cap[high]);
        int w=low;while(w<high && cap[w]<bytes)++w;return w;
    }
    sealed partial class RLNet {
        public float[] sw,sb;
        public double[] ServiceScores(RLView v,int action,double[] h,int[] cap) {
            int low=v.Low[action],high=v.High[action],o=action*RlR;
            double full=Math.Max(1,cap[high]);
            int goal=ServiceBytes(v.Raw[o+43]),lower=ServiceBytes(v.Raw[o+41]);
            int wave=v.Raw[o+44]>=0?ServiceBytes(v.Raw[o+44]):goal;
            int[] targets={goal,lower,wave};var f=new double[ServiceFeatures];
            var result=new double[106];
            for(int w=1;w<=106;w++) {
                if(w<low || w>high || !ServiceCanonical(cap,w,low)){result[w-1]=-1e100;continue;}
                f[0]=w/106.0;f[1]=cap[w]/full;
                for(int j=0;j<3;j++) {
                    int t=targets[j];double scale=Math.Max(1,Math.Min(t,full));
                    f[2+3*j]=Math.Min(4,Math.Max(0,t-cap[w])/scale);
                    f[3+3*j]=Math.Max(0,cap[w]-t)/full;
                    f[4+3*j]=w==ServiceDecode(cap,t,low,high)?1:0;
                }
                double score=sb[0];
                for(int k=0;k<RlH;k++) {
                    int off=k*(RlH+ServiceFeatures);double z=wb[k];
                    for(int j=0;j<RlH;j++)z+=ww[off+j]*h[j];
                    for(int j=0;j<ServiceFeatures;j++)z+=ww[off+RlH+j]*f[j];
                    score+=sw[k]*Math.Tanh(z);
                }
                result[w-1]=score;
            }
            return result;
        }
    }
    static void ServiceSelfTest() {
        int[] cap={0,0,4,4,8,12,12};
        Require(ServiceDecode(cap,4,2,6)==2,"minimum service decode");
        Require(ServiceDecode(cap,4,3,6)==3,"necessary lower bound preserved");
        Require(!ServiceCanonical(cap,3,2)&&ServiceCanonical(cap,3,3),"plateau support");
        for(int lo=2;lo<cap.Length;lo++)for(int w=lo;w<cap.Length;w++)
            if(ServiceCanonical(cap,w,lo))Require(ServiceDecode(cap,cap[w],lo,cap.Length-1)==w,"service target roundtrip");
        Console.WriteLine("Service target / width roundtrip passed");
    }
}
