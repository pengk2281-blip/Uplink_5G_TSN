// Fast bounded scenario branches. Only observe()/continuation() choose future grants.
// Sampled physical state is private to execute(); the actual experiment uses the original executor.
#include <algorithm>
#include <array>
#include <cstdint>
#include <tuple>
#include <vector>

namespace {
constexpr int empty = -2000000, depth = 24, stop = 56;
constexpr int flex[] = {2,5,8,11};
struct Request { int low=empty, high=empty; bool valid() const { return low!=empty; } };
struct Notice {
    int b=-10, pos=-1; bool retry=false, ok=false;
    Request origin;
};
struct Public {
    Request fresh[12], retry[12], born[12];
    int last_issue[12], silent[12], busy_until[12], debt[4];
};
struct Physical { int last, sent, buffer; };
struct Batch {
    int b=-10;
    std::array<bool,12> sr{};
    std::array<Notice,12> tx{};
};
int station(int a) { return a<8 ? -1 : (a-8)/4; }
bool is_retry(int a) { return a>=8 && (a-8)%4>=2; }
int end_us(int b,int pos,int rank,const int* ends) {
    return b*5000 + ends[2*pos+rank];
}
void expose_crc(Public& p,int u, const Notice& n) {
    int start=n.b*5000+4000+500*n.pos;
    if(n.ok) {
        if(!n.retry) {
            p.born[u]={n.origin.low,n.origin.low+20000>start?n.origin.high:start};
            p.silent[u]=std::max(p.silent[u],start);
        }
    } else if(!n.retry) {
        int high=n.origin.low+20000>start?n.origin.high:start;
        int low=std::max(n.origin.low,start-19999);
        if(low<=high) p.retry[u]={low,high};
    }
}
void observe(Public& p,const Batch& older,const Batch& newer,int b,int lag) {
    // Advance from the preceding cutoff to b*5ms. Publication strictly precedes cutoff.
    int cutoff=b*5000, previous=cutoff-5000;
    auto crc_at=[&](int time) {
        for(const auto* row : {&older,&newer}) for(int u=0;u<12;++u) {
            auto n=row->tx[u];
            if(n.pos>=0 && n.b*5000+4500+500*n.pos+lag==time) expose_crc(p,u,n);
        }
    };
    crc_at(previous);
    if(older.b>=0) {
        int t=older.b*5000+4500;
        for(int u=0;u<12;++u) {
            Request old=p.fresh[u]; p.fresh[u]={};
            if(older.tx[u].pos>=0 || p.last_issue[u]>=t) continue;
            if(!older.sr[u]) { p.silent[u]=t; continue; }
            int low=std::max({0,p.silent[u]+1,t-19999}), high=t;
            if(p.born[u].valid()) {
                low=std::max(low,p.born[u].low+20000);
                if(p.born[u].low+40000>t) high=std::min(high,p.born[u].high+50000);
            }
            if(old.valid()) {
                low=std::max(low,old.low);
                if(old.low+20000>t) high=std::min(high,old.high);
            }
            if(low<=high) p.fresh[u]={low,high};
        }
    }
    crc_at(previous+500);
    crc_at(cutoff-500);
}
using Layout=std::array<int,4>;
Layout continuation(const Public& p,int b,const int* ends) {
    Layout out{stop,stop,stop,stop};
    int size=0, room[]={33,33};
    bool used[12]={},states[4]={};
    auto state=[&](int k) {
        int slot=k%2;
        if(room[slot]<9) slot=1-slot;
        if(size==4 || room[slot]<9) return;
        out[size++]=2*k+slot; room[slot]-=9; states[k]=true;
    };
    if(b<200) for(int k=2*(b%2);k<2*(b%2)+2;++k) if(p.debt[k]) state(k);
    auto events=[&](bool urgent_only) {
        while(size<4) {
            std::tuple<double,double,int,int,int> best{-2.,-2.,0,0,0};
            int code=stop;
            for(int u=0;u<12;++u) if(!used[u] && p.busy_until[u]<b*5000)
                for(int retry=0;retry<2;++retry) {
                    Request r=retry?p.retry[u]:p.fresh[u]; if(!r.valid()) continue;
                    auto fraction=[&](int end) {
                        return std::max(0,r.high-std::max(r.low,end-20000)+1)/double(r.high-r.low+1);
                    };
                    for(int s=0;s<2;++s) if(room[s]>=15) {
                        double now=fraction(end_us(b,s,0,ends));
                        double loss=now-fraction(end_us(b+1,0,0,ends));
                        if(now<=0 || (urgent_only && loss<=0)) continue;
                        auto score=std::make_tuple(loss,now,-r.high,-u,-s);
                        if(score>best) { best=score;code=8+4*u+2*retry+s; }
                    }
                }
            if(code==stop) break;
            out[size++]=code;used[station(code)]=true;room[code%2]-=15;
        }
    };
    events(true);
    if(b<200) for(int k=2*(b%2);k<2*(b%2)+2;++k) if(!states[k]) state(k);
    events(false);
    return out;
}
}

extern "C" __declspec(dllexport) void score(int b0,int lag,int worlds,int candidates,int target,
    const int* pub,const int* debts,const int* prev,const int* initial,const int* arrivals,
    const uint8_t* success,const int* plans,const int* ends,const int* script,int* output) {
    for(int w=0;w<worlds;++w) for(int ci=0;ci<candidates;++ci) {
        Public p{}; Physical hidden[12]; Batch older;older.b=b0-1;
        std::copy(debts,debts+4,p.debt);
        for(int u=0;u<12;++u) {
            const int* q=pub+9*u;
            p.fresh[u]={q[0],q[1]};p.retry[u]={q[2],q[3]};p.born[u]={q[4],q[5]};
            p.last_issue[u]=q[6];p.silent[u]=q[7];p.busy_until[u]=q[8];
            const int* x=initial+(w*12+u)*5;
            hidden[u]={x[0],x[1],x[2]};older.sr[u]=x[3];
            const int* g=prev+4*u;
            if(g[0]>=0) older.tx[u]={b0-1,g[0],bool(g[1]),bool(x[4]),{g[2],g[3]}};
        }
        int on=0,actual=0,locked=0;
        for(int d=0;d<target+4 && b0+d<205;++d) {
            int b=b0+d,t=b*5000;
            Layout plan;
            if(script) std::copy(script+4*d,script+4*d+4,plan.begin());
            else if(!d) std::copy(plans+ci*4,plans+ci*4+4,plan.begin());
            else plan=continuation(p,b,ends);
            bool keep[4]={};Batch now;now.b=b;
            int sent_at[12];std::fill(sent_at,sent_at+12,empty);
            for(int a:plan) {
                if(a==stop) continue;
                if(a<8) {keep[a/2]=true;actual+=108;locked+=108;continue;}
                int u=station(a),s=a%2,start=t+4000+500*s;
                bool retry=is_retry(a);
                auto origin=retry?p.retry[u]:p.fresh[u];
                p.retry[u]={};p.fresh[u]={};p.last_issue[u]=t+500;
                p.busy_until[u]=start+500+lag;
                auto& h=hidden[u];int born=arrivals[(w*depth+d)*12+u];
                int last=(born!=empty && born<=start)?born:h.last;
                bool reused=retry && h.buffer!=empty;
                int payload=reused?h.buffer:((last!=h.sent && last>start-20000)?last:empty);
                bool ok=payload!=empty && success[(((w*depth+d)*12+u)*2+s)*2+reused];
                if(payload!=empty) {
                    actual+=180;
                    if(!reused) h.sent=payload;
                }
                locked+=180;
                h.buffer=(!retry && !ok)?payload:empty;
                now.tx[u]={b,s,retry,ok,origin};
                if(ok) sent_at[u]=payload;
            }
            int rank[]={0,0};
            for(int u=0;u<12;++u) {
                auto& h=hidden[u];int born=arrivals[(w*depth+d)*12+u];
                int last=(born!=empty && born<=t+4500)?born:h.last;
                now.sr[u]=now.tx[u].pos<0 && last!=h.sent && last>t+4500-20000;
                h.last=std::max(h.last,born);
                if(sent_at[u]!=empty) {
                    int s=now.tx[u].pos, end=end_us(b,s,rank[s]++,ends);
                    on+=(sent_at[u]<(b0+target)*5000 && end<=sent_at[u]+20000);
                }
            }
            if(b<200) for(int k=2*(b%2);k<2*(b%2)+2;++k)
                p.debt[k]=keep[k]?std::max(0,p.debt[k]-1):9;
            observe(p,older,now,b+1,lag);
            older=now;
        }
        int* result=output+(ci*worlds+w)*3;
        result[0]=on;result[1]=actual;result[2]=locked;
    }
}
