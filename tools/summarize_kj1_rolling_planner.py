"""Audit complete K-J1 endpoint ledgers and report source-paired uncertainty."""
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import platform

import numpy as np

from tools import run_kj1_rolling_planner as run

ARMS=('short','matched','multi')
PAIRS=(('multi','short'),('multi','matched'),('matched','short'))
NAMES={'short':'原两批规则','matched':'2 批抽样规划','multi':'20 批抽样规划'}


def audit(row):
    events=row['events']
    assert len({(u,n) for u,n,*_ in events})==len(events)
    sends={(a[1],a[6]) for a in row['attempts'] if a[-1]}
    assert all(bool(ok)==(end is not None and end<=due*1000) for u,n,b,due,end,ok in events)
    assert {(u,n) for u,n,b,due,end,ok in events if end is not None}==sends
    states=sum(u<12 for u,slot,r in row['grant_codes'])
    assert row['actual']==108*states+180*sum(bool(a[5]) for a in row['attempts'])
    assert row['locked']==108*states+180*len(row['attempts'])
    assert row['grants']==len(row['grant_codes'])==states+len(row['attempts'])
    assert row['cce']==4*row['grants'] and len(row['times_ns'])==205
    return {(u,n) for u,n,b,due,end,ok in events if ok}


def estimate(values,indices):
    values=np.asarray(values,dtype=float)
    low,high=np.quantile(values[indices].mean(axis=1),[.025,.975])
    return [float(values.mean()),float(low),float(high)]


def fmt(v):
    return f'{v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]'


def main():
    out=run.OUT
    checksum=run.base.checksum
    frozen=json.loads((out/'registered.json').read_text('utf8'))
    for name,digest in frozen.items():
        p=out/name if name=='PROTOCOL.md' else Path(__file__).with_name(name)
        assert checksum(p)==digest
    data={}
    digests={}
    for s in run.HELD:
        p=out/f'source_{s}.json.gz'
        digests[p.name]=checksum(p)
        with gzip.open(p,'rt',encoding='utf8') as f:
            for row in json.load(f):
                assert row['seed']==s
                data[s,row['lag']]=row
    assert set(data)=={(s,lag) for s in run.HELD for lag in run.base.CLOCKS}
    diffs={}
    total={}
    for (s,lag),d in data.items():
        identities=[[r[:4] for r in d[a]['events']] for a in ARMS]
        assert identities[0]==identities[1]==identities[2]
        if lag==500:
            assert identities[0]==[r[:4] for r in data[s,0]['short']['events']]
        sets={a:audit(d[a]) for a in ARMS}
        total[s,lag]=len(identities[0])
        for arm,ref in PAIRS:
            plus=len(sets[arm]-sets[ref])
            minus=len(sets[ref]-sets[arm])
            x,y=d[arm],d[ref]
            diffs[s,lag,arm,ref]=dict(on=plus-minus,saved=plus,lost=minus,
                actual=x['actual']-y['actual'],locked=x['locked']-y['locked'],
                grants=x['grants']-y['grants'],cce=x['cce']-y['cce'],flex=sum(x['flows'])-sum(y['flows']))
    indices=np.random.default_rng(2026111711).integers(len(run.HELD),size=(10000,len(run.HELD)))
    results={}
    for arm,ref in PAIRS:
        groups={}
        for group,lags in [('overall',(0,500)),('fast',(0,)),('slow',(500,))]:
            by={k:[np.mean([diffs[s,lag,arm,ref][k] for lag in lags]) for s in run.HELD]
                for k in diffs[run.HELD.start,0,arm,ref]}
            vals=by['on']
            groups[group]=dict(metrics={k:estimate(v,indices) for k,v in by.items()},
                signs=[int(np.sum(np.array(vals)>0)),int(np.sum(np.array(vals)==0)),int(np.sum(np.array(vals)<0))])
        results[arm+'-'+ref]=groups
    timing={}
    for a in ARMS:
        raw=np.array([d[a]['times_ns'] for d in data.values()])/1e6
        timing[a]=dict(mean=float(raw.mean()),p=np.quantile(raw,[.5,.95,.99,1]).tolist(),
            over_half=float((raw>.5).mean()),over_five=float((raw>5).mean()))
    info={}
    for h in (2,20):
        site=[x for d in data.values() for x in d['diagnostic'] if x['h']==h]
        counts=Counter()
        for x in site:
            counts.update({k:x[k] for k in ('selected_sum','hindsight_sum','winning','losing')})
        means={}
        for k in ('selected_sum','hindsight_sum'):
            vals=[]
            for s in run.HELD:
                at=[x[k]/run.belief.WORLDS for l in run.base.CLOCKS
                    for x in data[s,l]['diagnostic'] if x['h']==h]
                vals.append(np.mean(at))
            means[k]=estimate(vals,indices)
        info[str(h)]=dict(anchors=len(site),changed=sum(x['pick']!=0 for x in site),**means,counts=dict(counts))
    counts={a:{str(l):sum(sum(e[-1] for e in data[s,l][a]['events']) for s in run.HELD)
                   for l in run.base.CLOCKS} for a in ARMS}
    budgets={a:{str(l):{k:float(np.mean([data[s,l][a][k] for s in run.HELD]))
                         for k in ('actual','locked','grants')} for l in run.base.CLOCKS} for a in ARMS}
    changes={arm:sum(x['pick']!=0 for d in data.values() for x in d[key])
               for arm,key in [('matched','matched_decisions'),('multi','decisions')]}
    cost_subsets={}
    for a,r in PAIRS:
        pairs=[diffs[s,l,a,r] for s in run.HELD for l in run.base.CLOCKS]
        slices={}
        for label,limit in [('equal',0),('within_180',180)]:
            keep=[x for x in pairs if abs(x['actual'])<=limit and abs(x['locked'])<=limit]
            slices[label]=dict(pairs=len(keep),saved=sum(x['saved'] for x in keep),
                               lost=sum(x['lost'] for x in keep),net=sum(x['on'] for x in keep))
        cost_subsets[a+'-'+r]=slices
    def resource_ok(k):
        m=results[k]['overall']['metrics']
        return all(m[a][1]>=-180 and m[a][2]<=180 for a in ('actual','locked'))
    def better(k):
        groups=results[k]
        return (resource_ok(k) and groups['overall']['metrics']['on'][1]>0 and
                all(groups[g]['metrics']['on'][0]>0 for g in ('fast','slow')))
    passed=all(better(k) for k in ('multi-short','multi-matched'))
    audit_result=dict(seeds=list(run.HELD),clocks=run.base.CLOCKS,events=sum(total[s,0] for s in run.HELD),
        counts=counts,cost_means=budgets,results=results,timing=timing,information=info,changes=changes,
        posthoc_cost_subsets=cost_subsets,
        source_sha256=digests,registration=frozen,analysis_sha256=checksum(Path(__file__)),
        platform=platform.platform(),cpu=os.environ.get('PROCESSOR_IDENTIFIER'),python=platform.python_version(),
        filter_rescues=sum(sum(d['rescues']) for d in data.values()),
        resource_pass={k:resource_ok(k) for k in results},continue_learning=passed)
    run.base.save(out/'summary.json',audit_result)
    lines=['# K-J1 多批滚动规划完整开发对照','',
        f'24 份新开发业务共 {audit_result["events"]:,} 条不同异步消息，快慢反馈使用同一批消息。三个策略各运行 48 个完整回合，合计 144 个。每回合 1,200 条周期状态逐流通过 H10 核验。每批只接收严格早于冻结的反馈。已复核完整消息身份、出口帧末和实发/预留/CCE。无 PPO 训练。','',
        '| 方法 | 快反馈完整按期 | 慢反馈完整按期 | 快／慢每秒实发 | 快／慢每秒预留 |',
        '|---|---:|---:|---:|---:|']
    for a in ARMS:
        m=budgets[a]
        lines.append(f'| {NAMES[a]} | {counts[a]["0"]} | {counts[a]["500"]} | {m["0"]["actual"]:.1f}／{m["500"]["actual"]:.1f} | {m["0"]["locked"]:.1f}／{m["500"]["locked"]:.1f} |')
    lines+=['','各组按 24 个源配对；总计先在同一源内等权平均两个时钟。资源单位为动态 PRB·符号/秒。','',
        '| 比较及反馈 | 完整异步净差/秒，95%区间 | 救回／挤掉均值 | 实发差，95%区间 | 预留差，95%区间 | 弹性状态净差 |',
        '|---|---:|---:|---:|---:|---:|']
    for a,r in PAIRS:
        for g in ('overall','fast','slow'):
            m=results[a+'-'+r][g]['metrics']
            lines.append(f'| {NAMES[a]} 减 {NAMES[r]} · {g} | {fmt(m["on"])} | {m["saved"][0]:.2f}／{m["lost"][0]:.2f} | {fmt(m["actual"])} | {fmt(m["locked"])} | {m["flex"][0]:+.2f} |')
    lines+=['','按已实现用量事后分组，仅作描述。同一业务的两个时钟会重复出现；分组不能代表全体在相同资源干预下的收益。','',
        '| 比较 | 实发与预留均完全相等的回合对／净差 | 两项差均在 ±180 的回合对／救回／挤掉／净差 |','|---|---:|---:|']
    for a,r in PAIRS:
        equal,near=cost_subsets[a+'-'+r].values()
        lines.append(f'| {NAMES[a]} 减 {NAMES[r]} | {equal["pairs"]}／{equal["net"]:+d} | {near["pairs"]}／{near["saved"]}／{near["lost"]}／{near["net"]:+d} |')
    lines+=['','## 同一公开历史的辨别能力','',
        '每个十批段取首个有替代排布的位置。两种时长共用历史及候选，另抽 12 个未来作复评；表中先在源内平均。预筛保持一致。事后择优可看见每个未来的结果，仅表示候选内潜在差额。','',
        '| 计分时长 | 批首位置 | 公开选择改选次数 | 公开选择相对默认，条/位置 | 逐未来事后择优相对默认，条/位置 |',
        '|---|---:|---:|---:|---:|']
    for h,x in info.items():
        lines.append(f'| {h} 批 | {x["anchors"]} | {x["changed"]} | {fmt(x["selected_sum"])} | {fmt(x["hindsight_sum"])} |')
    lines+=['','## 本机决策耗时','',
        '| 方法 | 均值 ms | P50 ms | P95 ms | P99 ms | 超过 0.5 ms | 超过 5 ms |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for a,t in timing.items():
        p=t['p']
        lines.append(f'| {NAMES[a]} | {t["mean"]:.3f} | {p[0]:.3f} | {p[1]:.3f} | {p[2]:.3f} | {t["over_half"]:.2%} | {t["over_five"]:.2%} |')
    lines+=['','每种方法 9,840 次批决策，含 25 ms 结算尾窗。单进程预热后轮换测量；离线事后信息诊断及物理执行不计入耗时。0.5 ms 为冻结到授权下发的全部模型间隔，5 ms 是批间隔。测时未触发丢弃授权，结果不代表受墙钟约束的部署。',
        '',f'**本次投入判定**　{"支持进一步研究逼近规划收益" if passed else "本次比较未达到继续用自主 VQ-RL 逼近长前瞻交付增益的预定条件。收住当前工作点的这条优化线。"}',
        '',f'20 批 / 2 批对默认排布的在线改选共 {changes["multi"]} / {changes["matched"]} 次。历史粒子耗尽后逐终端从零重滤 {audit_result["filter_rescues"]} 次。512 粒子、12 未来、最多 10 个候选、简化因果期限接续和 4 批结算尾段均限制外推。复评与决策抽样共用有限粒子近似；事后择优与公开选择的差额含排序与抽样误差。没有估计全局最优、所有可见信息的理论价值或真机实时上界。',
        '','[事前说明](PROTOCOL.md) · [配对估计、时钟、校验值及源文件指纹](summary.json)']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(json.dumps({k:audit_result[k] for k in ('events','counts','timing','information','resource_pass','continue_learning')},ensure_ascii=False))


if __name__=='__main__':
    main()
