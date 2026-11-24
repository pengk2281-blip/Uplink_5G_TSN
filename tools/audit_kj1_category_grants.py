"""Read frozen paired K-J1 receipts and form source-clustered comparisons."""
from collections import defaultdict
import gzip
import json
import numpy as np
from tools import run_kj1_category_grants as work


def physical_bijection():
    # Verify concrete grants, including NDI, RB, width and slot, at both batch
    # phases. Public/H10 filters take subsets of these menus and preserve bijection.
    ids={work.policy.STOP}
    checked=0
    for batch in (0,1):
        for first in range(18,52,3):
            for second in range(18,52,3):
                for ndi in (0,1):
                    users=work.policy.air.EVENT_UES
                    grants=work.policy.dyn.grant_menu(work.base.PROFILE,batch,(first,second),
                            set(),dict.fromkeys(users,ndi),users,users)
                    flat={work.policy.action_id(g):g for g in grants}
                    split={work.INDEX[work.grant_key(g)]:g for g in grants}
                    assert len(grants)==len(flat) and flat==split
                    ids.update(flat)
                    checked+=len(grants)
    assert ids==set(range(57)) and work.INDEX[work.grant_key(None)]==work.policy.STOP
    return dict(encodings=len(ids),individual_grants=checked)


def label(arm,node,joint):
    if arm=='look' or arm.endswith('bc'):
        return arm
    return f'{arm}_{node}'+('_map' if joint else '')


def read():
    done=json.loads((work.OUT/'completion.json').read_text('utf8'))
    records={}
    checks={}
    for rep in work.base.REPLICAS:
        for arm in work.ARMS:
            meta=json.loads((work.OUT/f'train_{rep}_{arm}.json').read_text('utf8'))
            assert all(work.base.checksum(work.OUT/name)==sha for name,sha in meta['weights'].items())
            assert len(meta['updates'])==16 and max(r['logp_replay_max_error'] for r in meta['updates'])<3e-5
            checks[f'{rep}_{arm}']={k:meta[k] for k in ('seconds','trainable','bc_sha256')}
    assert len({c['trainable'] for c in checks.values()})==1
    for seed in work.HELD:
        path=work.OUT/f'held_{seed}.jsonl.gz'
        assert work.base.checksum(path)==done['held_sha256'][path.name]
        identities=None
        with gzip.open(path,'rt') as f:
            for line in f:
                row=json.loads(line)
                assert row['seed']==seed
                key=(seed,row['lag'],row['rep'],label(row['arm'],row['node'],row['joint']))
                assert key not in records
                events=row['events']
                timeline=tuple(tuple(v[:4]) for v in events)
                if identities is None:
                    identities=timeline
                assert timeline==identities and len(set(timeline))==len(timeline)
                assert all(bool(on)==(end is not None and end<=due*1000) for _,_,_,due,end,on in events)
                periodic=row['flows']
                assert len(periodic)==12 and all(x==100 for u,x in enumerate(periodic) if u not in work.policy.FLEX)
                c=row['cost']
                assert c['dg_reserved_prb_symbols']-c.get('empty_dg',0)*180==c['dg_actual_prb_symbols']
                assert row['grants']*4==c['dci_cce']
                records[key]=dict(ids={tuple(v[:2]) for v in events if v[-1]},events=len(events),
                    actual=c['dg_actual_prb_symbols'],locked=c['dg_reserved_prb_symbols'],
                    grants=row['grants'],tx=row['grants']-c.get('empty_dg',0),
                    flex=sum(periodic[u] for u in work.policy.FLEX),fixed=sum(periodic[u] for u in range(12) if u not in work.policy.FLEX))
    assert len(records)==len(work.HELD)*2*25
    return done,records,checks


def audit():
    done,records,checks=read()
    rng=np.random.default_rng(4096)
    boot=rng.integers(0,len(work.HELD),size=(10000,len(work.HELD)))
    pairs=[('split_vq_64','flat_vq_64'),('split_vq_64','split_no_64'),
           ('split_vq_64','look'),('split_no_64','flat_no_64'),('flat_vq_64','flat_no_64'),
           ('split_vq_32','flat_vq_64'),('split_no_32','flat_no_64'),('split_vq_32','look'),
           ('split_vq_64_map','flat_vq_64'),('split_vq_64_map','split_vq_64'),
           ('split_bc','flat_bc'),('flat_vq_64','look'),('flat_no_64','look'),('split_no_64','look')]
    for arm in work.ARMS:
        bc=arm.split('_')[0]+'_bc'
        pairs.extend((f'{arm}_{n}',bc) for n in (32,64))
    def source_ci(a):
        av=a.mean(axis=1)
        lo,hi=np.quantile(av[boot].mean(axis=1),[.025,.975])
        return dict(mean=float(av.mean()),ci=[float(lo),float(hi)],replica_means=a.mean(axis=0).tolist())
    def get(seed,lag,rep,name):
        return records[seed,lag,0 if name=='look' else rep,name]
    def paired(lag,left,right):
        differences=defaultdict(list)
        for seed in work.HELD:
            for rep in work.base.REPLICAS:
                a,b=get(seed,lag,rep,left),get(seed,lag,rep,right)
                gain=len(a['ids']-b['ids']);loss=len(b['ids']-a['ids'])
                for k,x in dict(net=gain-loss,gained=gain,lost=loss,
                    **{k:a[k]-b[k] for k in ('actual','locked','grants','tx','flex','fixed')}).items():
                    differences[k].append(x)
        return {k:np.array(v).reshape(len(work.HELD),-1) for k,v in differences.items()}
    result=dict(preflight=json.loads((work.OUT/'preflight.json').read_text('utf8'))['tests'],
                independent_grant_bijection=physical_bijection(),
                training=checks,seconds=done['elapsed_seconds'],n_episodes=len(records),
                cohorts={},comparisons={},interaction={})
    for lag in work.base.CLOCKS:
        result['cohorts'][lag]={}
        for name in sorted({k[3] for k in records}):
            group=[v for k,v in records.items() if k[1]==lag and k[3]==name]
            result['cohorts'][lag][name]=dict(
                timely_percent=100*sum(len(v['ids']) for v in group)/sum(v['events'] for v in group),
                event_delivered_mean=np.mean([len(v['ids']) for v in group]),
                **{k:np.mean([v[k] for v in group]) for k in ('events','actual','locked','grants','tx','flex','fixed')})
        result['comparisons'][lag]={}
        for left,right in pairs:
            d=paired(lag,left,right)
            summary={k:source_ci(a) for k,a in d.items()}
            ci=summary['actual']['ci']
            summary['matched_actual']=ci[0]>=-180 and ci[1]<=180
            summary['positive']=summary['net']['ci'][0]>0 and min(summary['net']['replica_means'])>0
            result['comparisons'][lag][f'{left} minus {right}']=summary
        d=paired(lag,'split_vq_64','flat_vq_64')
        n=paired(lag,'split_no_64','flat_no_64')
        result['interaction'][lag]=source_ci(d['net']-n['net'])
    work.base.save(work.OUT/'audit.json',result)
    write_tables(result)
    print('Verified pairing, complete outputs and cost identities for',len(records),'episodes.')


def write_tables(result):
    lines=['# 独立开发业务的完整结算', '',
           '每个学习臂使用两个初始化、24 份新的 1 秒输入。以下逐时钟对来源配对，先平均初始化。实发与锁定资源以动态 PRB·符号计。所有完整终点按原消息身份核对。', '',
           '|方法与自主训练回合|快反馈按期率|慢反馈按期率|快／慢实际动态资源|快／慢平均实发笔数|快／慢弹性状态按期数|',
           '|---|---:|---:|---:|---:|---:|']
    names={'look':'两批短前瞻','flat_bc':'逐笔 BC','split_bc':'分步 BC'}
    names.update({f'{arm}_{n}':f'{method} {n}' for arm,method in
                  [('flat_no','逐笔无 VQ'),('flat_vq','逐笔有 VQ'),('split_no','分步无 VQ'),('split_vq','分步有 VQ')]
                  for n in (32,64)})
    for k,name in names.items():
        a,b=(result['cohorts'][lag][k] for lag in work.base.CLOCKS)
        lines.append(f"|{name}|{a['timely_percent']:.3f}%|{b['timely_percent']:.3f}%|"
                     f"{a['actual']:.1f}／{b['actual']:.1f}|{a['tx']:.1f}／{b['tx']:.1f}|{a['flex']:.1f}／{b['flex']:.1f}|")
    def fmt(d):
        l,h=d['ci']
        return f"{d['mean']:+.2f} [{l:+.2f}, {h:+.2f}]"
    for lag in work.base.CLOCKS:
        lines.extend(['',f'## CRC 额外延迟 {lag} µs','',
                      '差值为左减右，交付及资源均为每份一秒业务的均值；方括号为按 24 个业务来源配对的 95% 自举区间。资源带为 ±180。', '',
                      '|候选减对照|完整交付差|两个初始化交付差|实发资源差|锁定资源差|实发笔数差|平均救回／挤掉|',
                      '|---|---:|---:|---:|---:|---:|---:|'])
        for key,d in result['comparisons'][lag].items():
            left,right=key.split(' minus ')
            caption=lambda k:names.get(k,names.get(k.replace('_map',''),k)+' 联合最大概率解码')
            reps='／'.join(f'{v:+.2f}' for v in d['net']['replica_means'])
            lines.append(f"|{caption(left)} 减 {caption(right)}|{fmt(d['net'])}|{reps}|{fmt(d['actual'])}|"
                         f"{fmt(d['locked'])}|{d['tx']['mean']:+.2f}|{d['gained']['mean']:.2f}／{d['lost']['mean']:.2f}|")
        lines.extend(['',f"分步带来的变化在有、无 VQ 间的差为 {fmt(result['interaction'][lag])} 条。"])
    lines.extend(['','终端、生成时刻和期限已按源逐条对齐，动态 PRB·符号、控制笔数、空授权等式已核对。原始输出在同目录 held_*.jsonl.gz，检查点和运行凭证同目录保存。'
                  '程序执行每个回合时逐流核对历史窗口和必达合同。评价各臂每份业务均有 800 份必达状态。'
                  '完整的资源、初始化差值和配置见 [机器可读审计](audit.json) 与 [事前协议](PROTOCOL.md)。'])
    (work.OUT/'TABLES.md').write_text('\n'.join(lines)+'\n',encoding='utf8')


if __name__=='__main__':
    audit()
