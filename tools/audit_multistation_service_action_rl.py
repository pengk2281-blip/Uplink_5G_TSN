"""Independent full endpoint/resource settlement for the service-action study."""
import json
from pathlib import Path
import time
import sys
import numpy as np
import torch
from tools import run_multistation_service_action_rl as study
from tools.verify_vibration_grant_area import WIRE

ROOT,BOX=study.ROOT,study.BOX
audit=study.audit_module()


def checkpoint_fit():
    manifest={str(p.relative_to(ROOT)):study.HASH(p) for p in ROOT.glob('*_*/u32.pt')}
    for seed in (73,137):manifest[f'init_{seed}/bc.pt']=study.HASH(ROOT/f'init_{seed}/bc.pt')
    target=ROOT/'checkpoint_fit.json';meta=ROOT/'checkpoint_fit_inputs.json'
    if target.exists() and meta.exists():
        assert study.load(meta)==manifest
        return study.load(target)
    parts=[]
    for radio in (1811,1812):
        folder=BOX/'runs'/f'demo_{radio}'/str(radio)/'output'
        assert (folder/'run.json').exists(),'fit audit must not create new demonstrations'
        parts.append(study.base.records(folder)[0])
    data={k:torch.cat([v[k] for v in parts]) for k in parts[0]};del parts
    fits={}
    for seed in (73,137):
        fits[f'{seed}_bc']=study.load(ROOT/f'init_{seed}/fit_48.json')
        for arm in ('raw','history'):
            net=study.Net(arm=='history');net.load_state_dict(torch.load(ROOT/f'{seed}_{arm}/u32.pt',weights_only=True))
            fits[f'{seed}_{arm}_u32']=study.fit_report(net,data)
    study.save(target,fits);study.save(meta,manifest)
    return fits


def main():
    started=time.time();jobs=study.load(ROOT/'full_jobs.json');done=study.load(ROOT/'full_completion.json')
    assert not done['failures'] and done['completed']==done['expected']==len(jobs)
    registration=study.load(ROOT/'registration.json')
    frozen={str(ROOT/'PROTOCOL.md'):registration['protocol_sha256'],
            str(BOX/'ResourceRL.exe'):registration['executable_sha256'],
            str(study.base.prior.cost.ROOT/'inputs.json'):registration['input_sha256']}
    for group in ('sources','scripts'):
        frozen.update({str(study.REPO/k):v for k,v in registration[group].items()})
    assert all(study.HASH(Path(p))==h for p,h in frozen.items()),'registered protocol, source or input changed'
    common={x['seed']:Path(x['out']) for x in jobs if x['roles']==['common_reference']}
    roles={};summaries={};flowrows=[];pairrows=[];changes=[];arithmetic={}
    for radio in (1811,1812):
        original=study.base.prior.ROOT/str(radio)/'continuous'
        summary,f,p,c=audit.compare(f'common_vs_original_{radio}',radio,original,common[radio],details=True)
        arithmetic[str(radio)]=summary;flowrows+=f;pairrows+=p;changes+=c
    for job in jobs:
        if job['roles']==['common_reference']:continue
        label=job['label'];radio=job['seed'];out=Path(job['out']);original=study.base.prior.ROOT/str(radio)/'continuous'
        primary,f,p,c=audit.compare(label,radio,common[radio],out,details=True)
        previous,f0,p0,c0=audit.compare(label+'_vs_original',radio,original,out,details=True)
        protection=study.union_protection(audit,original,common[radio],out)
        endpoints=audit.ends(out)
        assert len(endpoints)==3786395 and primary['normal']['generated']==3786330
        g=audit.binary(out,'widths.bin',WIRE)
        tables=study.CAPS.numpy();width=g['width'].astype(int);extra=(g['gateway']<2)*5
        cap=np.maximum(0,tables[g['mcs'].astype(int),width]-extra)
        before=np.maximum(0,tables[g['mcs'].astype(int),width-1]-extra)
        assert (cap==g['cap']).all(),'capacity account differs'
        dominated=(width>1)&(before>=g['cap'])
        assert not dominated.any(),'service decoder allocated a redundant width'
        del cap,before,g
        sums=dict(primary=primary,original=previous,union_protection=protection,roles=job['roles'],
                  seconds=job['seconds'],counts=job['counts'],no_dominated_width=True)
        summaries[label]=sums;flowrows+=f+f0;pairrows+=p+p0;changes+=c+c0
        for role in job['roles']:roles[f'{role}_{radio}']=label
    study.save(ROOT/'full_summary.json',summaries);study.save(ROOT/'common_arithmetic.json',arithmetic)
    audit.csvsave('full_flows.csv',flowrows);audit.csvsave('full_pairs.csv',pairrows);audit.csvsave('changed_messages.csv',changes)
    representation={};learning={};extra_changes=[]
    by_label={x['label']:Path(x['out']) for x in jobs}
    for seed in (73,137):
        for radio in (1811,1812):
            raw=by_label[roles[f'{seed}_raw_{radio}']];hist=by_label[roles[f'{seed}_history_{radio}']];bc=by_label[roles[f'{seed}_bc_{radio}']]
            key=f'{seed}_{radio}'
            s,_,_,c=audit.compare(key+'_history_vs_raw',radio,raw,hist,details=True)
            representation[key]=s;extra_changes+=c
            for arm,candidate in [('raw',raw),('history',hist)]:
                s,_,_,c=audit.compare(f'{key}_{arm}_vs_bc',radio,bc,candidate,details=True)
                learning[f'{key}_{arm}']=s;extra_changes+=c
    study.save(ROOT/'representation_pairs.json',representation);study.save(ROOT/'learning_pairs.json',learning)
    audit.csvsave('method_changed_messages.csv',extra_changes)
    labels=[];total_decisions=0;total_episodes=0;numeric=[];initial=[]
    for seed in (73,137):
        raw0=study.load(ROOT/f'{seed}_raw/u00_evaluation.json')
        hist0=study.load(ROOT/f'{seed}_history/u00_evaluation.json')
        assert study.HASH(ROOT/f'{seed}_raw/u00.bin')==study.HASH(ROOT/f'{seed}_history/u00.bin')
        for r,h in zip(raw0,hist0):
            assert r['seed']==h['seed']
            for name in ('receipts.bin','widths.bin','costs.csv','radio_costs.csv'):
                assert study.HASH(Path(r['out'])/name)==study.HASH(Path(h['out'])/name),'different common initialization behavior'
            initial.append(dict(seed=seed,radio=r['seed'],identical=True))
        for arm in ('raw','history'):
            train=study.load(ROOT/f'{seed}_{arm}'/'training.json')
            assert len(train)==32
            for update in train:
                total_decisions+=update['decisions']
                for m in update['runs']:
                    folder=BOX/'runs'/m['label']/str(m['seed'])/'output';x=audit.ends(folder)
                    use=x['born']>=max(.5,m['start'])*1e9
                    expected=int((use&~audit.timely(x)).sum())
                    assert expected==m['counts']['deadline_misses'],(m['label'],expected,m['counts']['deadline_misses'])
                    total_episodes+=1
                    labels.append(dict(label=m['label'],expected=expected,recorded=m['counts']['deadline_misses']))
            net=study.Net(arm=='history')
            net.load_state_dict(torch.load(ROOT/f'{seed}_{arm}/u31.pt',weights_only=True))
            for radio in (1811,1812):
                folder=BOX/'runs'/f'{seed}_{arm}_u32_{radio}'/str(radio)/'output'
                data,d=study.base.records(folder);n=min(1024,len(d))
                data=study.base.slice_data(data,torch.arange(n))
                with torch.no_grad():lp,_,_=study.base.probability(net,data)
                error=float(np.max(abs(lp.numpy()-d['logp'][:n])))
                assert error<2e-5,(seed,arm,radio,error)
                numeric.append(dict(seed=seed,arm=arm,radio=radio,count=n,logp_error=error))
    audit.csvsave('training_label_audit.csv',labels)
    selected=study.load(ROOT/'validation.json');upgrade={}
    minutes=68524.474273201/60
    for seed in (73,137):
        for arm in ('raw','history'):
            role=f'{seed}_{arm}';cases=[]
            for radio in (1811,1812):
                result=summaries[roles[f'{role}_{radio}']];primary=result['primary'];protection=result['union_protection']
                saved=-primary['resource_delta']['PUSCH_PRB_symbols_granted']
                cases.append(dict(radio=radio,protection=protection,area_saved=saved,
                    full_width_equivalents_per_minute=saved/1272/minutes,
                    pass_case=protection['displaced']==protection['pair_displaced']==0 and primary['normal']['unsent']==0 and saved>0))
            upgrade[role]=dict(selected_update=selected[role]['selected_update'],cases=cases,
                quality_resource_pass=all(x['pass_case'] for x in cases) and np.mean([x['full_width_equivalents_per_minute'] for x in cases])>=1)
    complete=study.load(ROOT/'pipeline_completion.json')
    result=dict(registered_wall_budget=7200,actual_pipeline_seconds=complete['finished_epoch']-registration['registered_epoch'],
        episodes=total_episodes,decisions=total_decisions,full_runs=len(jobs),policy_runs=len(summaries),
        all_deadline_labels_checked=True,frozen_files_verified=len(frozen),trained_probability_checks=numeric,initial_behavior_checks=initial,audit_seconds=time.time()-started,
        upgrade=upgrade,source_hash=study.HASH(Path(__file__)),roles=roles,
        data_role='previously examined development source; not independent confirmation')
    assert total_episodes==256 and result['actual_pipeline_seconds']<7200
    checkpoint_fit()
    result['audit_seconds']=time.time()-started
    study.save(ROOT/'execution_summary.json',result)
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    if '--fit-only' in sys.argv:
        print(json.dumps(checkpoint_fit(),ensure_ascii=False,indent=2))
    else:main()
