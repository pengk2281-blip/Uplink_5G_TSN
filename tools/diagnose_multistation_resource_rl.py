"""Read-only explanation of the registered run; never changes a policy."""
import numpy as np
import torch
from tools import run_multistation_resource_rl as r
from tools import audit_multistation_resource_rl as audit


def main():
    torch.set_num_threads(2)
    data=[]
    for radio in (1811,1812):
        d,_=r.records(r.BOX/f'runs/demo_{radio}/{radio}/output');data.append(d)
    data={k:torch.cat([d[k] for d in data]) for k in data[0]}
    selected=r.load(r.ROOT/'validation.json');fits={}
    for seed in (73,137):
        models=[('bc',False,r.ROOT/f'init_{seed}/bc.pt')]
        for arm in ('raw','history'):
            u=selected[f'{seed}_{arm}']['selected_update']
            if u:models.append((f'{arm}_selected_u{u:02d}',arm=='history',r.ROOT/f'{seed}_{arm}/u{u:02d}.pt'))
            models.append((f'{arm}_u32',arm=='history',r.ROOT/f'{seed}_{arm}/u32.pt'))
        for name,extra,path in models:
            net=r.Net(extra);net.load_state_dict(torch.load(path,weights_only=True));net.eval()
            actions=[];widths=[]
            with torch.no_grad():
                for index in torch.arange(len(data['action'])).split(1024):
                    b=r.slice_data(data,index)
                    logits,_,w=net(b['raw'],b['extra'],b['mask'],b['action'],b['low'],b['high'])
                    actions.append(logits.argmax(1).numpy());widths.append(w.argmax(1).numpy()+1)
            a=np.concatenate(actions);w=np.concatenate(widths);ta=data['action'].numpy();tw=data['width'].numpy()+1
            grant=ta!=34;stop=~grant;delta=w[grant]-tw[grant]
            fits[f'{seed}_{name}']=dict(decisions=len(ta),teacher_grants=int(grant.sum()),teacher_stops=int(stop.sum()),
                exact_gateway_position_pct=float(100*np.mean(a==ta)),
                gateway_when_teacher_grants_pct=float(100*np.mean(a[grant]//2==ta[grant]//2)),
                stop_recall_pct=float(100*np.mean(a[stop]==34)),
                stop_instead_of_teacher_grant_pct=float(100*np.mean(a[grant]==34)),
                exact_width_given_teacher_action_pct=float(100*np.mean(delta==0)),
                narrower_given_teacher_action_pct=float(100*np.mean(delta<0)),
                wider_given_teacher_action_pct=float(100*np.mean(delta>0)),
                width_mean_absolute_error=float(np.mean(abs(delta))),width_mean_error=float(np.mean(delta)),
                width_absolute_error_p95=float(np.quantile(abs(delta),.95)))
    # Separate evaluator convention from observed outcomes; equality to the
    # wave deadline would require a stricter training label than <=.
    equal=0;rollouts=0;miss_mismatches=[];training_counts={}
    for seed in (73,137):
        for arm in ('raw','history'):
            key=f'{seed}_{arm}';logs=r.load(r.ROOT/key/'training.json')
            assert len(logs)==32
            training_counts[key]=dict(updates=len(logs),episodes=sum(len(z['runs']) for z in logs),
                decisions=sum(z['decisions'] for z in logs),generated_messages=sum(z['generated_messages'] for z in logs),
                misses=sum(z['misses'] for z in logs),epoch_counts=[z['epochs'] for z in logs])
            for z in logs:
                for run in z['runs']:
                    out=r.BOX/'runs'/run['label']/str(run['seed'])/'output'
                    a=np.fromfile(out/'receipts.bin',dtype=r.END);normal=a['born']>=max(.5,z['start'])*1e9
                    equal+=int(((a['flow']>=48)&(a['end']==a['due'])).sum());rollouts+=1
                    count=int((normal&~audit.timely(a)).sum())
                    if count!=run['counts']['deadline_misses']:miss_mismatches.append(dict(label=run['label'],endpoint=count,label_count=run['counts']['deadline_misses']))
    r.save(r.ROOT/'training_diagnostics.json',dict(teacher_state_fit=fits,training_counts=training_counts,
        exact_wave_deadline_equalities=equal,audited_training_rollouts=rollouts,deadline_label_mismatches=miss_mismatches,
        limitation='Teacher-state fit uses demonstration states; it is not a generalization test or a causal action intervention.'))
    print(dict(fits=fits,exact_equalities=equal,label_mismatches=miss_mismatches),flush=True)


if __name__=='__main__':main()
