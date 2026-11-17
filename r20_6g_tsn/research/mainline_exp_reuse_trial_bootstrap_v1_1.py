"""New entrance registration; fix only comparison with the sealed JSON plan."""
from pathlib import Path
import json
BASE=Path(__file__).resolve().parents[1]

def main():
    old=BASE/'research/mainline_exp_reuse_trial_v1';new=BASE/'research/mainline_exp_reuse_trial_v1_1';new.mkdir(exist_ok=False)
    for p in sorted(old.glob('*.py')):
        t=p.read_text(encoding='utf-8').replace('mainline_exp_reuse_trial_v1','mainline_exp_reuse_trial_v1_1')
        t=t.replace('mainline_exp_reuse_trial_entrance_v1','mainline_exp_reuse_trial_entrance_v1_1')
        t=t.replace('MAINLINE_EXP_REUSE_TRIAL_V1_PROTOCOL','MAINLINE_EXP_REUSE_TRIAL_V1_1_PROTOCOL')
        if p.name=='checks.py':t=t.replace("er['plan']==obj.plan['exp_reuse']", "er['plan']==read(ADAPTER/'implementation_checks.json')['cases'][0]['exp_reuse']")
        elif p.name=='common.py':
            t=t.replace("m=read(p);verify(m['bindings'],m['external'])", "m=read(p);verify(m['bindings'],m['external'])\n    closure=BASE/'artifacts/mainline_exp_reuse_entrance_closure_v1/delivery_manifest.json'\n    cm=read(closure);verify(cm['bindings'],cm['external'])\n    for key,value in m['bindings'].items():\n        if cm['bindings'].get(key)!=value:raise ValueError('closure/adapter binding conflict')\n    m=cm")
            t=t.replace('files=[PLAN,PROTO,p,',"files=[PLAN,PROTO,p,closure,BASE/'research/mainline_exp_reuse_trial_bootstrap_v1_1.py',")
        with (new/p.name).open('x',encoding='utf-8') as f:f.write(t)
    c=json.loads((BASE/'configs/mainline_exp_reuse_trial_v1.json').read_text(encoding='utf-8'))
    c.update(id='MAINLINE-EXP-REUSE-FINITE-TRIAL-v1.1',setup_fix='only compare archived plan with sealed JSON plan; old entrance closed; no numeric change')
    with (BASE/'configs/mainline_exp_reuse_trial_v1_1.json').open('x',encoding='utf-8') as f:json.dump(c,f,ensure_ascii=False,indent=2)
    t=(BASE/'docs/MAINLINE_EXP_REUSE_TRIAL_V1_PROTOCOL.md').read_text(encoding='utf-8').replace('验证 v1','验证 v1.1')
    t+='\n前次v1入口因precision tuple→JSON list直接比较失败，在真实登记前关闭。v1.1不重试旧入口，仅用已封存适配器完整JSON plan作为归档比较参考；数值算法及全部门槛/预算不变。新入口和试验独立一次登记。\n'
    with (BASE/'docs/MAINLINE_EXP_REUSE_TRIAL_V1_1_PROTOCOL.md').open('x',encoding='utf-8') as f:f.write(t)

if __name__=='__main__':main()
