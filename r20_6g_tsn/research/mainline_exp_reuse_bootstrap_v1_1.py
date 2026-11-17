"""Prepare a fresh registration with the sole missing constant import fixed."""
from pathlib import Path
import json
BASE=Path(__file__).resolve().parents[1]

def main():
    old=BASE/'research/mainline_exp_reuse_preflight_v1';new=BASE/'research/mainline_exp_reuse_preflight_v1_1'
    new.mkdir(exist_ok=False)
    for p in sorted(old.glob('*.py')):
        t=p.read_text(encoding='utf-8').replace('mainline_exp_reuse_preflight_v1','mainline_exp_reuse_preflight_v1_1').replace('MAINLINE_EXP_REUSE_PREFLIGHT_V1_PROTOCOL','MAINLINE_EXP_REUSE_PREFLIGHT_V1_1_PROTOCOL')
        if p.name=='common.py':
            t=t.replace("files=[p,PLAN,PROTO,*sorted(Path(__file__).parent.glob('*.py'))]", "files=[p,PLAN,PROTO,*sorted(Path(__file__).parent.glob('*.py')),BASE/'research/mainline_exp_reuse_bootstrap_v1_1.py']")
        if p.name=='difference.py':t='from ..mainline_baseline_risk_cache_v1.numeric import KINDS\n'+t
        if p.name=='bootstrap.py':t=t.replace("imports='from decimal", "imports='from ..mainline_baseline_risk_cache_v1.numeric import KINDS\\nfrom decimal")
        with (new/p.name).open('x',encoding='utf-8') as f:f.write(t)
    cfg=json.loads((BASE/'configs/mainline_exp_reuse_preflight_v1.json').read_text(encoding='utf-8'))
    cfg.update(id='MAINLINE-EXP-REUSE-SYNTHETIC-v1.1',parent='r20_6g_tsn/artifacts/mainline_exp_reuse_setup_closure_v1/delivery_manifest.json',
               setup_fix='only add frozen KINDS import; numerical candidate identical; no old retry')
    with (BASE/'configs/mainline_exp_reuse_preflight_v1_1.json').open('x',encoding='utf-8') as f:json.dump(cfg,f,ensure_ascii=False,indent=2)
    t=(BASE/'docs/MAINLINE_EXP_REUSE_PREFLIGHT_V1_PROTOCOL.md').read_text(encoding='utf-8')
    t=t.replace('预检 v1','预检 v1.1')+'\n此前v1因缺失固定KINDS导入在首输入、候选exp之前停止；已独立封存，不重试。v1.1仅补全导入，数值实现及原预注册语义/成本/预算要求不变。\n'
    with (BASE/'docs/MAINLINE_EXP_REUSE_PREFLIGHT_V1_1_PROTOCOL.md').open('x',encoding='utf-8') as f:f.write(t)

if __name__=='__main__':main()
