"""Fresh entrance after the sealed configuration-transmission failure."""
import json
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]

def main():
    old=BASE/'research/mainline_budget_sensitivity_trial_v1';new=BASE/'research/mainline_budget_sensitivity_trial_v1_1'
    new.mkdir(exist_ok=False)
    for file in old.glob('*.py'):
        s=file.read_text(encoding='utf-8').replace('mainline_budget_sensitivity_trial_v1.runtime','mainline_budget_sensitivity_trial_v1_1.runtime')
        if file.name=='common.py':
            s=s.replace("artifacts/mainline_budget_sensitivity_entrance_v1'","artifacts/mainline_budget_sensitivity_entrance_v1_1'")
            s=s.replace("artifacts/mainline_budget_sensitivity_trial_v1'","artifacts/mainline_budget_sensitivity_trial_v1_1'")
            s=s.replace("configs/mainline_budget_sensitivity_trial_v1.json'","configs/mainline_budget_sensitivity_trial_v1_1.json'")
            s=s.replace('MAINLINE_BUDGET_SENSITIVITY_TRIAL_V1_PROTOCOL.md','MAINLINE_BUDGET_SENSITIVITY_TRIAL_V1_1_PROTOCOL.md')
            s=s.replace("BASE/'research/mainline_budget_sensitivity_bootstrap_v1.py'","BASE/'research/mainline_budget_sensitivity_bootstrap_v1_1.py'")
            s=s.replace("    files=[PLAN", "    closure=BASE/'artifacts/mainline_budget_sensitivity_setup_closure_v1/delivery_manifest.json'\n    cm=read(closure);verify(cm['bindings'],cm['external']);m['bindings'].update(cm['bindings'])\n    files=[closure,PLAN")
        if file.name=='constructor.py':
            s=s.replace('class TrialConstructor',"from unittest.mock import patch\nfrom .common import settings,configuration\nfrom ..mainline_constraint_representation_adapter_v1 import constructor as representation\n\nclass TrialConstructor")
            s=s.replace('        super().__init__(*a,**k)',"        configuration()\n        with patch.object(representation,'settings',settings):super().__init__(*a,**k)")
        (new/file.name).write_text(s,encoding='utf-8')
    p=json.loads((BASE/'configs/mainline_budget_sensitivity_trial_v1.json').read_text(encoding='utf-8'))
    p.update(id='MAINLINE-BUDGET-SENSITIVITY-v1.1',entrance_failure_preserved=True,
        source_settings_patch_scope='RepresentationConstructor initialization only, full new config equality retained')
    (BASE/'configs/mainline_budget_sensitivity_trial_v1_1.json').write_text(json.dumps(p,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    protocol=(BASE/'docs/MAINLINE_BUDGET_SENSITIVITY_TRIAL_V1_PROTOCOL.md').read_text(encoding='utf-8')
    protocol=protocol.replace('前瞻登记v1','前瞻登记v1.1')
    protocol+='\n## 配置传递入口修复\n\nv1入口在真实求解/研究checkpoint读取前因底层仍比较120秒配置而拒绝，旧失败另行封存。v1.1仅在新构造器初始化范围，将原完整配置比较的来源指向本次已冻结配置；比较本身保留，退出立即恢复原来源。worker、外部监督和构造器均180秒；数值方法与所有安全门槛保持。不是已执行科学试验的重试。\n'
    (BASE/'docs/MAINLINE_BUDGET_SENSITIVITY_TRIAL_V1_1_PROTOCOL.md').write_text(protocol,encoding='utf-8')
    print(dict(fresh_version_created=True,old_failure_preserved=True,research_executed=False))

if __name__=='__main__':main()
