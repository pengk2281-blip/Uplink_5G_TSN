from pathlib import Path
import json
BASE=Path(__file__).resolve().parents[1]

def main():
    old=BASE/'research/mainline_signed_cache_marshal_adapter_v1'
    new=BASE/'research/mainline_signed_cache_marshal_adapter_v1_1';new.mkdir(exist_ok=False)
    for p in sorted(old.glob('*.py')):
        t=p.read_text(encoding='utf-8').replace('mainline_signed_cache_marshal_adapter_v1','mainline_signed_cache_marshal_adapter_v1_1').replace('MAINLINE_SIGNED_CACHE_MARSHAL_ADAPTER_V1_PROTOCOL','MAINLINE_SIGNED_CACHE_MARSHAL_ADAPTER_V1_1_PROTOCOL')
        if p.name=='checks.py':
            t=t.replace('from .controls import controls','from .controls import controls as extra_cache_controls')
            t=t.replace('        controls(obj,names,label)','        extra_cache_controls(obj,names,label)')
        if p.name=='common.py':t=t.replace('mainline_signed_cache_marshal_adapter_bootstrap_v1.py','mainline_signed_cache_marshal_adapter_bootstrap_v1_1.py')
        with (new/p.name).open('x',encoding='utf-8') as f:f.write(t)
    c=json.loads((BASE/'configs/mainline_signed_cache_marshal_adapter_v1.json').read_text(encoding='utf-8'))
    c.update(id='MAINLINE-SIGNED-CACHE-MARSHAL-ADAPTER-v1.1',
        parents=['r20_6g_tsn/artifacts/mainline_signed_cache_marshal_adapter_setup_closure_v1/delivery_manifest.json'],
        setup_change='imported extra controls callable alias only',cost_remeasured=False)
    with (BASE/'configs/mainline_signed_cache_marshal_adapter_v1_1.json').open('x',encoding='utf-8') as f:json.dump(c,f,ensure_ascii=False,indent=2)
    t=(BASE/'docs/MAINLINE_SIGNED_CACHE_MARSHAL_ADAPTER_V1_PROTOCOL.md').read_text(encoding='utf-8')
    t=t.replace('接入预检v1','接入预检v1.1')+'\n首版同名列表覆盖控制函数失败已独立封存；本版只给导入函数加别名，数值、路由和门槛不改。新登记一次，不重测成本，不续跑旧版。\n'
    with (BASE/'docs/MAINLINE_SIGNED_CACHE_MARSHAL_ADAPTER_V1_1_PROTOCOL.md').open('x',encoding='utf-8') as f:f.write(t)

if __name__=='__main__':main()
