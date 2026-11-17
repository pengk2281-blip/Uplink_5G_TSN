"""New immutable adapter package; all old sources remain byte-for-byte sealed."""
from pathlib import Path
import json
BASE=Path(__file__).resolve().parents[1]

def main():
    old=BASE/'research/mainline_exp_reuse_adapter_v1_1'
    new=BASE/'research/mainline_signed_cache_marshal_adapter_v1';new.mkdir(exist_ok=False)
    for p in sorted(old.glob('*.py')):
        if p.name=='constructor.py':continue
        t=p.read_text(encoding='utf-8').replace('mainline_exp_reuse_adapter_v1_1','mainline_signed_cache_marshal_adapter_v1').replace('MAINLINE_EXP_REUSE_ADAPTER_V1_1_PROTOCOL','MAINLINE_SIGNED_CACHE_MARSHAL_ADAPTER_V1_PROTOCOL')
        if p.name=='common.py':
            at="    closed=read(BASE/'artifacts/mainline_exp_reuse_plan_review_v1/decision.json')"
            extra="    cost=read(BASE/'artifacts/mainline_signed_cache_marshal_preflight_v1/decision.json')\n    if not cost['constructor_integration_preflight_allowed']:raise PermissionError('new cache cost preflight required')\n"
            assert at in t;t=t.replace(at,extra+at)
            t=t.replace("BASE/'research/mainline_exp_reuse_adapter_bootstrap_v1_1.py'", "BASE/'research/mainline_signed_cache_marshal_adapter_bootstrap_v1.py'")
        elif p.name=='checks.py':
            t=t.replace("from .constructor import ExpReuseConstructor", "from .constructor import CacheMarshalConstructor as ExpReuseConstructor\nfrom .controls import controls")
            at="        row.update(exp_reuse=deepcopy(obj.exp_record)"
            extra="        controls(obj,names,label)\n        row['cache_marshal']=deepcopy(obj.cache_record)\n        row['cache_serializations']=obj.cache_serializations\n"
            assert at in t;t=t.replace(at,extra+at)
        elif p.name=='review.py':
            t=t.replace("from .constructor import ExpReuseConstructor", "from .constructor import CacheMarshalConstructor as ExpReuseConstructor\nfrom .controls import independent_controls,source_control")
            at="    rng=torch.random.get_rng_state().clone()"
            t=t.replace(at,"    source_control(names)\n"+at)
            at="            assert snapshot(l).fingerprint()==before"
            assert at in t;t=t.replace(at,"            independent_controls(obj,names,variant)\n"+at)
            t=t.replace("status='EXP_REUSE_JSON_ADAPTER_PREFLIGHT_PASSED_RESEARCH_NOT_REGISTERED'", "status='SIGNED_CACHE_MARSHAL_ADAPTER_PREFLIGHT_PASSED_RESEARCH_NOT_REGISTERED'")
            t=t.replace('finite_original18_trial_registration_allowed=False,future_trial_requires_new_compute_evidence=True', 'finite_original18_trial_registration_allowed=True,new_compute_preflight_passed=True')
            start=t.index("    lines=['# 同参指数复用")
            finish=t.index("    with (OUT/'RESULTS.md')",start)
            t=t[:start]+'''    cost=read(BASE/'artifacts/mainline_signed_cache_marshal_preflight_v1/decision.json')
    lines=['# 完整缓存原生序列化：构造器接入预检','',
        f'**主检查{p["checks"]}项、独立检查{len(names)}项通过，真实试验尚未登记。**','',
        f'六组原九状态输入12点全部值/J、全部2305列逐位保持。三组不同四状态输入自动微分最大差{maximum:.3e}。五个受控事务分支实际创建新构造器；无编译数值求解。','',
        '新增协作继承节点仅替换SignedConstructor.bound中完整缓存摘要的序列化实现。源码AST、完整方法解析顺序核对，原父层次均保留且仅跳过被精确复制的旧signed bound一次。缓存创建摘要、布局、完整源绑定、基线、风险、内余量、后端及最终证书保持；不修改原模块或全局marshal。','',
        '原生writer与ABI/源码/方法身份及JSON稳定完整plan往返核对。新增字段、末行末列、key、明细、dtype/shape、写入式及函数身份反例通过；每次重读全部缓存，无指纹缓存或抽样。追加signed_cache_binding计时覆盖实际完整缓存检查，日志控制复核。','',
        f'父两规模合成成本比例{cost["ratios"]}，本轮不重测。这里只证明接入与保护检查，真实总成本和超时解除未知。明确复用旧合成控制与原数值参考，另做不同fixture、图/自动微分与独立源码路由复核。','',
        '允许依据新计算候选另行登记原18顺序、120/300/5400秒和原资源预算的有限验证；旧停止试验不恢复、不补齐。此前2/18不能合并为本次证书。研究checkpoint读取/求解/新参数点/训练/发布/保存均0，训练、40位置窗口、8C-5及V3关闭。','']
''' +t[finish:]
        elif p.name=='bridge.py':
            t=t.replace('from .constructor import ExpReuseConstructor','from .constructor import CacheMarshalConstructor as ExpReuseConstructor')
        with (new/p.name).open('x',encoding='utf-8') as f:f.write(t)
    constructor='''"""Insert one cooperative bound node; frozen ancestor methods remain intact."""
from copy import deepcopy
from pathlib import Path
from .common import sha
from ..mainline_exp_reuse_adapter_v1_1.constructor import ExpReuseConstructor
from ..mainline_signed_risk_adapter_v1.constructor import SignedConstructor,tree_digest
from ..mainline_native_guidance_adapter_v1.constructor import NativeConstructor
from ..mainline_behavior_repair_trial_v1.transaction import digest
from ..mainline_signed_cache_marshal_preflight_v1 import numeric

class CacheSignedConstructor(SignedConstructor):
    def bound(self,post_solver=False):
        NativeConstructor.bound(self,post_solver=post_solver)
        if hasattr(self,'signed_layout') and (tree_digest(self.signed_layout)!=self.signed_layout_hash or self.signed_layout_hash!=self.plan['signed_risk']['layout_hash']):raise ValueError('signed layout changed')
        for v in (self.signed_cache,self.signed_J_cache):
            if v is not None and self.full_cache_hash(v)!=v['hash']:raise ValueError('signed cache changed')

class CacheMarshalConstructor(ExpReuseConstructor,CacheSignedConstructor):
    def __init__(self,*a,**k):
        self.cache_ready=False;self.cache_serializations=0
        self.cache_functions=(numeric.root,numeric.cache_hash,CacheSignedConstructor.bound,CacheMarshalConstructor.full_cache_hash)
        files=[Path(__file__),Path(numeric.__file__)]
        self.cache_record=dict(algorithm='complete-signed-cache-marshal2-native128-v1',
            sources={str(p.resolve()):sha(p) for p in files},complete_cache_each_check=True,
            prefix_and_token_unchanged=True,fingerprint_cached=False,layout_hash_unchanged=True,
            creation_digest_unchanged=True,all_parent_layers_retained=True,global_marshal_changed=False,
            observer_stage='signed_cache_binding')
        self.cache_check(full_files=True)
        super().__init__(*a,**k)
        self.plan['cache_marshal']=deepcopy(self.cache_record);self.plan_hash=digest(self.plan)
        self.cache_ready=True;self.bound()

    def cache_check(self,full_files=False):
        if (numeric.root,numeric.cache_hash,CacheSignedConstructor.bound,CacheMarshalConstructor.full_cache_hash)!=self.cache_functions:
            raise ValueError('full cache function identity changed')
        if self.cache_ready and self.plan.get('cache_marshal')!=self.cache_record:raise ValueError('cache marshal plan changed')
        if full_files:
            for p,h in self.cache_record['sources'].items():
                if sha(Path(p))!=h:raise ValueError('cache source changed')

    def full_cache_hash(self,value):
        def calculate():
            answer=numeric.cache_hash(value,self.marshal_writer)
            self.cache_serializations+=1
            return answer
        return self.observer.call('signed_cache_binding',calculate)

    def bound(self,post_solver=False):
        self.cache_check()
        return super().bound(post_solver=post_solver)

    def solve(self):
        self.cache_check(full_files=True)
        try:return super().solve()
        finally:self.cache_check(full_files=True)

    def describe(self):
        return dict(super().describe(),cache_marshal=deepcopy(self.cache_record),cache_serializations=self.cache_serializations)
'''
    with (new/'constructor.py').open('x',encoding='utf-8') as f:f.write(constructor)
    c=json.loads((BASE/'configs/mainline_exp_reuse_adapter_v1_1.json').read_text(encoding='utf-8'))
    c.update(id='MAINLINE-SIGNED-CACHE-MARSHAL-ADAPTER-v1',
        parents=['r20_6g_tsn/artifacts/mainline_signed_cache_marshal_preflight_v1/delivery_manifest.json'],
        numeric_candidate_changed=False,new_serialization_candidate=True,preflight_seconds=240,review_seconds=240)
    with (BASE/'configs/mainline_signed_cache_marshal_adapter_v1.json').open('x',encoding='utf-8') as f:json.dump(c,f,ensure_ascii=False,indent=2)

if __name__=='__main__':main()
