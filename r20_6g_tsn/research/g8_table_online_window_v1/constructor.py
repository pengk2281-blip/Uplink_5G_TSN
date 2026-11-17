import json
from time import monotonic
from ..g8_table_constructor_v1_1.constructor import Constructor as Base

class Constructor(Base):
    def __init__(self,*args,shared_since,**kwargs):
        self.shared_since=shared_since;self.frozen_shared_since=shared_since;super().__init__(*args,**kwargs)
    def clock(self):
        if self.shared_since!=self.frozen_shared_since:raise ValueError('shared solver clock changed')
        if monotonic()>=self.end:raise TimeoutError('registered worker deadline')
        if monotonic()>=self.shared_since+7200:raise TimeoutError('shared solver deadline')
    def solve(self):
        # Base native binding is intercepted locally without changing its Adapter identity.
        from unittest.mock import patch
        from ..g8_table_constructor_v1_1 import constructor as provider
        original=provider.call
        def observed(backend,*a,**kw):
            self.clock();start=monotonic();before=int(a[11]);result=original(backend,*a,**kw)
            with (self.leaf/'native_events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(dict(mode_before=before,mode_after=int(a[11]),iteration=int(a[10]),seconds=monotonic()-start),ensure_ascii=False)+'\n')
            self.clock();return result
        self.leaf.mkdir(parents=True,exist_ok=True)
        with patch.object(provider,'call',observed):return super().solve()
