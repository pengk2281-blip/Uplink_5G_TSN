from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
import gzip
import json
from copy import deepcopy

from ..g8_three_arm_mvp_v1.core import BASE,ROOT,read,write,sha
from ..g8_legal_choice_review_v1.run import from_packets

OUT=BASE/'artifacts/g8_rl_real_interface_v1'
PROTO=BASE/'docs/G8_RL_REAL_INTERFACE_V1_PROTOCOL.md'
OLD=BASE/'artifacts/g8_load_drift_preflight_v1/tapes.json'
S0=BASE/'artifacts/g8_rl_frontier_v1'
KEYS=('time_excess','average_excess','worst_flow_miss','on_time_ratio','satisfied_ratio','business_J')


def fresh(tape,index):
    t=deepcopy(tape);t['id']=f'development/RL-S1-independent/{index}'
    uu={p['packet_id']:[int.from_bytes(sha256(f'G8-RL-S1-environment|20261015|{index}|{p["packet_id"]}|{a}'.encode()).digest()[:8],'big')
                        for a in (0,1)] for p in t['packets']}
    t['private_TB_outcomes']={pid:[u>=(1<<64)//10 for u in vals] for pid,vals in uu.items()}
    t['classification']='new independent development pilot; same packets and physical scenario'
    return t,uu


def store(path,tr):
    path.parent.mkdir(parents=True,exist_ok=True)
    with gzip.open(path,'xt',encoding='utf-8',compresslevel=1) as stream:
        json.dump(tr,stream,ensure_ascii=False,separators=(',',':'),allow_nan=False)


def load(path):
    if Path(path).suffix=='.gz':
        with gzip.open(path,'rt',encoding='utf-8') as stream:return json.load(stream)
    return read(path)


def record(group,index,method,path,reused=False):
    tr=load(path);values=from_packets(tr['packet_outcomes'],tr['metrics'])
    return dict(group=group,index=index,method=method,path=path.relative_to(ROOT).as_posix(),sha256=sha(path),
        reused=reused,values={k:values[k] for k in KEYS},seconds=tr['seconds'])
