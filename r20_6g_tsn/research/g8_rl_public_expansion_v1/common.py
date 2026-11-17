from pathlib import Path
from fractions import Fraction as F
from ..g8_rl_real_interface_v1.common import BASE,ROOT,read,write,sha,store,load,KEYS
from ..g8_public_contract_rule_v1.run import rational

OUT=BASE/'artifacts/g8_rl_public_expansion_v1'
SOURCE=BASE/'artifacts/g8_rl_real_interface_v1'
PROTO=BASE/'docs/G8_RL_PUBLIC_EXPANSION_V1_PROTOCOL.md'
REPORT=BASE/'docs/G8_RL_PUBLIC_EXPANSION_FINDINGS_20261015.md'


def request(row,decision,start,horizon):
    data={k:row[k] for k in ('tick','observation','context','history','actions','legal')}
    data.update(decision=decision,baseline_action=row.get('baseline_action',row['action']),
                window_slot=decision-start,public_session_end=horizon)
    return data
