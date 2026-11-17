"""Actual released payloads cross a JSON boundary before causal consumption."""
import json
from dataclasses import asdict
from ...structured_rl.observer import CausalObserver,PublicPacket,ReleasedReport,Outcome
from ..stage8c4h.runtime import IncrementalObserver
from ..g8_rl_unified_acceptance_v1.core import terminal_costs
from .common import sha256

def decode_report(body):
    assert set(body)=={'flow_id','start','end','release','unavailable_ticks','outcomes','first_missed_deadline','last_timely_delivery'}
    r=dict(body);r['outcomes']=tuple(Outcome(**x) for x in r['outcomes'])
    return ReleasedReport(**r)

class WireObserver(IncrementalObserver):
    """Holds only public contracts/model, generated metadata, TX/ACK and reports."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.wire=[]
    def register_generated(self,packet,now):
        assert isinstance(packet,PublicPacket)
        message=json.dumps(asdict(packet),sort_keys=True,separators=(',',':'))
        restored=PublicPacket(**json.loads(message))
        super().register_generated(restored,now)
        self.wire.append(dict(kind='generated',tick=now,payload=message))
    def accept_released(self,report,now):
        assert isinstance(report,ReleasedReport)
        message=json.dumps(asdict(report),sort_keys=True,separators=(',',':'))
        restored=decode_report(json.loads(message))
        super().accept_released(restored,now)
        self.wire.append(dict(kind='released',tick=now,payload=message))
    def terminal(self,horizon):
        # Independent consumer replays only actual serialized registration/report messages.
        replay=CausalObserver(tuple(self.contracts.values()),self.model,self.settings)
        previous=-1;reports=registrations=0
        for item in self.wire:
            assert item['tick']>=previous;previous=item['tick'];body=json.loads(item['payload'])
            if item['kind']=='generated':
                replay.register_generated(PublicPacket(**body),item['tick']);registrations+=1
            else:
                assert item['kind']=='released'
                replay.accept_released(decode_report(body),item['tick']);reports+=1
        assert replay._flows==self._flows
        assert registrations==78 and len(replay._settled)==len(replay.packets)==78
        assert all(v['watermark']==horizon for v in replay._flows.values())
        assert previous==horizon+self.settings['receiver_delay_ticks']
        assert reports==4*horizon//self.settings['receiver_cycle_ticks']
        assert sum(v['N'] for v in replay._flows.values())==78
        dto=dict(accounting_tick=horizon,final_release_tick=previous,full_FLUSH=True,
            flows=[dict(flow=fid,traffic_class=c.traffic_class,N=replay._flows[fid]['N'],
                M=replay._flows[fid]['M'],U_ticks=replay._flows[fid]['U']) for fid,c in sorted(self.contracts.items())])
        costs=terminal_costs(dto,self.settings)
        encoded=json.dumps(dto,sort_keys=True,separators=(',',':'))
        return dto,costs,dict(passed=True,registrations=registrations,reports=reports,
            watermark=horizon,final_release_tick=previous,public_dto_sha256=sha256(encoded.encode()).hexdigest(),
            raw_messages_sha256=sha256(json.dumps(self.wire,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
            private_metrics_used_for_training_reward=False)
