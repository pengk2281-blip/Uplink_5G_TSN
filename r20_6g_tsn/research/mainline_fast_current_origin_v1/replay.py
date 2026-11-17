from unittest.mock import patch
from .common import *
from .origin import FastIssuedOrigin
from ..mainline_continuous_proof_guard_v1 import replay as original

def main():
    metrics=[]
    class MeteredOrigin(FastIssuedOrigin):
        def __init__(self,*a,**k):
            super().__init__(*a,**k);metrics.append(self.validation_counts)
    with patch.object(original,'IssuedOrigin',MeteredOrigin),patch.object(original,'OUT',OUT),patch.object(original,'PREP',PREP):
        original.main()
    write_at(CONTROL,'validation_cost.json',dict(origins=len(metrics),
        legacy_packet_calls=sum(m['legacy_packet_calls'] for m in metrics),
        fast_packet_calls=sum(m['fast_packet_calls'] for m in metrics),
        fast_packet_bytes=sum(m['fast_packet_bytes'] for m in metrics),full_packet_checked_each_callback=True))

if __name__=='__main__':main()
