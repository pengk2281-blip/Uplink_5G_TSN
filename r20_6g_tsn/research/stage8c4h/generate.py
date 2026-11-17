import hashlib
from collections import Counter
from .common import *

def outcome(seed,pid,index):
    k=f'V2-v2|{seed}|{pid}|{index}'.encode();x=int.from_bytes(hashlib.sha256(k).digest()[:8],'big')
    return x>=2**64//10

def main():
    if (OUT/'development_V2_traces.json').exists():raise FileExistsError('V2 traces already generated')
    if sha(V2)!=read(OUT/'entry.json')['V2_config_sha']:raise ValueError('V2 config changed')
    c=read(V2);old={s['id']:s for s in read(DEV)};traces=[]
    for s in c['scenarios']:
        src=old[s['source_family']]
        if sha_bytes(canonical(src))!=s['source_family_sha']:raise ValueError('source family mismatch')
        packets=[];tb={}
        for v in s['contracts']:
            cl=c['class_'+v['contract']];period=cl['period_ticks'];phase=s['phase_ticks'];fid=v['flow_id'];k=0
            burst=s['recovery_burst_interval_ticks'] if fid in ('B1','B2') else None
            while phase+k*period<c['horizon_ticks']:
                g=phase+k*period
                if burst is None or burst[0]<=g<burst[1]:
                    pid=s['id']+'/'+fid+'/'+str(k)
                    packets.append(dict(packet_id=pid,generation_tick=g,deadline_duration_ticks=cl['deadline_ticks'],payload_bytes=cl['payload_bytes'],flow_id=fid,ue_id=fid))
                    tb[pid]=[outcome(s['trace_seed'],pid,a) for a in (0,1)]
                k+=1
        traces.append(dict(id=s['id'],phase_ticks=s['phase_ticks'],contracts=s['contracts'],packets=packets,private_TB_outcomes=tb,
            trace_seed=s['trace_seed'],horizon_ticks=c['horizon_ticks'],source_family=s['source_family'],classification='prospective development V2 only',
            packet_counts=dict(Counter(p['flow_id'] for p in packets)),recovery_burst_interval_ticks=s['recovery_burst_interval_ticks'],config_sha=sha(V2)))
    write('development_V2_traces.json',traces)
    write('generation.json',dict(config_sha=sha(V2),trace_sha=sha(OUT/'development_V2_traces.json'),counts={s['id']:s['packet_counts'] for s in traces},
        scenarios=6,held_out_access=False,policy_training=False,generator_source_sha=sha(ROOT/'research/stage8c4h/generate.py')))
    print('V2 generated:',[(s['id'],s['packet_counts']) for s in traces],flush=True)

def sha_bytes(b):return hashlib.sha256(b).hexdigest()

if __name__=='__main__':main()
