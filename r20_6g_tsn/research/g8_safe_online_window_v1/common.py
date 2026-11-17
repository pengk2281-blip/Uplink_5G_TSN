from pathlib import Path
from ..mainline_warm_transfer_v1.common import ROOT,BASE,read,sha,verify,write_at,save_at,seal
OUT=BASE/'artifacts/g8_safe_online_window_v1'
CONTROL=BASE/'artifacts/g8_safe_online_window_control_v1'
PARENT=BASE/'artifacts/g8_online_safe_admission_close_v1'
PROTO=BASE/'docs/G8_SAFE_ONLINE_WINDOW_V1_PROTOCOL.md'
CELL='G8_paired_seed42'
MODULE='r20_6g_tsn.research.g8_safe_online_window_v1'

def settings():
    return read(BASE/'configs/mainline_feasibility_restoration_scientific_v1_1.json')

def freeze():
    if OUT.exists():raise FileExistsError('one new online window')
    m=read(PARENT/'delivery_manifest.json');verify(m['bindings'],m['external'])
    entry=dict(bindings=dict(m['bindings']),external=m['external'],registered_batches=2,
        shared_iterations=200,max_parameter_evaluations=1000,max_J=1000,max_objectives=1000,
        max_attempted_steps=16,automatic_retries=0,G8_original=False)
    for p in (PARENT/'delivery_manifest.json',PROTO,*sorted(Path(__file__).parent.glob('*.py'))):entry['bindings'][p.relative_to(ROOT).as_posix()]=sha(p)
    write_at(OUT,'entry.json',entry);return entry
