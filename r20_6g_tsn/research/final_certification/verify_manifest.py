"""Read-only byte verification. Never rewrites logs, reviews, data or manifests."""
from .common import *

def main():
    cache={};bad=[]
    def digest(path):
        if path not in cache:cache[path]=sha(REPO/path)
        return cache[path]
    scopes={}
    for folder in ('stage8_final_rl','stage8_gated','final_certification'):
        m=read(ROOT/f'artifacts/{folder}/evidence_manifest.json');bindings={**m['files'],**m['source_bindings']}
        failed=[p for p,h in bindings.items() if digest(p)!=h];scopes[folder]=dict(bindings=len(bindings),mismatches=failed);bad.extend(failed)
    entry=read(OUT/'entry.json')
    old_manifest='r20_6g_tsn/artifacts/stage8_gated/evidence_manifest.json'
    assert digest(old_manifest)==entry['prior_Gated_manifest_sha']
    bad.extend(p for p,h in {**entry['protected'],**entry['source_bindings']}.items() if digest(p)!=h)
    prior=read(ROOT/'artifacts/stage8c4n/evidence_manifest.json')
    historical=[p for p,h in {**prior['files'],**prior['source_bindings']}.items() if digest(p)!=h]
    print(dict(scopes=scopes,latest_protected_mismatches=sorted(set(bad)),
        disclosed_historical_4N_mismatch=historical,read_only=True),flush=True)
    assert not bad
    assert historical==['r20_6g_tsn/artifacts/stage8c4n/N2_tests.json']

if __name__=='__main__':main()
