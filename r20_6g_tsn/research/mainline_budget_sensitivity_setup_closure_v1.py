"""Seal the failed entrance without granting research permission."""
from pathlib import Path
from .mainline_budget_sensitivity_trial_v1.common import *
OUT=BASE/'artifacts/mainline_budget_sensitivity_setup_closure_v1'

def main():
    assert not OUT.exists() and not RUN.exists()
    e=read(PREP/'entry.json');verify(e['bindings'],e['external']);f=read(PREP/'failure.json')
    assert "original scientific settings changed" in f['error'] and not (PREP/'decision.json').exists()
    bindings={**e['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in PREP.rglob('*') if p.is_file()},
        Path(__file__).resolve().relative_to(ROOT).as_posix():sha(Path(__file__).resolve())}
    entry=dict(bindings=bindings,external=e['external']);write_at(OUT,'entry.json',entry)
    write_at(OUT,'decision.json',dict(status='BUDGET_ENTRANCE_CONFIGURATION_TRANSMISSION_FAILED_CLOSED',
        error=f['error'],source='RepresentationConstructor.__init__: self.cfg != inherited settings()',
        research_executed=False,research_solver_calls=0,research_checkpoint_reads=0,
        old_sources_unchanged=True,training_permission=False))
    seal(OUT,entry);print(dict(failed_entrance_sealed=True,research_executed=False))

if __name__=='__main__':main()
