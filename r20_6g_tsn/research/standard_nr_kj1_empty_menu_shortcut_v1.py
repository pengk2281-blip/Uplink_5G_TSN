"""Equivalent empty-physical-menu maintenance shortcut; old sources immutable."""
import types
from r20_6g_tsn.research import standard_nr_kj1_factorized_policy_v1 as original
from r20_6g_tsn.research.standard_nr_kj1_factorized_policy_v1 import FactorizedAdapter,replay,update

def maintenance_options(owner):
    if not owner.menu().rows:
        return None,()
    return original.maintenance_options(owner)

# Same selector body, including the one-action FREE sampler and RNG draws.
select=types.FunctionType(original.select.__code__,dict(original.select.__globals__,maintenance_options=maintenance_options),argdefs=original.select.__defaults__)
select.__kwdefaults__=original.select.__kwdefaults__
