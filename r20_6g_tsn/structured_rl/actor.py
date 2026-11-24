"""Public actor interface; torch runtime follows the established RL boundary.

The migration model has no direct tensor-library dependency. This new runtime
is isolated beside the existing Stage6/8 runtimes, without changing any of them.
"""
from rl_training.stage8c3c_actor import StructuredActor, parameter_hash

__all__ = ['StructuredActor', 'parameter_hash']
