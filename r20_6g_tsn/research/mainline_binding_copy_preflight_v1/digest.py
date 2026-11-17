"""Exact original bytes and digest, without concatenating a large prefix copy."""
import hashlib
import marshal

PREFIX = b'full-binary-tree-sha256-v1\0'


def tree_digest(value):
    serialized = marshal.dumps(value, 2)
    state = hashlib.sha256(PREFIX)
    state.update(serialized)
    return state.hexdigest()
