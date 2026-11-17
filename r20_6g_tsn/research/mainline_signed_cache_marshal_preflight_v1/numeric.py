"""Identical complete tokens and SHA prefix; no cached fingerprints or patches."""
import hashlib
from ..mainline_binding_guard_repair_v1_1.constructor import token

PREFIX=b'full-binary-tree-sha256-v1\0'

def root(value):
    return {k:token(v) for k,v in value.items() if k!='hash'}

def cache_hash(value,writer):
    return hashlib.sha256(PREFIX+writer(root(value))).hexdigest()
