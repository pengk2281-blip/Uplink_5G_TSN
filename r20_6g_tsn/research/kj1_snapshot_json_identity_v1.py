"""Strict JSON-representation equality for captured forensic snapshots.

Integer mapping keys become JSON strings. Values and all fields remain exact;
ambiguous duplicate keys, non-JSON keys and nonfinite values are rejected.
"""
import json

def canonical(value):
    if isinstance(value,dict):
        result={}
        for key,item in value.items():
            if type(key) not in (str,int):raise ValueError('unsupported snapshot key')
            key=str(key)
            if key in result:raise ValueError('ambiguous JSON snapshot key')
            result[key]=canonical(item)
        return result
    if isinstance(value,(list,tuple)):return [canonical(x) for x in value]
    return value

def snapshot_equal(actual,expected):
    def encoded(value):return json.dumps(canonical(value),sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))
    return encoded(actual)==encoded(expected)
