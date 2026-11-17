"""Owned short child: an irreversible audit hook touches synthetic values only."""
import hashlib
import json
import marshal
import sys

PREFIX=b'full-binary-tree-sha256-v1\0'


def main():
    kind=sys.argv[1];data={'a':[1],'b':[2]};events=[]
    def observe(event,args):
        if event=='marshal.dumps':
            events.append(dict(type=type(args[0]).__name__,version=args[1]))
            if len(events)==2:data['b'][0]=999
    sys.addaudithook(observe)
    if kind=='original':body=marshal.dumps(data,2)
    elif kind=='chunked':
        pieces=[b'{']
        for k,v in data.items():
            blob=marshal.dumps((k,v),2);assert blob[:5]==b'(\x02\x00\x00\x00';pieces.append(blob[5:])
        pieces.append(b'0');body=b''.join(pieces)
    else:raise ValueError('unknown probe')
    print(json.dumps(dict(kind=kind,audit_events=events,data_after=data,body_hex=body.hex(),
        digest=hashlib.sha256(PREFIX+body).hexdigest()),allow_nan=False),flush=True)


if __name__=='__main__':main()
