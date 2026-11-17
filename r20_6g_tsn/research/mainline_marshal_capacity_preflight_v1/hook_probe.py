import hashlib
import json
import marshal
import sys
from .loader import load


def main():
    mode,behavior=sys.argv[1:];native=load();fn=marshal.dumps if mode=='builtin' else getattr(native,mode)
    data={'a':[1],'b':[2]};events=[]
    def hook(event,args):
        if event=='marshal.dumps':
            events.append(dict(root_identity=args[0] is data,root_type=type(args[0]).__name__,version=args[1]))
            if behavior=='mutate':data['b'][0]=999
            elif behavior=='raise':raise RuntimeError('synthetic audit denial')
    sys.addaudithook(hook)
    try:
        body=fn(data,2) if mode=='builtin' else fn(data)
        result=dict(bytes_hex=body.hex(),sha256=hashlib.sha256(body).hexdigest())
    except RuntimeError as error:result=dict(error_class=type(error).__name__,error_message=str(error))
    print(json.dumps(dict(mode=mode,behavior=behavior,events=events,data_after=data,result=result)),flush=True)


if __name__=='__main__':main()
