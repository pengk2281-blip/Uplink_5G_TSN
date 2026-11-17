import ctypes
import subprocess
import sys
from pathlib import Path
from time import monotonic
from unittest.mock import patch
from .common import ROOT,OLD,PARENT,OUT,PLAN,PROTO,KEYS,read,sha
from ..mainline_marshal_capacity_preflight_v1 import common as io


def main():
    if OUT.exists():raise FileExistsError('one read-only ABI audit')
    cfg=read(PLAN);end=monotonic()+cfg['primary_seconds']
    with patch.object(io,'OUT',OUT),patch.object(io,'PLAN',PLAN):
        parent=read(PARENT/'delivery_manifest.json');io.verify(parent,end)
        assert read(PARENT/'decision.json')['status']=='NATIVE_MARSHAL_BYTE_EQUIVALENCE_NO_GO'
        files=[PLAN,PROTO,PARENT/'delivery_manifest.json',*Path(__file__).parent.glob('*.py')]
        entry=dict(bindings={**parent['bindings'],**{p.relative_to(ROOT).as_posix():sha(p) for p in files}},external=parent['external'])
        io.write('entry.json',entry)
        try:
            original=read(OLD/'build.json')['arguments'];remove=[];args=[];i=0
            while i<len(original):
                arg=original[i]
                if arg=='-o':remove.extend(original[i:i+2]);i+=2;continue
                if arg=='-shared' or arg.startswith('-L') or arg.startswith('-l') or arg.startswith('-Wl,'):
                    remove.append(arg);i+=1;continue
                args.append(arg);i+=1
            output=OUT/'macros.txt';relative=output.relative_to(ROOT).as_posix();assert relative.isascii()
            args.extend(['-E','-dM','-o',relative]);io.check(end)
            result=subprocess.run(args,cwd=ROOT,capture_output=True,timeout=cfg['preprocess_seconds'],creationflags=subprocess.CREATE_NO_WINDOW)
            for name,body in [('preprocessor.out',result.stdout),('preprocessor.err',result.stderr)]:
                with (OUT/name).open('xb') as f:f.write(body)
            io.write('preprocessing.json',dict(arguments=args,removed_link_only_arguments=remove,returncode=result.returncode,
                calls=1,no_object_or_binary_output=True))
            if result.returncode:raise RuntimeError('one macro export failed; no retry')
            assert output.stat().st_size<=cfg['macro_output_bytes']
            macros={}
            for line in output.read_text(encoding='utf-8').splitlines():
                parts=line.split(maxsplit=2)
                if len(parts)>=2 and parts[0]=='#define':macros[parts[1]]=parts[2] if len(parts)==3 else ''
            selected={key:macros.get(key) for key in KEYS}
            runtime=dict(pointer_bytes=ctypes.sizeof(ctypes.c_void_p),bits_per_digit=sys.int_info.bits_per_digit,
                sizeof_digit=sys.int_info.sizeof_digit,Python=sys.version)
            io.write('primary.json',dict(macros=selected,runtime=runtime,preprocessor_calls=1,object_or_binary_compiles=0,
                serializer_calls=0,performance_measurements=0,research_solver_calls=0,training_updates=0))
            io.verify(entry,end);io.check(end);io.seal(entry,'primary_manifest.json')
            print(dict(macro_export_completed=True,macros=selected,runtime=runtime,serializer_calls=0),flush=True)
        except BaseException as error:
            io.write('failure.json',dict(error=repr(error),no_retry=True));raise


if __name__=='__main__':main()
